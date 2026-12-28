#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "integrals/generated_df_cpu.hpp"
#include "integrals/s_integrals.hpp"
#include "integrals/s_integrals_internal.hpp"
#include "molecule/basis.hpp"
#ifdef __EMSCRIPTEN__
#include "runtime/df_progress_trace.hpp"
#include "runtime/web_threads.hpp"
#endif

namespace generativeqc::integrals {
using namespace detail;
namespace {

struct AoView {
  const core::Shell* shell{};
  molecule::CartesianComponent angular{};
  double component_normalization{};
};

// Pure-FP64 scalar McMurchie-Davidson primitives used for zero-Jet 2c/3c value
// evaluation, Schwarz diagonal bounds, streamed matrix-free RI-J, and factored
// Coulomb nuclear derivatives across arbitrary angular momentum (including g+).
struct ScalarHermite {
  unsigned jdim{};
  unsigned tdim{};
  std::vector<double> data;

  double& at(unsigned i, unsigned j, unsigned t) {
    return data[(static_cast<std::size_t>(i) * jdim + j) * tdim + t];
  }
  double at(unsigned i, unsigned j, unsigned t) const {
    return data[(static_cast<std::size_t>(i) * jdim + j) * tdim + t];
  }
};

// Reference exact Boys evaluation used to initialize the L1-resident Taylor
// lookup table once and handle exotic orders (> 16) or the [32, 38) transition.
inline void boys_values_scalar_exact(unsigned maximum_order, double t, double* out) {
  if (t == 0.0) {
    for (unsigned n = 0; n <= maximum_order; ++n) {
      out[n] = 1.0 / (2.0 * static_cast<double>(n) + 1.0);
    }
    return;
  }
  const double exponential = std::exp(-t);
  if (t < static_cast<double>(maximum_order) + 16.0) {
    const double two_t = 2.0 * t;
    double term = 1.0 / (2.0 * static_cast<double>(maximum_order) + 1.0);
    double sum = term;
    for (unsigned k = 1; k < 512; ++k) {
      term *= two_t / (2.0 * static_cast<double>(maximum_order + k) + 1.0);
      sum += term;
      if (term <= sum * 2.0e-16) break;
    }
    out[maximum_order] = exponential * sum;
    for (unsigned n = maximum_order; n > 0; --n) {
      out[n - 1] = (two_t * out[n] + exponential) / (2.0 * static_cast<double>(n) - 1.0);
    }
  } else {
    out[0] = 0.5 * std::sqrt(std::numbers::pi / t) * std::erf(std::sqrt(t));
    const double inv_two_t = 0.5 / t;
    for (unsigned n = 1; n <= maximum_order; ++n) {
      out[n] = ((2.0 * static_cast<double>(n) - 1.0) * out[n - 1] - exponential) * inv_two_t;
    }
  }
}

// Fast machine-precision (< 1e-16 relative error) Boys evaluator using an
// immutable 7th-order Taylor table on t in [0, 32] with step dt = 1/16
// (|h| <= 1/32, h^8 / 8! ~= 2.2e-17): zero exp, zero erf, zero divisions.
struct BoysTaylorTable {
  static constexpr unsigned kMaxOrder = 16;
  static constexpr unsigned kTaylorDegree = 7;
  static constexpr unsigned kStoredOrders = kMaxOrder + kTaylorDegree + 1;
  static constexpr unsigned kStepsPerUnit = 16;
  static constexpr double kStep = 1.0 / static_cast<double>(kStepsPerUnit);
  static constexpr double kTMax = 32.0;
  static constexpr std::size_t kGridPoints = static_cast<std::size_t>(kTMax) * kStepsPerUnit + 1U;

  std::array<std::array<double, kStoredOrders>, kGridPoints> f{};
  std::array<double, kGridPoints> exp_neg{};
  std::array<double, kMaxOrder + 1> inv_odd{};

  BoysTaylorTable() {
    inv_odd[0] = 0.0;
    for (unsigned n = 1; n <= kMaxOrder; ++n) {
      inv_odd[n] = 1.0 / (2.0 * static_cast<double>(n) - 1.0);
    }
    for (std::size_t i = 0; i < kGridPoints; ++i) {
      const double t = static_cast<double>(i) * kStep;
      exp_neg[i] = std::exp(-t);
      boys_values_scalar_exact(kStoredOrders - 1U, t, f[i].data());
    }
  }
};

inline const BoysTaylorTable& boys_taylor_table() {
  static const BoysTaylorTable table;
  return table;
}

inline void boys_values_scalar_fast(unsigned maximum_order, double t, double* out) {
  if (t == 0.0) {
    for (unsigned n = 0; n <= maximum_order; ++n) {
      out[n] = 1.0 / (2.0 * static_cast<double>(n) + 1.0);
    }
    return;
  }
  if (t <= BoysTaylorTable::kTMax && maximum_order <= BoysTaylorTable::kMaxOrder) {
    const auto& tbl = boys_taylor_table();
    const std::size_t idx =
        static_cast<std::size_t>(t * static_cast<double>(BoysTaylorTable::kStepsPerUnit) + 0.5);
    // h = t_i - t so (-1)^k (t - t_i)^k = (+h)^k with all positive signs.
    const double h = static_cast<double>(idx) * BoysTaylorTable::kStep - t;
    const double* f = tbl.f[idx].data() + maximum_order;
    out[maximum_order] =
        f[0] +
        h * (f[1] + h * (0.5 * f[2] +
                         h * ((1.0 / 6.0) * f[3] +
                              h * ((1.0 / 24.0) * f[4] +
                                   h * ((1.0 / 120.0) * f[5] +
                                        h * ((1.0 / 720.0) * f[6] + h * (1.0 / 5040.0) * f[7]))))));
    if (maximum_order > 0) {
      const double exp_neg_t =
          tbl.exp_neg[idx] *
          (1.0 + h * (1.0 + h * (0.5 + h * ((1.0 / 6.0) +
                                            h * ((1.0 / 24.0) + h * ((1.0 / 120.0) +
                                                                     h * ((1.0 / 720.0) +
                                                                          h * (1.0 / 5040.0))))))));
      const double two_t = 2.0 * t;
      for (unsigned n = maximum_order; n > 0; --n) {
        out[n - 1] = (two_t * out[n] + exp_neg_t) * tbl.inv_odd[n];
      }
    }
    return;
  }
  // Only drop exp(-t) in the upward recurrence once exp(-t) / F_{max}(t) < 1e-16
  // across ALL requested orders (requires t >= 38 + 2 * maximum_order, e.g. >= 54
  // for l=8 g-g metric integrals).
  if (t >= 38.0 + 2.0 * static_cast<double>(maximum_order)) {
    const double inv_two_t = 0.5 / t;
    out[0] = 0.5 * std::sqrt(std::numbers::pi / t);
    for (unsigned n = 1; n <= maximum_order; ++n) {
      out[n] = (static_cast<double>(2U * n - 1U) * out[n - 1]) * inv_two_t;
    }
    return;
  }
  boys_values_scalar_exact(maximum_order, t, out);
}

inline void fill_hermite_scalar(unsigned maximum_i, unsigned maximum_j, double product,
                                double center_a, double center_b, double alpha, double beta,
                                ScalarHermite& coefficients) {
  const unsigned idim = maximum_i + 1;
  coefficients.jdim = maximum_j + 1;
  coefficients.tdim = maximum_i + maximum_j + 2;
  const std::size_t total = static_cast<std::size_t>(idim) * coefficients.jdim * coefficients.tdim;
  coefficients.data.assign(total, 0.0);

  const double p = alpha + beta;
  const double mu = alpha * beta / p;
  const double ab = center_a - center_b;
  coefficients.at(0, 0, 0) = std::exp(-mu * ab * ab);
  const double pa = product - center_a;
  const double pb = product - center_b;
  const double inverse_two_p = 0.5 / p;

  for (unsigned i = 0; i <= maximum_i; ++i) {
    for (unsigned j = 0; j <= maximum_j; ++j) {
      if (i == 0 && j == 0) continue;
      if (i > 0) {
        coefficients.at(i, j, 0) = pa * coefficients.at(i - 1, j, 0) + coefficients.at(i - 1, j, 1);
      } else {
        coefficients.at(i, j, 0) = pb * coefficients.at(i, j - 1, 0) + coefficients.at(i, j - 1, 1);
      }
      for (unsigned t = 1; t <= i + j; ++t) {
        if (i > 0) {
          coefficients.at(i, j, t) = pa * coefficients.at(i - 1, j, t) +
                                     inverse_two_p * coefficients.at(i - 1, j, t - 1) +
                                     static_cast<double>(t + 1) * coefficients.at(i - 1, j, t + 1);
        } else {
          coefficients.at(i, j, t) = pb * coefficients.at(i, j - 1, t) +
                                     inverse_two_p * coefficients.at(i, j - 1, t - 1) +
                                     static_cast<double>(t + 1) * coefficients.at(i, j - 1, t + 1);
        }
      }
    }
  }
}

// Compute R_{0, t, u, v}(rho, (dx, dy, dz); omega) for all t + u + v <= max_angular
// into r_cur[(t * dim + u) * dim + v] where dim = max_angular + 1, using only
// two O(dim^3) scratch buffers instead of an O(dim^4) Jet table.
// FastBoys = true uses the L1-resident Taylor table (for hot streamed RI-J loops);
// FastBoys = false uses boys_values_scalar_exact for bit-for-bit parity with Jet
// E+F integrals in dense DF / focal energy-only paths.
template <bool FastBoys = false>
inline void fill_coulomb_scalar(unsigned max_angular, double rho, double dx, double dy, double dz,
                                double omega, std::vector<double>& r_cur,
                                std::vector<double>& r_prev) {
  const unsigned dim = max_angular + 1;
  const std::size_t size = static_cast<std::size_t>(dim) * dim * dim;
  if (r_cur.size() < size) r_cur.resize(size);
  if (r_prev.size() < size) r_prev.resize(size);

  double radial_stack[32];
  std::vector<double> radial_heap;
  double* radial = radial_stack;
  if (max_angular + 1 > 32) {
    radial_heap.resize(max_angular + 1);
    radial = radial_heap.data();
  }
  const double r2 = dx * dx + dy * dy + dz * dz;
  const auto eval_boys = [](unsigned order, double arg, double* out) {
    if constexpr (FastBoys) {
      boys_values_scalar_fast(order, arg, out);
    } else {
      boys_values_scalar_exact(order, arg, out);
    }
  };
  if (omega == 0.0) {
    eval_boys(max_angular, rho * r2, radial);
  } else {
    const double scale0 = omega / std::hypot(omega, std::sqrt(rho));
    const double tau = scale0 * scale0;
    eval_boys(max_angular, (rho * tau) * r2, radial);
    double scale = scale0;
    for (unsigned n = 0; n <= max_angular; ++n) {
      radial[n] *= scale;
      scale *= tau;
    }
  }
  double factor = 1.0;
  for (unsigned n = 0; n <= max_angular; ++n) {
    radial[n] *= factor;
    factor *= -2.0 * rho;
  }

  if (max_angular == 0) {
    r_cur[0] = radial[0];
    return;
  }
  if (max_angular == 1) {
    r_cur[0] = radial[0];
    r_cur[1] = dz * radial[1];
    r_cur[2] = dy * radial[1];
    r_cur[4] = dx * radial[1];
    return;
  }

  r_cur[0] = radial[max_angular];

  for (unsigned step = 1; step <= max_angular; ++step) {
    const unsigned n = max_angular - step;
    std::swap(r_cur, r_prev);
    double* cur = r_cur.data();
    const double* prev = r_prev.data();
    cur[0] = radial[n];
    for (unsigned v = 1; v <= step; ++v) {
      double val = dz * prev[v - 1];
      if (v > 1) val += static_cast<double>(v - 1) * prev[v - 2];
      cur[v] = val;
    }
    for (unsigned u = 1; u <= step; ++u) {
      const unsigned max_v = step - u;
      double* cur_row = cur + static_cast<std::size_t>(u) * dim;
      const double* prev_u1 = prev + static_cast<std::size_t>(u - 1) * dim;
      const double* prev_u2 = (u > 1) ? (prev + static_cast<std::size_t>(u - 2) * dim) : nullptr;
      for (unsigned v = 0; v <= max_v; ++v) {
        double val = dy * prev_u1[v];
        if (prev_u2) val += static_cast<double>(u - 1) * prev_u2[v];
        cur_row[v] = val;
      }
    }
    for (unsigned t = 1; t <= step; ++t) {
      const unsigned max_uv = step - t;
      const std::size_t t_off = static_cast<std::size_t>(t) * dim * dim;
      const std::size_t t1_off = static_cast<std::size_t>(t - 1) * dim * dim;
      const std::size_t t2_off = (t > 1) ? (static_cast<std::size_t>(t - 2) * dim * dim) : 0;
      for (unsigned u = 0; u <= max_uv; ++u) {
        const unsigned max_v = max_uv - u;
        double* cur_row = cur + t_off + static_cast<std::size_t>(u) * dim;
        const double* prev_t1 = prev + t1_off + static_cast<std::size_t>(u) * dim;
        const double* prev_t2 =
            (t > 1) ? (prev + t2_off + static_cast<std::size_t>(u) * dim) : nullptr;
        for (unsigned v = 0; v <= max_v; ++v) {
          double val = dx * prev_t1[v];
          if (prev_t2) val += static_cast<double>(t - 1) * prev_t2[v];
          cur_row[v] = val;
        }
      }
    }
  }
}

// Exact pure-1/R point-Coulomb Cartesian tensor I_{t,u,v}(dx, dy, dz) for
// well-separated Gaussian distributions (rho * r^2 >= T_ff, where Boys F_n(T)
// equals its asymptotic form to < 1e-13 relative error):
//   prefactor(p, q) * R^{(0)}_{t,u,v}(rho, d)
//     = (pi / p)^(3/2) * (pi / q)^(3/2) * I_{t,u,v}(d).
// Because I_{t,u,v}(d) is independent of both p and q, all well-separated
// auxiliary primitives on a given atom collapse into a single point-Coulomb
// interaction with zero Boys/exp/erf evaluations and zero multipole truncation.
inline void fill_point_coulomb_scalar(unsigned max_angular, double dx, double dy, double dz,
                                      double r2, std::vector<double>& r_cur,
                                      std::vector<double>& r_prev) {
  const unsigned dim = max_angular + 1;
  const std::size_t size = static_cast<std::size_t>(dim) * dim * dim;
  if (r_cur.size() < size) r_cur.resize(size);
  if (r_prev.size() < size) r_prev.resize(size);

  double radial_stack[32];
  std::vector<double> radial_heap;
  double* radial = radial_stack;
  if (max_angular + 1 > 32) {
    radial_heap.resize(max_angular + 1);
    radial = radial_heap.data();
  }
  const double inv_r2 = 1.0 / r2;
  const double inv_r = std::sqrt(inv_r2);
  radial[0] = inv_r;
  for (unsigned n = 1; n <= max_angular; ++n) {
    radial[n] = -static_cast<double>(2U * n - 1U) * inv_r2 * radial[n - 1];
  }

  if (max_angular == 0) {
    r_cur[0] = radial[0];
    return;
  }
  if (max_angular == 1) {
    r_cur[0] = radial[0];
    r_cur[1] = dz * radial[1];
    r_cur[2] = dy * radial[1];
    r_cur[4] = dx * radial[1];
    return;
  }

  r_cur[0] = radial[max_angular];
  for (unsigned step = 1; step <= max_angular; ++step) {
    const unsigned n = max_angular - step;
    std::swap(r_cur, r_prev);
    double* cur = r_cur.data();
    const double* prev = r_prev.data();
    cur[0] = radial[n];
    for (unsigned v = 1; v <= step; ++v) {
      double val = dz * prev[v - 1];
      if (v > 1) val += static_cast<double>(v - 1) * prev[v - 2];
      cur[v] = val;
    }
    for (unsigned u = 1; u <= step; ++u) {
      const unsigned max_v = step - u;
      double* cur_row = cur + static_cast<std::size_t>(u) * dim;
      const double* prev_u1 = prev + static_cast<std::size_t>(u - 1) * dim;
      const double* prev_u2 = (u > 1) ? (prev + static_cast<std::size_t>(u - 2) * dim) : nullptr;
      for (unsigned v = 0; v <= max_v; ++v) {
        double val = dy * prev_u1[v];
        if (prev_u2) val += static_cast<double>(u - 1) * prev_u2[v];
        cur_row[v] = val;
      }
    }
    for (unsigned t = 1; t <= step; ++t) {
      const unsigned max_uv = step - t;
      const std::size_t t_off = static_cast<std::size_t>(t) * dim * dim;
      const std::size_t t1_off = static_cast<std::size_t>(t - 1) * dim * dim;
      const std::size_t t2_off = (t > 1) ? (static_cast<std::size_t>(t - 2) * dim * dim) : 0;
      for (unsigned u = 0; u <= max_uv; ++u) {
        const unsigned max_v = max_uv - u;
        double* cur_row = cur + t_off + static_cast<std::size_t>(u) * dim;
        const double* prev_t1 = prev + t1_off + static_cast<std::size_t>(u) * dim;
        const double* prev_t2 =
            (t > 1) ? (prev + t2_off + static_cast<std::size_t>(u) * dim) : nullptr;
        for (unsigned v = 0; v <= max_v; ++v) {
          double val = dx * prev_t1[v];
          if (prev_t2) val += static_cast<double>(t - 1) * prev_t2[v];
          cur_row[v] = val;
        }
      }
    }
  }
}

struct AuxHermiteTripleTable {
  struct Triple {
    unsigned tau{};
    unsigned nu{};
    unsigned phi{};
    unsigned parity{};
  };
  unsigned max_l{};
  unsigned dim{};
  std::vector<Triple> triples;
  std::vector<std::size_t> deg_end;
  std::vector<std::size_t> lookup;

  [[nodiscard]] std::size_t index_of(unsigned tau, unsigned nu, unsigned phi) const noexcept {
    return lookup[(static_cast<std::size_t>(tau) * dim + nu) * dim + phi];
  }
};

AuxHermiteTripleTable build_aux_hermite_triple_table(unsigned max_l) {
  AuxHermiteTripleTable table;
  table.max_l = max_l;
  table.dim = max_l + 1;
  const std::size_t cube = static_cast<std::size_t>(table.dim) * table.dim * table.dim;
  table.lookup.assign(cube, 0);
  table.deg_end.resize(static_cast<std::size_t>(max_l) + 1);
  for (unsigned deg = 0; deg <= max_l; ++deg) {
    for (unsigned tau = 0; tau <= deg; ++tau) {
      for (unsigned nu = 0; nu <= deg - tau; ++nu) {
        const unsigned phi = deg - tau - nu;
        const std::size_t idx = table.triples.size();
        table.triples.push_back({tau, nu, phi, deg & 1U});
        table.lookup[(static_cast<std::size_t>(tau) * table.dim + nu) * table.dim + phi] = idx;
      }
    }
    table.deg_end[deg] = table.triples.size();
  }
  return table;
}

[[nodiscard]] bool marij_far_field_enabled() noexcept {
  const char* env = std::getenv("GENERATIVEQC_CPU_DF_MARIJ");
  if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
  return true;
}

// Atom-centered MARI-J (Level B) multipole bin specification.
// Same-atom bins (delta_max = 0, L_orb = 6) have zero Taylor shift and zero
// multipole truncation error. Two-center bins (delta_max > 0, L_orb = 10,
// lab <= 4, theta_max = 0.11) keep Taylor shift truncation below ~1e-11 Ha.
constexpr std::size_t kMarijBinCount = 7;
constexpr unsigned kMarijSameAtomL = 6;
constexpr unsigned kMarijTwoCenterL = 10;
constexpr double kMarijTwoCenterThetaMax = 0.11;
constexpr double kMarijM2lBoysCutoff = 46.0;

struct MarijBinSpec {
  bool same_atom{};
  double p_min{};
  double delta_max{};
  unsigned l_orb{};
  unsigned max_lab{};
};

constexpr std::array<MarijBinSpec, kMarijBinCount> kMarijBins{{
    {true, 8.0, 0.0, kMarijSameAtomL, kMarijSameAtomL},
    {true, 2.0, 0.0, kMarijSameAtomL, kMarijSameAtomL},
    {true, 0.6, 0.0, kMarijSameAtomL, kMarijSameAtomL},
    {false, 3.0, 0.6, kMarijTwoCenterL, 4},
    {false, 1.2, 0.9, kMarijTwoCenterL, 4},
    {false, 0.5, 1.2, kMarijTwoCenterL, 4},
    {false, 0.25, 1.6, kMarijTwoCenterL, 4},
}};

[[nodiscard]] inline std::size_t select_marij_bin(bool same_atom, unsigned lab, double p_exp,
                                                  double delta_norm) noexcept {
  if (same_atom) {
    for (std::size_t b = 0; b < 3; ++b) {
      if (lab <= kMarijBins[b].max_lab && p_exp >= kMarijBins[b].p_min) return b;
    }
    return kMarijBinCount;
  }
  for (std::size_t b = 3; b < kMarijBinCount; ++b) {
    if (lab <= kMarijBins[b].max_lab && p_exp >= kMarijBins[b].p_min &&
        delta_norm <= kMarijBins[b].delta_max) {
      return b;
    }
  }
  return kMarijBinCount;
}

// Separable 1D Z -> Y -> X Taylor shift (P2M) accumulating D_H(t,u,v) * (pi/p)^(3/2)
// at P = R_B + (dx, dy, dz) into atom B's Cartesian multipole M(r,s,w) (r+s+w <= l_orb).
inline void marij_p2m_accumulate(unsigned lab, unsigned l_orb, const double* d_h, double p_scale,
                                 double dx, double dy, double dz,
                                 const AuxHermiteTripleTable& orb_table, double* dst_m) {
  const unsigned dim_ab = lab + 1U;
  if (dx == 0.0 && dy == 0.0 && dz == 0.0) {
    for (unsigned t = 0; t <= lab; ++t) {
      for (unsigned u = 0; u + t <= lab; ++u) {
        const double* row = d_h + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
        const unsigned max_v = lab - t - u;
        for (unsigned v = 0; v <= max_v; ++v) {
          const double val = row[v];
          if (val != 0.0) dst_m[orb_table.index_of(t, u, v)] += p_scale * val;
        }
      }
    }
    return;
  }

  double px[kMarijTwoCenterL + 1];
  double py[kMarijTwoCenterL + 1];
  double pz[kMarijTwoCenterL + 1];
  px[0] = 1.0;
  py[0] = 1.0;
  pz[0] = 1.0;
  for (unsigned k = 1; k <= l_orb; ++k) {
    const double inv_k = 1.0 / static_cast<double>(k);
    px[k] = px[k - 1] * dx * inv_k;
    py[k] = py[k - 1] * dy * inv_k;
    pz[k] = pz[k - 1] * dz * inv_k;
  }

  constexpr unsigned kDim = kMarijTwoCenterL + 1U;
  // Stage Z: tmp1[t][u][w] for t + u <= lab, t + u + w <= l_orb.
  double tmp1[5][5][kDim];
  for (unsigned t = 0; t <= lab; ++t) {
    for (unsigned u = 0; u + t <= lab; ++u) {
      const double* row = d_h + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
      const unsigned max_v_ab = lab - t - u;
      const unsigned max_w = l_orb - t - u;
      for (unsigned w = 0; w <= max_w; ++w) {
        double acc = 0.0;
        const unsigned v_lim = std::min(w, max_v_ab);
        for (unsigned v = 0; v <= v_lim; ++v) acc += row[v] * pz[w - v];
        tmp1[t][u][w] = p_scale * acc;
      }
    }
  }

  // Stage Y: tmp2[t][s][w] for t <= lab, t + s + w <= l_orb.
  double tmp2[5][kDim][kDim];
  for (unsigned t = 0; t <= lab; ++t) {
    const unsigned max_u_ab = lab - t;
    const unsigned max_sw = l_orb - t;
    for (unsigned s = 0; s <= max_sw; ++s) {
      const unsigned u_lim = std::min(s, max_u_ab);
      const unsigned max_w = max_sw - s;
      for (unsigned w = 0; w <= max_w; ++w) {
        double acc = 0.0;
        for (unsigned u = 0; u <= u_lim; ++u) acc += tmp1[t][u][w] * py[s - u];
        tmp2[t][s][w] = acc;
      }
    }
  }

  // Stage X: M[r, s, w] += sum_{t <= min(r, lab)} tmp2[t][s][w] * px[r - t].
  const std::size_t ntri = orb_table.deg_end[l_orb];
  for (std::size_t ti = 0; ti < ntri; ++ti) {
    const auto& tr = orb_table.triples[ti];
    const unsigned t_lim = std::min(tr.tau, lab);
    double acc = 0.0;
    for (unsigned t = 0; t <= t_lim; ++t) acc += tmp2[t][tr.nu][tr.phi] * px[tr.tau - t];
    dst_m[ti] += acc;
  }
}

// Exact transpose of marij_p2m_accumulate (L2P): contracts atom B's local
// far-field tensor Psi(r,s,w) into orbital pair Hermite J_H(t,u,v).
inline void marij_l2p_accumulate(unsigned lab, unsigned l_orb, const double* psi, double p_scale,
                                 double dx, double dy, double dz,
                                 const AuxHermiteTripleTable& orb_table, double* j_h) {
  const unsigned dim_ab = lab + 1U;
  if (dx == 0.0 && dy == 0.0 && dz == 0.0) {
    for (unsigned t = 0; t <= lab; ++t) {
      for (unsigned u = 0; u + t <= lab; ++u) {
        double* dst = j_h + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
        const unsigned max_v = lab - t - u;
        for (unsigned v = 0; v <= max_v; ++v) {
          dst[v] += p_scale * psi[orb_table.index_of(t, u, v)];
        }
      }
    }
    return;
  }

  double px[kMarijTwoCenterL + 1];
  double py[kMarijTwoCenterL + 1];
  double pz[kMarijTwoCenterL + 1];
  px[0] = 1.0;
  py[0] = 1.0;
  pz[0] = 1.0;
  for (unsigned k = 1; k <= l_orb; ++k) {
    const double inv_k = 1.0 / static_cast<double>(k);
    px[k] = px[k - 1] * dx * inv_k;
    py[k] = py[k - 1] * dy * inv_k;
    pz[k] = pz[k - 1] * dz * inv_k;
  }

  constexpr unsigned kDim = kMarijTwoCenterL + 1U;
  // Stage X: tmp2[t][s][w] = sum_{r = t}^{l_orb - s - w} Psi(r, s, w) * px[r - t].
  double tmp2[5][kDim][kDim];
  for (unsigned t = 0; t <= lab; ++t) {
    const unsigned max_sw = l_orb - t;
    for (unsigned s = 0; s <= max_sw; ++s) {
      const unsigned max_w = max_sw - s;
      for (unsigned w = 0; w <= max_w; ++w) {
        const unsigned r_max = l_orb - s - w;
        double acc = 0.0;
        for (unsigned r = t; r <= r_max; ++r) {
          acc += psi[orb_table.index_of(r, s, w)] * px[r - t];
        }
        tmp2[t][s][w] = acc;
      }
    }
  }

  // Stage Y: tmp1[t][u][w] = sum_{s = u}^{l_orb - t - w} tmp2[t][s][w] * py[s - u].
  double tmp1[5][5][kDim];
  for (unsigned t = 0; t <= lab; ++t) {
    for (unsigned u = 0; u + t <= lab; ++u) {
      const unsigned max_w = l_orb - t - u;
      for (unsigned w = 0; w <= max_w; ++w) {
        const unsigned s_max = l_orb - t - w;
        double acc = 0.0;
        for (unsigned s = u; s <= s_max; ++s) acc += tmp2[t][s][w] * py[s - u];
        tmp1[t][u][w] = acc;
      }
    }
  }

  // Stage Z: J_H(t, u, v) += p_scale * sum_{w = v}^{l_orb - t - u} tmp1[t][u][w] * pz[w - v].
  for (unsigned t = 0; t <= lab; ++t) {
    for (unsigned u = 0; u + t <= lab; ++u) {
      double* dst = j_h + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
      const unsigned max_v = lab - t - u;
      const unsigned w_max = l_orb - t - u;
      for (unsigned v = 0; v <= max_v; ++v) {
        double acc = 0.0;
        for (unsigned w = v; w <= w_max; ++w) acc += tmp1[t][u][w] * pz[w - v];
        dst[v] += p_scale * acc;
      }
    }
  }
}

constexpr double kPrimitiveOverlapCutoff = 60.0;  // exp(-60) ~= 8.7e-27
constexpr double kTwoPiFiveHalves = 2.0 * std::numbers::pi * std::numbers::pi *
                                    1.77245385090551602729816748334114518279754945612238;

// Precomputed single-center auxiliary primitive Hermite tables E(c, 0, tau).
// Because an auxiliary shell sits on one center (beta = 0), E_x == E_y == E_z
// and depends solely on (lc, exponent), independent of all orbital centers.
struct AuxShellHermite {
  std::vector<ScalarHermite> prim_hermite;  // [prim_idx]
};

std::vector<AuxShellHermite> precompute_aux_shell_hermite(const core::System& auxiliary_system) {
  std::vector<AuxShellHermite> result(auxiliary_system.shells.size());
  for (std::size_t sp = 0; sp < auxiliary_system.shells.size(); ++sp) {
    const core::Shell& shell = auxiliary_system.shells[sp];
    auto& list = result[sp].prim_hermite;
    list.resize(shell.primitives.size());
    for (std::size_t pp = 0; pp < shell.primitives.size(); ++pp) {
      fill_hermite_scalar(shell.angular_momentum, 0, 0.0, 0.0, 0.0, shell.primitives[pp].exponent,
                          0.0, list[pp]);
    }
  }
  return result;
}

// Build the Cartesian 2-center auxiliary metric in parallel using pure-FP64
// scalar McMurchie-Davidson recurrences for arbitrary angular momentum.
std::vector<double> build_cartesian_metric_scalar(const core::System& auxiliary_system,
                                                  const std::vector<AoView>& auxiliary_aos,
                                                  const std::vector<CartesianShellSpan>& aux_spans,
                                                  const std::vector<AuxShellHermite>& aux_hermite,
                                                  double omega) {
  const std::size_t cart_naux = auxiliary_aos.size();
  std::vector<double> metric(checked_product(cart_naux, cart_naux), 0.0);
  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(aux_spans.size() * (aux_spans.size() + 1) / 2);
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    for (std::size_t sq = sp; sq < aux_spans.size(); ++sq) shell_pairs.emplace_back(sp, sq);
  }
  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    std::vector<double> r_cur, r_prev, g_q;
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const auto [sp, sq] = shell_pairs[idx];
      const auto& span_p = aux_spans[sp];
      const auto& span_q = aux_spans[sq];
      const core::Shell& shell_p = auxiliary_system.shells[sp];
      const core::Shell& shell_q = auxiliary_system.shells[sq];
      const auto& pos_a = auxiliary_system.atoms[shell_p.atom_index].position;
      const auto& pos_b = auxiliary_system.atoms[shell_q.atom_index].position;
      const double dx = pos_a[0] - pos_b[0];
      const double dy = pos_a[1] - pos_b[1];
      const double dz = pos_a[2] - pos_b[2];
      const unsigned lp = span_p.angular_momentum;
      const unsigned lq = span_q.angular_momentum;
      const unsigned dim_p = lp + 1;
      const unsigned dim_r = lp + lq + 1;
      const std::size_t g_size = static_cast<std::size_t>(dim_p) * dim_p * dim_p;
      if (g_q.size() < g_size) g_q.resize(g_size);
      const bool same_shell = (sp == sq);

      for (std::size_t ip = 0; ip < shell_p.primitives.size(); ++ip) {
        const auto& prim_p = shell_p.primitives[ip];
        const auto& hp = aux_hermite[sp].prim_hermite[ip];
        const double p_exp = prim_p.exponent;
        for (std::size_t iq = 0; iq < shell_q.primitives.size(); ++iq) {
          const auto& prim_q = shell_q.primitives[iq];
          const auto& hq = aux_hermite[sq].prim_hermite[iq];
          const double q_exp = prim_q.exponent;
          const double rho = p_exp * q_exp / (p_exp + q_exp);
          const double prefactor = kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
          const double prim_w = prefactor * prim_p.coefficient * prim_q.coefficient;
          fill_coulomb_scalar(lp + lq, rho, dx, dy, dz, omega, r_cur, r_prev);

          for (std::size_t lq_idx = 0; lq_idx < span_q.ao_count; ++lq_idx) {
            const std::size_t q_ao = span_q.ao_begin + lq_idx;
            const AoView& ao_q = auxiliary_aos[q_ao];
            const unsigned bx = ao_q.angular[0], by = ao_q.angular[1], bz = ao_q.angular[2];
            const double w_q = prim_w * ao_q.component_normalization;
            for (unsigned t = 0; t <= lp; ++t) {
              for (unsigned u = 0; u + t <= lp; ++u) {
                for (unsigned v = 0; v + u + t <= lp; ++v) {
                  double acc = 0.0;
                  for (unsigned tau = 0; tau <= bx; ++tau) {
                    const double ex = hq.at(bx, 0, tau);
                    if (ex == 0.0) continue;
                    const std::size_t t_off = static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                    for (unsigned nu = 0; nu <= by; ++nu) {
                      const double ey = ex * hq.at(by, 0, nu);
                      if (ey == 0.0) continue;
                      const double* r_row =
                          r_cur.data() + t_off + static_cast<std::size_t>(u + nu) * dim_r + v;
                      for (unsigned phi = 0; phi <= bz; ++phi) {
                        const double ez = hq.at(bz, 0, phi);
                        if (ez == 0.0) continue;
                        const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                        acc += sign * ey * ez * r_row[phi];
                      }
                    }
                  }
                  g_q[(static_cast<std::size_t>(t) * dim_p + u) * dim_p + v] = acc;
                }
              }
            }
            const std::size_t lp_end = same_shell ? (lq_idx + 1) : span_p.ao_count;
            for (std::size_t lp_idx = 0; lp_idx < lp_end; ++lp_idx) {
              const std::size_t p_ao = span_p.ao_begin + lp_idx;
              const AoView& ao_p = auxiliary_aos[p_ao];
              const unsigned ax = ao_p.angular[0], ay = ao_p.angular[1], az = ao_p.angular[2];
              double sum = 0.0;
              for (unsigned t = 0; t <= ax; ++t) {
                const double ex = hp.at(ax, 0, t);
                if (ex == 0.0) continue;
                for (unsigned u = 0; u <= ay; ++u) {
                  const double ey = ex * hp.at(ay, 0, u);
                  if (ey == 0.0) continue;
                  const double* g_row =
                      g_q.data() + (static_cast<std::size_t>(t) * dim_p + u) * dim_p;
                  for (unsigned v = 0; v <= az; ++v) {
                    const double ez = hp.at(az, 0, v);
                    if (ez != 0.0) sum += ey * ez * g_row[v];
                  }
                }
              }
              const double contrib = w_q * ao_p.component_normalization * sum;
              metric[matrix_index(p_ao, q_ao, cart_naux)] += contrib;
              if (p_ao != q_ao) metric[matrix_index(q_ao, p_ao, cart_naux)] += contrib;
            }
          }
        }
      }
    }
  });
  return metric;
}

// Compute exact single-primitive auxiliary Cauchy-Schwarz bounds:
//   Q_{sp, pp} = max_{p in sp} sqrt(max(0, (prim_{sp,pp,p} | prim_{sp,pp,p}))).
void compute_auxiliary_primitive_bounds_scalar(const core::System& auxiliary_system,
                                               const std::vector<AoView>& auxiliary_aos,
                                               const std::vector<CartesianShellSpan>& aux_spans,
                                               const std::vector<AuxShellHermite>& aux_hermite,
                                               std::vector<double>& prim_bounds,
                                               std::vector<std::size_t>& shell_prim_offsets) {
  shell_prim_offsets.resize(aux_spans.size() + 1);
  std::size_t total_prims = 0;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    shell_prim_offsets[sp] = total_prims;
    total_prims += auxiliary_system.shells[sp].primitives.size();
  }
  shell_prim_offsets[aux_spans.size()] = total_prims;
  prim_bounds.assign(total_prims, 0.0);

  std::vector<double> r_cur, r_prev;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const auto& span_p = aux_spans[sp];
    const core::Shell& shell_p = auxiliary_system.shells[sp];
    const unsigned lc = span_p.angular_momentum;
    const unsigned max_L = 2U * lc;
    const unsigned dim_r = max_L + 1U;
    for (std::size_t pp = 0; pp < shell_p.primitives.size(); ++pp) {
      const auto& prim_p = shell_p.primitives[pp];
      const auto& hp = aux_hermite[sp].prim_hermite[pp];
      const double q_exp = prim_p.exponent;
      const double rho = 0.5 * q_exp;
      const double prefactor = kTwoPiFiveHalves / (q_exp * q_exp * std::sqrt(2.0 * q_exp));
      fill_coulomb_scalar(max_L, rho, 0.0, 0.0, 0.0, 0.0, r_cur, r_prev);

      double max_diag = 0.0;
      for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
        const AoView& ao_p = auxiliary_aos[span_p.ao_begin + lp];
        const unsigned cx = ao_p.angular[0], cy = ao_p.angular[1], cz = ao_p.angular[2];
        double sum = 0.0;
        for (unsigned t = 0; t <= cx; ++t) {
          const double ex1 = hp.at(cx, 0, t);
          if (ex1 == 0.0) continue;
          for (unsigned u = 0; u <= cy; ++u) {
            const double ey1 = ex1 * hp.at(cy, 0, u);
            if (ey1 == 0.0) continue;
            for (unsigned v = 0; v <= cz; ++v) {
              const double e1 = ey1 * hp.at(cz, 0, v);
              if (e1 == 0.0) continue;
              double inner = 0.0;
              for (unsigned tau = 0; tau <= cx; ++tau) {
                const double ex2 = hp.at(cx, 0, tau);
                if (ex2 == 0.0) continue;
                const std::size_t t_off = static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                for (unsigned nu = 0; nu <= cy; ++nu) {
                  const double ey2 = ex2 * hp.at(cy, 0, nu);
                  if (ey2 == 0.0) continue;
                  const double* r_row =
                      r_cur.data() + t_off + static_cast<std::size_t>(u + nu) * dim_r + v;
                  for (unsigned phi = 0; phi <= cz; ++phi) {
                    const double ez2 = hp.at(cz, 0, phi);
                    if (ez2 == 0.0) continue;
                    const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                    inner += sign * ey2 * ez2 * r_row[phi];
                  }
                }
              }
              sum += e1 * inner;
            }
          }
        }
        const double w = prim_p.coefficient * ao_p.component_normalization;
        const double diag = prefactor * w * w * sum;
        if (!std::isfinite(diag)) throw std::runtime_error("nonfinite DF aux primitive diagonal");
        max_diag = std::max(max_diag, std::max(0.0, diag));
      }
      prim_bounds[shell_prim_offsets[sp] + pp] = std::sqrt(max_diag);
    }
  }
}

// Compute exact Cartesian orbital shell-pair and primitive-pair Cauchy-Schwarz bounds:
//   Q_{ab} = max_{mu in a, nu in b} sqrt(max(0, (mu nu | mu nu))).
std::vector<double> compute_orbital_schwarz_bounds_scalar(
    const core::System& orbital_system, const std::vector<AoView>& orbital_aos,
    const std::vector<CartesianShellSpan>& orb_spans, std::vector<double>& prim_pair_bounds,
    std::vector<std::size_t>& pair_prim_offsets) {
  const std::size_t nshells = orb_spans.size();
  const std::size_t npairs = nshells * (nshells + 1) / 2;
  std::vector<double> bounds(npairs, 0.0);
  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(npairs);
  pair_prim_offsets.resize(npairs + 1);
  std::size_t total_prim_pairs = 0;
  for (std::size_t si = 0; si < nshells; ++si) {
    const std::size_t ni = orbital_system.shells[si].primitives.size();
    for (std::size_t sj = si; sj < nshells; ++sj) {
      const std::size_t idx = shell_pairs.size();
      pair_prim_offsets[idx] = total_prim_pairs;
      total_prim_pairs += ni * orbital_system.shells[sj].primitives.size();
      shell_pairs.emplace_back(si, sj);
    }
  }
  pair_prim_offsets[npairs] = total_prim_pairs;
  prim_pair_bounds.assign(total_prim_pairs, 0.0);

  struct PrimPairHermite {
    std::size_t local_idx{};
    double p_exp{};
    double cij{};
    std::array<double, 3> center{};
    std::array<ScalarHermite, 3> h;
  };

  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    std::vector<PrimPairHermite> pp_list;
    std::vector<double> r_cur, r_prev, prim_max_diag;
    std::vector<std::vector<double>> comp_e;
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const auto [si, sj] = shell_pairs[idx];
      const auto& span_i = orb_spans[si];
      const auto& span_j = orb_spans[sj];
      const core::Shell& shell_i = orbital_system.shells[si];
      const core::Shell& shell_j = orbital_system.shells[sj];
      const auto& pos_a = orbital_system.atoms[shell_i.atom_index].position;
      const auto& pos_b = orbital_system.atoms[shell_j.atom_index].position;
      const double rab2 = (pos_a[0] - pos_b[0]) * (pos_a[0] - pos_b[0]) +
                          (pos_a[1] - pos_b[1]) * (pos_a[1] - pos_b[1]) +
                          (pos_a[2] - pos_b[2]) * (pos_a[2] - pos_b[2]);
      const unsigned la = span_i.angular_momentum;
      const unsigned lb = span_j.angular_momentum;
      pp_list.clear();
      const std::size_t nj = shell_j.primitives.size();
      for (std::size_t pi_idx = 0; pi_idx < shell_i.primitives.size(); ++pi_idx) {
        const auto& pi = shell_i.primitives[pi_idx];
        for (std::size_t pj_idx = 0; pj_idx < nj; ++pj_idx) {
          const auto& pj = shell_j.primitives[pj_idx];
          const double p_exp = pi.exponent + pj.exponent;
          const double mu = pi.exponent * pj.exponent / p_exp;
          if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
          PrimPairHermite entry;
          entry.local_idx = pi_idx * nj + pj_idx;
          entry.p_exp = p_exp;
          entry.cij = pi.coefficient * pj.coefficient;
          for (std::size_t axis = 0; axis < 3; ++axis) {
            entry.center[axis] = (pi.exponent * pos_a[axis] + pj.exponent * pos_b[axis]) / p_exp;
            fill_hermite_scalar(la, lb, entry.center[axis], pos_a[axis], pos_b[axis], pi.exponent,
                                pj.exponent, entry.h[axis]);
          }
          pp_list.push_back(std::move(entry));
        }
      }
      if (pp_list.empty()) {
        bounds[idx] = 0.0;
        continue;
      }

      const bool same_shell = (si == sj);
      const std::size_t npp = pp_list.size();
      comp_e.resize(npp);
      prim_max_diag.assign(npp, 0.0);
      double max_diag = 0.0;
      for (std::size_t li = 0; li < span_i.ao_count; ++li) {
        const AoView& ao_i = orbital_aos[span_i.ao_begin + li];
        const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
        for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
          const AoView& ao_j = orbital_aos[span_j.ao_begin + lj];
          const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
          const unsigned tx_max = ax + bx;
          const unsigned ty_max = ay + by;
          const unsigned tz_max = az + bz;
          const unsigned lab_comp = tx_max + ty_max + tz_max;
          const unsigned dim_y = ty_max + 1;
          const unsigned dim_z = tz_max + 1;
          const std::size_t comp_size = static_cast<std::size_t>(tx_max + 1) * dim_y * dim_z;
          for (std::size_t k = 0; k < npp; ++k) {
            auto& ev = comp_e[k];
            ev.resize(comp_size);
            const auto& pp = pp_list[k];
            for (unsigned t = 0; t <= tx_max; ++t) {
              const double ex = pp.cij * pp.h[0].at(ax, bx, t);
              for (unsigned u = 0; u <= ty_max; ++u) {
                const double ey = ex * pp.h[1].at(ay, by, u);
                double* row = ev.data() + (static_cast<std::size_t>(t) * dim_y + u) * dim_z;
                for (unsigned v = 0; v <= tz_max; ++v) {
                  row[v] = ey * pp.h[2].at(az, bz, v);
                }
              }
            }
          }
          const unsigned max_L = 2 * lab_comp;
          const unsigned dim_r = max_L + 1;
          const double norm = ao_i.component_normalization * ao_j.component_normalization;
          const double norm2 = norm * norm;
          double diag = 0.0;
          for (std::size_t k1 = 0; k1 < npp; ++k1) {
            const auto& p1 = pp_list[k1];
            const auto& e1 = comp_e[k1];
            for (std::size_t k2 = k1; k2 < npp; ++k2) {
              const auto& p2 = pp_list[k2];
              const auto& e2 = comp_e[k2];
              const double rho = p1.p_exp * p2.p_exp / (p1.p_exp + p2.p_exp);
              const double prefactor =
                  kTwoPiFiveHalves / (p1.p_exp * p2.p_exp * std::sqrt(p1.p_exp + p2.p_exp));
              const double sym = (k1 == k2) ? 1.0 : 2.0;
              fill_coulomb_scalar(max_L, rho, p1.center[0] - p2.center[0],
                                  p1.center[1] - p2.center[1], p1.center[2] - p2.center[2], 0.0,
                                  r_cur, r_prev);
              double sum = 0.0;
              for (unsigned t = 0; t <= tx_max; ++t) {
                for (unsigned u = 0; u <= ty_max; ++u) {
                  const double* e1_row =
                      e1.data() + (static_cast<std::size_t>(t) * dim_y + u) * dim_z;
                  for (unsigned v = 0; v <= tz_max; ++v) {
                    const double v1 = e1_row[v];
                    if (v1 == 0.0) continue;
                    double inner = 0.0;
                    for (unsigned tau = 0; tau <= tx_max; ++tau) {
                      const std::size_t t_off = static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                      for (unsigned nu = 0; nu <= ty_max; ++nu) {
                        const double* e2_row =
                            e2.data() + (static_cast<std::size_t>(tau) * dim_y + nu) * dim_z;
                        const double* r_row =
                            r_cur.data() + t_off + static_cast<std::size_t>(u + nu) * dim_r + v;
                        for (unsigned phi = 0; phi <= tz_max; ++phi) {
                          const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                          inner += sign * e2_row[phi] * r_row[phi];
                        }
                      }
                    }
                    sum += v1 * inner;
                  }
                }
              }
              const double term = prefactor * sum;
              if (k1 == k2) {
                const double p_diag = term * norm2;
                if (!std::isfinite(p_diag))
                  throw std::runtime_error("nonfinite DF primitive Schwarz diagonal");
                prim_max_diag[k1] = std::max(prim_max_diag[k1], std::max(0.0, p_diag));
              }
              diag += sym * term;
            }
          }
          const double value = diag * norm2;
          if (!std::isfinite(value)) throw std::runtime_error("nonfinite DF Schwarz diagonal");
          max_diag = std::max(max_diag, std::max(0.0, value));
        }
      }
      bounds[idx] = std::sqrt(max_diag);
      const std::size_t base = pair_prim_offsets[idx];
      for (std::size_t k = 0; k < npp; ++k) {
        prim_pair_bounds[base + pp_list[k].local_idx] = std::sqrt(prim_max_diag[k]);
      }
    }
  });
  return bounds;
}

std::vector<AoView> expand_cartesian_aos(const core::System& system) {
  std::vector<AoView> aos;
  aos.reserve(molecule::cartesian_ao_count(system));
  for (const core::Shell& shell : system.shells) {
    for (const molecule::CartesianComponent& component :
         molecule::cartesian_components(shell.angular_momentum)) {
      aos.push_back({&shell, component, molecule::cartesian_component_normalization(component)});
    }
  }
  return aos;
}

struct GlobalExpansionTerm {
  std::size_t cartesian_ao{};
  double coefficient{};
};

using GlobalAoExpansion = std::vector<GlobalExpansionTerm>;

std::vector<GlobalAoExpansion> spherical_expansions(const core::System& system) {
  std::vector<GlobalAoExpansion> expansions;
  expansions.reserve(molecule::ao_count(system));
  std::size_t cartesian_offset = 0;
  for (const core::Shell& shell : system.shells) {
    const std::vector<molecule::CartesianComponent> components =
        molecule::cartesian_components(shell.angular_momentum);
    for (const molecule::AoExpansion& shell_expansion :
         molecule::ao_expansions(shell.angular_momentum, GENERATIVEQC_BASIS_SPHERICAL)) {
      GlobalAoExpansion expansion;
      expansion.reserve(shell_expansion.size());
      for (const molecule::CartesianExpansionTerm& term : shell_expansion) {
        const auto component = std::find(components.begin(), components.end(), term.component);
        if (component == components.end()) {
          throw std::logic_error("spherical expansion references an unknown Cartesian AO");
        }
        expansion.push_back(
            {cartesian_offset + static_cast<std::size_t>(component - components.begin()),
             term.coefficient});
      }
      expansions.push_back(std::move(expansion));
    }
    cartesian_offset += components.size();
  }
  return expansions;
}

std::vector<GlobalAoExpansion> public_ao_expansions(const core::System& system) {
  if (system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL) {
    return spherical_expansions(system);
  }
  std::vector<GlobalAoExpansion> expansions;
  const std::size_t count = molecule::cartesian_ao_count(system);
  expansions.reserve(count);
  for (std::size_t ao = 0; ao < count; ++ao) {
    expansions.push_back({{ao, 1.0}});
  }
  return expansions;
}

std::vector<double> transform_matrix(const double* source, std::size_t cartesian_count,
                                     const std::vector<GlobalAoExpansion>& target_aos) {
  const std::size_t target_count = target_aos.size();
  std::vector<double> transformed(target_count * target_count, 0.0);
  if (target_count < 256) {
    for (std::size_t p = 0; p < target_count; ++p) {
      for (std::size_t q = 0; q < target_count; ++q) {
        double value = 0.0;
        for (const GlobalExpansionTerm& i : target_aos[p]) {
          for (const GlobalExpansionTerm& j : target_aos[q]) {
            value += i.coefficient * j.coefficient *
                     source[matrix_index(i.cartesian_ao, j.cartesian_ao, cartesian_count)];
          }
        }
        transformed[matrix_index(p, q, target_count)] = value;
      }
    }
    return transformed;
  }
  // Separable two-step parallel transform: tmp[p, c] = sum_i C_pi * S[i, c],
  // transformed[p, q] = sum_j C_qj * tmp[p, j] (reduces k^2 -> 2k and scales across threads).
  run_df_host_parallel(target_count, [&](unsigned tid, unsigned active) {
    std::vector<double> row_tmp(cartesian_count, 0.0);
    for (std::size_t p = tid; p < target_count; p += active) {
      std::fill(row_tmp.begin(), row_tmp.end(), 0.0);
      for (const GlobalExpansionTerm& i : target_aos[p]) {
        const double ci = i.coefficient;
        const double* src_row = source + i.cartesian_ao * cartesian_count;
        for (std::size_t c = 0; c < cartesian_count; ++c) row_tmp[c] += ci * src_row[c];
      }
      double* dst_row = transformed.data() + p * target_count;
      for (std::size_t q = 0; q < target_count; ++q) {
        double acc = 0.0;
        for (const GlobalExpansionTerm& j : target_aos[q]) {
          acc += j.coefficient * row_tmp[j.cartesian_ao];
        }
        dst_row[q] = acc;
      }
    }
  });
  return transformed;
}

std::vector<double> transform_three_center(
    const double* source, std::size_t cartesian_count, std::size_t cartesian_auxiliary_count,
    const std::vector<GlobalAoExpansion>& target_aos,
    const std::vector<GlobalAoExpansion>& target_auxiliary_aos) {
  const std::size_t target_count = target_aos.size();
  const std::size_t target_auxiliary_count = target_auxiliary_aos.size();
  std::vector<double> transformed(target_count * target_count * target_auxiliary_count, 0.0);
  if (target_count == 0 || target_auxiliary_count == 0) return transformed;

  // Separable three-step contraction (O(k^3) -> O(3k)) parallelized over the
  // outer target AO index p. Per-worker scratch is O(cart_n * cart_aux),
  // avoiding any full O(N^2 * N_aux) intermediate tensor allocation.
  const std::size_t cart_slice_size = cartesian_count * cartesian_auxiliary_count;
  auto run_range = [&](unsigned tid, unsigned active) {
    std::vector<double> slice_p;
    std::vector<double> row_pq(cartesian_auxiliary_count, 0.0);
    for (std::size_t p = tid; p < target_count; p += active) {
      const auto& exp_p = target_aos[p];
      const double* slice_ptr = nullptr;
      if (exp_p.size() == 1 && exp_p[0].coefficient == 1.0) {
        slice_ptr = source + exp_p[0].cartesian_ao * cart_slice_size;
      } else {
        slice_p.assign(cart_slice_size, 0.0);
        for (const GlobalExpansionTerm& i : exp_p) {
          const double ci = i.coefficient;
          const double* src_slice = source + i.cartesian_ao * cart_slice_size;
          for (std::size_t idx = 0; idx < cart_slice_size; ++idx) {
            slice_p[idx] += ci * src_slice[idx];
          }
        }
        slice_ptr = slice_p.data();
      }
      for (std::size_t q = 0; q < target_count; ++q) {
        const auto& exp_q = target_aos[q];
        const double* row_ptr = nullptr;
        if (exp_q.size() == 1 && exp_q[0].coefficient == 1.0) {
          row_ptr = slice_ptr + exp_q[0].cartesian_ao * cartesian_auxiliary_count;
        } else {
          std::fill(row_pq.begin(), row_pq.end(), 0.0);
          for (const GlobalExpansionTerm& j : exp_q) {
            const double cj = j.coefficient;
            const double* s1_row = slice_ptr + j.cartesian_ao * cartesian_auxiliary_count;
            for (std::size_t c = 0; c < cartesian_auxiliary_count; ++c) {
              row_pq[c] += cj * s1_row[c];
            }
          }
          row_ptr = row_pq.data();
        }
        double* dst = transformed.data() + (p * target_count + q) * target_auxiliary_count;
        for (std::size_t auxiliary = 0; auxiliary < target_auxiliary_count; ++auxiliary) {
          double acc = 0.0;
          for (const GlobalExpansionTerm& item : target_auxiliary_aos[auxiliary]) {
            acc += item.coefficient * row_ptr[item.cartesian_ao];
          }
          dst[auxiliary] = acc;
        }
      }
    }
  };
  if (transformed.size() >= 4096) {
    run_df_host_parallel(target_count, run_range);
  } else {
    run_range(0U, 1U);
  }
  return transformed;
}

// Contract one primitive shell triple (si, sj, sp) using hoisted Hermite and
// Coulomb/F12 auxiliary tables. Computes the exact same McMurchie-Davidson
// contraction as per-AO primitive_{f12_,}eri_cartesian while evaluating
// fill_hermite and fill_coulomb/fill_f12_geminal once per shell triple instead
// of once per Cartesian component triple (up to 21^3 = 9261x reduction for h).
template <class FillAuxFn>
void accumulate_shell_triple_3c(const std::vector<AoView>& orbital_aos,
                                const std::vector<AoView>& auxiliary_aos,
                                const CartesianShellSpan& span_i, const CartesianShellSpan& span_j,
                                const CartesianShellSpan& span_p, const Vec3& center_i,
                                const Vec3& center_j, const Vec3& center_p,
                                const core::Shell& shell_i, const core::Shell& shell_j,
                                const core::Shell& shell_p, std::size_t nbf, std::size_t naux,
                                std::size_t ncoord, FillAuxFn&& fill_aux,
                                std::vector<double>& out_val, std::vector<double>& out_deriv) {
  const unsigned la = span_i.angular_momentum;
  const unsigned lb = span_j.angular_momentum;
  const unsigned lc = span_p.angular_momentum;
  const unsigned lab = la + lb;
  const unsigned dim_ab = lab + 1;
  const std::size_t g_stride =
      static_cast<std::size_t>(dim_ab) * static_cast<std::size_t>(dim_ab) * dim_ab;
  const std::size_t tensor_size = nbf * nbf * naux;
  const bool same_shell = (span_i.shell_index == span_j.shell_index);

  std::vector<double> g_val(g_stride, 0.0);
  std::vector<double> g_deriv;
  std::vector<double> sum_deriv;
  if (ncoord > 0) {
    g_deriv.assign(g_stride * ncoord, 0.0);
    sum_deriv.assign(ncoord, 0.0);
  }

  for (const core::Primitive& prim_i : shell_i.primitives) {
    for (const core::Primitive& prim_j : shell_j.primitives) {
      const double p_exp = prim_i.exponent + prim_j.exponent;
      const Vec3 prod_p = product_center(prim_i.exponent, center_i, prim_j.exponent, center_j);
      const std::array<HermiteCoefficients, 3> h_ab{
          fill_hermite(la, lb, prod_p[0], center_i[0], center_j[0], prim_i.exponent,
                       prim_j.exponent),
          fill_hermite(la, lb, prod_p[1], center_i[1], center_j[1], prim_i.exponent,
                       prim_j.exponent),
          fill_hermite(la, lb, prod_p[2], center_i[2], center_j[2], prim_i.exponent,
                       prim_j.exponent)};
      const double cij = prim_i.coefficient * prim_j.coefficient;

      for (const core::Primitive& prim_p : shell_p.primitives) {
        const double q_exp = prim_p.exponent;
        const double rho = p_exp * q_exp / (p_exp + q_exp);
        const double prefactor =
            2.0 * std::pow(std::numbers::pi, 2.5) / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
        const double prim_weight = prefactor * cij * prim_p.coefficient;
        const std::array<HermiteCoefficients, 3> h_c{
            fill_hermite(lc, 0, center_p[0], center_p[0], center_p[0], q_exp, 0.0),
            fill_hermite(lc, 0, center_p[1], center_p[1], center_p[1], q_exp, 0.0),
            fill_hermite(lc, 0, center_p[2], center_p[2], center_p[2], q_exp, 0.0)};
        const CoulombAuxiliary aux = fill_aux(lab + lc, rho, prod_p, center_p);

        for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
          const std::size_t p_idx = span_p.ao_begin + lp;
          const AoView& aux_ao = auxiliary_aos[p_idx];
          const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1], cz = aux_ao.angular[2];
          const double w_p = prim_weight * aux_ao.component_normalization;

          if (ncoord == 0) {
            for (unsigned t = 0; t <= lab; ++t) {
              for (unsigned u = 0; u + t <= lab; ++u) {
                for (unsigned v = 0; v + u + t <= lab; ++v) {
                  double acc = 0.0;
                  for (unsigned tau = 0; tau <= cx; ++tau) {
                    const double ex = h_c[0].at(cx, 0, tau).value;
                    if (ex == 0.0) continue;
                    for (unsigned nu = 0; nu <= cy; ++nu) {
                      const double ey = ex * h_c[1].at(cy, 0, nu).value;
                      if (ey == 0.0) continue;
                      for (unsigned phi = 0; phi <= cz; ++phi) {
                        const double ez = h_c[2].at(cz, 0, phi).value;
                        if (ez == 0.0) continue;
                        const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                        acc += sign * ey * ez * aux.at(0, t + tau, u + nu, v + phi).value;
                      }
                    }
                  }
                  g_val[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] = acc;
                }
              }
            }
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i_idx = span_i.ao_begin + li;
              const AoView& ao_i = orbital_aos[i_idx];
              const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
              const double w_ip = w_p * ao_i.component_normalization;
              const std::size_t lj_start = same_shell ? li : 0;
              for (std::size_t lj = lj_start; lj < span_j.ao_count; ++lj) {
                const std::size_t j_idx = span_j.ao_begin + lj;
                const AoView& ao_j = orbital_aos[j_idx];
                const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                double sum = 0.0;
                for (unsigned t = 0; t <= ax + bx; ++t) {
                  const double ex = h_ab[0].at(ax, bx, t).value;
                  if (ex == 0.0) continue;
                  for (unsigned u = 0; u <= ay + by; ++u) {
                    const double ey = ex * h_ab[1].at(ay, by, u).value;
                    if (ey == 0.0) continue;
                    const double* g_row =
                        g_val.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                    for (unsigned v = 0; v <= az + bz; ++v) {
                      const double ez = h_ab[2].at(az, bz, v).value;
                      if (ez != 0.0) sum += ey * ez * g_row[v];
                    }
                  }
                }
                const double contrib = w_ip * ao_j.component_normalization * sum;
                out_val[three_center_index(i_idx, j_idx, p_idx, nbf, naux)] += contrib;
                if (i_idx != j_idx) {
                  out_val[three_center_index(j_idx, i_idx, p_idx, nbf, naux)] += contrib;
                }
              }
            }
          } else {
            // h_c is centered on (center_p, center_p) with beta=0, so its Hermite coefficients
            // are strictly constant with respect to nuclear coordinates (zero derivatives).
            // Flat preallocated buffers avoid O(L^6) per-iteration Jet heap allocations (#3602).
            for (unsigned t = 0; t <= lab; ++t) {
              for (unsigned u = 0; u + t <= lab; ++u) {
                for (unsigned v = 0; v + u + t <= lab; ++v) {
                  const std::size_t g_idx = (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v;
                  double acc_v = 0.0;
                  double* acc_d = g_deriv.data() + g_idx * ncoord;
                  std::fill_n(acc_d, ncoord, 0.0);
                  for (unsigned tau = 0; tau <= cx; ++tau) {
                    const double ex = h_c[0].at(cx, 0, tau).value;
                    if (ex == 0.0) continue;
                    for (unsigned nu = 0; nu <= cy; ++nu) {
                      const double ey = ex * h_c[1].at(cy, 0, nu).value;
                      if (ey == 0.0) continue;
                      for (unsigned phi = 0; phi <= cz; ++phi) {
                        const double ez = h_c[2].at(cz, 0, phi).value;
                        if (ez == 0.0) continue;
                        const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                        const double w_c = sign * ey * ez;
                        const Jet& aux_jet = aux.at(0, t + tau, u + nu, v + phi);
                        acc_v += w_c * aux_jet.value;
                        for (std::size_t c = 0; c < ncoord; ++c) {
                          acc_d[c] += w_c * aux_jet.derivative[c];
                        }
                      }
                    }
                  }
                  g_val[g_idx] = acc_v;
                }
              }
            }
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i_idx = span_i.ao_begin + li;
              const AoView& ao_i = orbital_aos[i_idx];
              const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
              const double w_ip = w_p * ao_i.component_normalization;
              const std::size_t lj_start = same_shell ? li : 0;
              for (std::size_t lj = lj_start; lj < span_j.ao_count; ++lj) {
                const std::size_t j_idx = span_j.ao_begin + lj;
                const AoView& ao_j = orbital_aos[j_idx];
                const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                double sum_v = 0.0;
                std::fill_n(sum_deriv.data(), ncoord, 0.0);
                for (unsigned t = 0; t <= ax + bx; ++t) {
                  const Jet& ex = h_ab[0].at(ax, bx, t);
                  const double ex_v = ex.value;
                  const double* ex_d = ex.derivative.data();
                  for (unsigned u = 0; u <= ay + by; ++u) {
                    const Jet& ey = h_ab[1].at(ay, by, u);
                    const double ey_v = ey.value;
                    const double* ey_d = ey.derivative.data();
                    const double exy_v = ex_v * ey_v;
                    const std::size_t row_base =
                        (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                    const double* gv_row = g_val.data() + row_base;
                    const double* gd_row = g_deriv.data() + row_base * ncoord;
                    for (unsigned v = 0; v <= az + bz; ++v) {
                      const Jet& ez = h_ab[2].at(az, bz, v);
                      const double ez_v = ez.value;
                      const double* ez_d = ez.derivative.data();
                      const double exyz_v = exy_v * ez_v;
                      const double gv = gv_row[v];
                      const double* gd = gd_row + v * ncoord;
                      sum_v += exyz_v * gv;
                      const double eyz_v = ey_v * ez_v;
                      const double exz_v = ex_v * ez_v;
                      for (std::size_t c = 0; c < ncoord; ++c) {
                        const double d_exyz = ex_d[c] * eyz_v + ey_d[c] * exz_v + ez_d[c] * exy_v;
                        sum_deriv[c] += d_exyz * gv + exyz_v * gd[c];
                      }
                    }
                  }
                }
                const double w_all = w_ip * ao_j.component_normalization;
                const std::size_t ijp = three_center_index(i_idx, j_idx, p_idx, nbf, naux);
                out_val[ijp] += w_all * sum_v;
                for (std::size_t c = 0; c < ncoord; ++c) {
                  out_deriv[c * tensor_size + ijp] += w_all * sum_deriv[c];
                }
                if (i_idx != j_idx) {
                  const std::size_t jip = three_center_index(j_idx, i_idx, p_idx, nbf, naux);
                  out_val[jip] += w_all * sum_v;
                  for (std::size_t c = 0; c < ncoord; ++c) {
                    out_deriv[c * tensor_size + jip] += w_all * sum_deriv[c];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

std::vector<double> pullback_matrix_weights(std::span<const double> source,
                                            std::size_t cartesian_count,
                                            const std::vector<GlobalAoExpansion>& public_aos) {
  std::vector<double> result(checked_product(cartesian_count, cartesian_count), 0.0);
  const std::size_t public_count = public_aos.size();
  if (public_count < 256) {
    for (std::size_t p = 0; p < public_count; ++p) {
      for (std::size_t q = 0; q < public_count; ++q) {
        const double weight = source[matrix_index(p, q, public_count)];
        if (weight == 0.0) continue;
        for (const GlobalExpansionTerm& i : public_aos[p]) {
          for (const GlobalExpansionTerm& j : public_aos[q]) {
            result[matrix_index(i.cartesian_ao, j.cartesian_ao, cartesian_count)] +=
                weight * i.coefficient * j.coefficient;
          }
        }
      }
    }
    return result;
  }
  // Separable two-step parallel pullback:
  // 1) tmp[p, c] = sum_q source[p, q] * C[q, c] (parallel over p)
  // 2) result[r, c] = sum_p C[p, r] * tmp[p, c] (parallel over r via transpose adjacency).
  std::vector<double> tmp(checked_product(public_count, cartesian_count), 0.0);
  run_df_host_parallel(public_count, [&](unsigned tid, unsigned active) {
    for (std::size_t p = tid; p < public_count; p += active) {
      const double* src_row = source.data() + p * public_count;
      double* dst_row = tmp.data() + p * cartesian_count;
      for (std::size_t q = 0; q < public_count; ++q) {
        const double w = src_row[q];
        if (w == 0.0) continue;
        for (const GlobalExpansionTerm& j : public_aos[q]) {
          dst_row[j.cartesian_ao] += w * j.coefficient;
        }
      }
    }
  });
  std::vector<std::vector<std::pair<std::size_t, double>>> cart_to_pub(cartesian_count);
  for (std::size_t p = 0; p < public_count; ++p) {
    for (const GlobalExpansionTerm& i : public_aos[p]) {
      cart_to_pub[i.cartesian_ao].emplace_back(p, i.coefficient);
    }
  }
  run_df_host_parallel(cartesian_count, [&](unsigned tid, unsigned active) {
    for (std::size_t r = tid; r < cartesian_count; r += active) {
      double* dst_row = result.data() + r * cartesian_count;
      for (const auto& [p, coeff] : cart_to_pub[r]) {
        const double* tmp_row = tmp.data() + p * cartesian_count;
        for (std::size_t c = 0; c < cartesian_count; ++c) dst_row[c] += coeff * tmp_row[c];
      }
    }
  });
  return result;
}

std::vector<double> pullback_three_center_weights(
    std::span<const double> source, std::size_t cartesian_count,
    std::size_t cartesian_auxiliary_count, const std::vector<GlobalAoExpansion>& public_aos,
    const std::vector<GlobalAoExpansion>& public_auxiliary_aos) {
  const std::size_t cartesian_matrix = checked_product(cartesian_count, cartesian_count);
  std::vector<double> result(checked_product(cartesian_matrix, cartesian_auxiliary_count), 0.0);
  const std::size_t public_count = public_aos.size();
  const std::size_t public_auxiliary_count = public_auxiliary_aos.size();
  if (public_count == 0 || public_auxiliary_count == 0 || result.empty()) return result;

  // Separable three-step parallel pullback: map each Cartesian orbital index r
  // to its contributing public indices (p, coeff) so workers write disjoint
  // output slices result[r, :, :] with only O(public_aux + cart_aux) scratch.
  std::vector<std::vector<std::pair<std::size_t, double>>> cart_to_pub(cartesian_count);
  for (std::size_t p = 0; p < public_count; ++p) {
    for (const GlobalExpansionTerm& i : public_aos[p]) {
      cart_to_pub[i.cartesian_ao].emplace_back(p, i.coefficient);
    }
  }

  const std::size_t cart_slice_size = cartesian_count * cartesian_auxiliary_count;
  auto run_range = [&](unsigned tid, unsigned active) {
    std::vector<double> pub_aux_row(public_auxiliary_count, 0.0);
    std::vector<double> cart_aux_row(cartesian_auxiliary_count, 0.0);
    for (std::size_t r = tid; r < cartesian_count; r += active) {
      const auto& contributors = cart_to_pub[r];
      if (contributors.empty()) continue;
      double* dst_slice = result.data() + r * cart_slice_size;
      for (std::size_t q = 0; q < public_count; ++q) {
        const auto& exp_q = public_aos[q];
        if (exp_q.empty()) continue;
        const double* pub_ptr = nullptr;
        if (contributors.size() == 1 && contributors[0].second == 1.0) {
          pub_ptr =
              source.data() + (contributors[0].first * public_count + q) * public_auxiliary_count;
        } else {
          std::fill(pub_aux_row.begin(), pub_aux_row.end(), 0.0);
          for (const auto& [p, cp] : contributors) {
            const double* src_row = source.data() + (p * public_count + q) * public_auxiliary_count;
            for (std::size_t a = 0; a < public_auxiliary_count; ++a) {
              pub_aux_row[a] += cp * src_row[a];
            }
          }
          pub_ptr = pub_aux_row.data();
        }
        std::fill(cart_aux_row.begin(), cart_aux_row.end(), 0.0);
        bool nonzero = false;
        for (std::size_t a = 0; a < public_auxiliary_count; ++a) {
          const double w = pub_ptr[a];
          if (w == 0.0) continue;
          nonzero = true;
          for (const GlobalExpansionTerm& item : public_auxiliary_aos[a]) {
            cart_aux_row[item.cartesian_ao] += w * item.coefficient;
          }
        }
        if (!nonzero) continue;
        for (const GlobalExpansionTerm& j : exp_q) {
          const double cj = j.coefficient;
          double* dst_row = dst_slice + j.cartesian_ao * cartesian_auxiliary_count;
          for (std::size_t c = 0; c < cartesian_auxiliary_count; ++c) {
            dst_row[c] += cj * cart_aux_row[c];
          }
        }
      }
    }
  };
  if (result.size() >= 4096) {
    run_df_host_parallel(cartesian_count, run_range);
  } else {
    run_range(0U, 1U);
  }
  return result;
}

std::vector<double> pullback_vector_weights(std::span<const double> source,
                                            std::size_t cartesian_count,
                                            const std::vector<GlobalAoExpansion>& public_aos) {
  std::vector<double> result(cartesian_count, 0.0);
  const std::size_t public_count = public_aos.size();
  for (std::size_t p = 0; p < public_count; ++p) {
    const double weight = source[p];
    if (weight == 0.0) continue;
    for (const GlobalExpansionTerm& i : public_aos[p]) {
      result[i.cartesian_ao] += weight * i.coefficient;
    }
  }
  return result;
}

struct ShellPullback {
  std::size_t pub_begin{};
  std::size_t pub_count{};
  std::size_t cart_begin{};
  std::size_t cart_count{};
  bool is_identity{};
  // Row-major [pub_local * cart_count + cart_local] spherical->Cartesian matrix.
  std::vector<double> coeff;
};

std::vector<ShellPullback> build_shell_pullbacks(const core::System& system) {
  std::vector<ShellPullback> result;
  result.reserve(system.shells.size());
  std::size_t pub_offset = 0;
  std::size_t cart_offset = 0;
  for (const core::Shell& shell : system.shells) {
    const auto components = molecule::cartesian_components(shell.angular_momentum);
    const std::size_t cart_count = components.size();
    ShellPullback entry;
    entry.pub_begin = pub_offset;
    entry.cart_begin = cart_offset;
    entry.cart_count = cart_count;
    if (system.basis_representation == GENERATIVEQC_BASIS_CARTESIAN ||
        shell.angular_momentum <= 1) {
      entry.pub_count = cart_count;
      entry.is_identity = true;
    } else {
      const auto expansions =
          molecule::ao_expansions(shell.angular_momentum, GENERATIVEQC_BASIS_SPHERICAL);
      entry.pub_count = expansions.size();
      entry.is_identity = false;
      entry.coeff.assign(entry.pub_count * cart_count, 0.0);
      for (std::size_t p = 0; p < expansions.size(); ++p) {
        for (const molecule::CartesianExpansionTerm& term : expansions[p]) {
          const auto it = std::find(components.begin(), components.end(), term.component);
          if (it == components.end()) {
            throw std::logic_error("spherical expansion references an unknown Cartesian AO");
          }
          entry.coeff[p * cart_count + static_cast<std::size_t>(it - components.begin())] =
              term.coefficient;
        }
      }
    }
    pub_offset += entry.pub_count;
    cart_offset += cart_count;
    result.push_back(std::move(entry));
  }
  return result;
}

struct ThreeCenterWeightSource {
  std::span<const double> dense;
  std::span<const double> orbital_matrix;
  std::span<const double> auxiliary_vec;
  bool is_factored = false;

  [[nodiscard]] bool factored() const noexcept { return is_factored; }
};

// Pull back one shell-triple block (si, sj, sp) of public three-center weights
// into Cartesian shell-triple storage w_blk[(li * cj + lj) * cp + lp].
// When si != sj, symmetrizes W(si,sj,sp) + W(sj,si,sp); when si == sj,
// symmetrizes upper triangle li < lj so callers index lj >= (same_shell ? li : 0).
// Returns true if any entry in the contracted triangle is nonzero.
bool pullback_shell_triple_dense(std::span<const double> dense, std::size_t public_nbf,
                                 std::size_t public_naux, const ShellPullback& pb_i,
                                 const ShellPullback& pb_j, const ShellPullback& pb_p,
                                 bool same_shell, std::vector<double>& t1, std::vector<double>& t2,
                                 std::vector<double>& w_blk) {
  const std::size_t pi_n = pb_i.pub_count, ci = pb_i.cart_count;
  const std::size_t pj_n = pb_j.pub_count, cj = pb_j.cart_count;
  const std::size_t pp_n = pb_p.pub_count, cp = pb_p.cart_count;
  const std::size_t t1_size = pi_n * pj_n * cp;
  if (t1.size() < t1_size) t1.resize(t1_size);
  bool t1_nonzero = false;
  for (std::size_t pi = 0; pi < pi_n; ++pi) {
    const std::size_t gpi = pb_i.pub_begin + pi;
    for (std::size_t pj = 0; pj < pj_n; ++pj) {
      const std::size_t gpj = pb_j.pub_begin + pj;
      const double* row_ij = dense.data() + (gpi * public_nbf + gpj) * public_naux + pb_p.pub_begin;
      const double* row_ji =
          same_shell ? nullptr
                     : (dense.data() + (gpj * public_nbf + gpi) * public_naux + pb_p.pub_begin);
      double* dst = t1.data() + (pi * pj_n + pj) * cp;
      if (pb_p.is_identity) {
        for (std::size_t pp = 0; pp < pp_n; ++pp) {
          const double w = row_ij[pp] + (row_ji ? row_ji[pp] : 0.0);
          dst[pp] = w;
          if (w != 0.0) t1_nonzero = true;
        }
      } else {
        std::fill_n(dst, cp, 0.0);
        for (std::size_t pp = 0; pp < pp_n; ++pp) {
          const double w = row_ij[pp] + (row_ji ? row_ji[pp] : 0.0);
          if (w == 0.0) continue;
          t1_nonzero = true;
          const double* c_row = pb_p.coeff.data() + pp * cp;
          for (std::size_t lp = 0; lp < cp; ++lp) dst[lp] += w * c_row[lp];
        }
      }
    }
  }
  if (!t1_nonzero) return false;

  const double* src_t2 = t1.data();
  if (!pb_j.is_identity) {
    const std::size_t t2_size = pi_n * cj * cp;
    if (t2.size() < t2_size) t2.resize(t2_size);
    std::fill_n(t2.data(), t2_size, 0.0);
    for (std::size_t pi = 0; pi < pi_n; ++pi) {
      for (std::size_t pj = 0; pj < pj_n; ++pj) {
        const double* s_row = t1.data() + (pi * pj_n + pj) * cp;
        const double* cj_row = pb_j.coeff.data() + pj * cj;
        for (std::size_t lj = 0; lj < cj; ++lj) {
          const double c = cj_row[lj];
          if (c == 0.0) continue;
          double* d_row = t2.data() + (pi * cj + lj) * cp;
          for (std::size_t lp = 0; lp < cp; ++lp) d_row[lp] += c * s_row[lp];
        }
      }
    }
    src_t2 = t2.data();
  }

  const std::size_t blk_size = ci * cj * cp;
  if (w_blk.size() < blk_size) w_blk.resize(blk_size);
  if (pb_i.is_identity) {
    std::copy_n(src_t2, blk_size, w_blk.data());
  } else {
    std::fill_n(w_blk.data(), blk_size, 0.0);
    const std::size_t slice = cj * cp;
    for (std::size_t pi = 0; pi < pi_n; ++pi) {
      const double* s_slice = src_t2 + pi * slice;
      const double* ci_row = pb_i.coeff.data() + pi * ci;
      for (std::size_t li = 0; li < ci; ++li) {
        const double c = ci_row[li];
        if (c == 0.0) continue;
        double* d_slice = w_blk.data() + li * slice;
        for (std::size_t k = 0; k < slice; ++k) d_slice[k] += c * s_slice[k];
      }
    }
  }

  if (same_shell) {
    for (std::size_t li = 0; li < ci; ++li) {
      for (std::size_t lj = li + 1; lj < ci; ++lj) {
        double* upper = w_blk.data() + (li * ci + lj) * cp;
        const double* lower = w_blk.data() + (lj * ci + li) * cp;
        for (std::size_t lp = 0; lp < cp; ++lp) upper[lp] += lower[lp];
      }
    }
  }

  for (std::size_t li = 0; li < ci; ++li) {
    for (std::size_t lj = same_shell ? li : 0; lj < cj; ++lj) {
      const double* row = w_blk.data() + (li * cj + lj) * cp;
      for (std::size_t lp = 0; lp < cp; ++lp) {
        if (row[lp] != 0.0) return true;
      }
    }
  }
  return false;
}

bool pullback_shell_triple_factored(std::span<const double> cart_orb,
                                    std::span<const double> cart_aux, std::size_t cartesian_nbf,
                                    const CartesianShellSpan& span_i,
                                    const CartesianShellSpan& span_j,
                                    const CartesianShellSpan& span_p, bool same_shell,
                                    std::vector<double>& w_blk) {
  const std::size_t ci = span_i.ao_count;
  const std::size_t cj = span_j.ao_count;
  const std::size_t cp = span_p.ao_count;
  bool aux_nonzero = false;
  for (std::size_t lp = 0; lp < cp; ++lp) {
    if (cart_aux[span_p.ao_begin + lp] != 0.0) {
      aux_nonzero = true;
      break;
    }
  }
  if (!aux_nonzero) return false;
  const std::size_t blk_size = ci * cj * cp;
  if (w_blk.size() < blk_size) w_blk.resize(blk_size);
  bool any_nonzero = false;
  for (std::size_t li = 0; li < ci; ++li) {
    const std::size_t i = span_i.ao_begin + li;
    for (std::size_t lj = same_shell ? li : 0; lj < cj; ++lj) {
      const std::size_t j = span_j.ao_begin + lj;
      const double orb_w = (i == j) ? cart_orb[matrix_index(i, j, cartesian_nbf)]
                                    : (cart_orb[matrix_index(i, j, cartesian_nbf)] +
                                       cart_orb[matrix_index(j, i, cartesian_nbf)]);
      double* dst = w_blk.data() + (li * cj + lj) * cp;
      if (orb_w == 0.0) {
        std::fill_n(dst, cp, 0.0);
        continue;
      }
      for (std::size_t lp = 0; lp < cp; ++lp) {
        const double w = orb_w * cart_aux[span_p.ao_begin + lp];
        dst[lp] = w;
        if (w != 0.0) any_nonzero = true;
      }
    }
  }
  return any_nonzero;
}

std::vector<double> contract_weighted_range_density_fitting_derivative_impl(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, ThreeCenterWeightSource three_center_source,
    double omega, [[maybe_unused]] std::size_t max_extra_doubles) {
  if (!std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("DF range omega must be finite and nonnegative");
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  const std::size_t public_nbf = molecule::ao_count(orbital_system);
  const std::size_t public_naux = molecule::ao_count(auxiliary_system);
  const std::size_t public_matrix = checked_product(public_nbf, public_nbf);
  const std::size_t metric_size = checked_product(public_naux, public_naux);
  if (metric_weights.size() != metric_size) {
    throw std::invalid_argument("weighted DF derivative dimensions are inconsistent");
  }
  const auto finite = [](double value) { return std::isfinite(value); };
  if (!std::all_of(metric_weights.begin(), metric_weights.end(), finite)) {
    throw std::invalid_argument("weighted DF derivative requires finite weights");
  }
  if (three_center_source.factored()) {
    if (three_center_source.orbital_matrix.size() != public_matrix ||
        three_center_source.auxiliary_vec.size() != public_naux) {
      throw std::invalid_argument("weighted DF derivative dimensions are inconsistent");
    }
    if (!std::all_of(three_center_source.orbital_matrix.begin(),
                     three_center_source.orbital_matrix.end(), finite) ||
        !std::all_of(three_center_source.auxiliary_vec.begin(),
                     three_center_source.auxiliary_vec.end(), finite)) {
      throw std::invalid_argument("weighted DF derivative requires finite weights");
    }
  } else {
    const std::size_t three_center_size = checked_product(public_matrix, public_naux);
    if (three_center_source.dense.size() != three_center_size) {
      throw std::invalid_argument("weighted DF derivative dimensions are inconsistent");
    }
    if (!std::all_of(three_center_source.dense.begin(), three_center_source.dense.end(), finite)) {
      throw std::invalid_argument("weighted DF derivative requires finite weights");
    }
  }

  const bool generated_supported =
      std::all_of(orbital_system.shells.begin(), orbital_system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 3; }) &&
      std::all_of(auxiliary_system.shells.begin(), auxiliary_system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 3; });
  const std::size_t ncoord = checked_product(orbital_system.atoms.size(), std::size_t{3});
  const std::vector<GlobalAoExpansion> public_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
  const std::size_t cartesian_nbf = orbital_aos.size();
  const std::size_t cartesian_naux = auxiliary_aos.size();
  const auto orb_spans = group_cartesian_shells(orbital_system);
  const auto aux_spans = group_cartesian_shells(auxiliary_system);
  const std::vector<ShellPullback> orb_pullbacks = three_center_source.factored()
                                                       ? std::vector<ShellPullback>{}
                                                       : build_shell_pullbacks(orbital_system);
  const std::vector<ShellPullback> aux_pullbacks = three_center_source.factored()
                                                       ? std::vector<ShellPullback>{}
                                                       : build_shell_pullbacks(auxiliary_system);
  const std::vector<double> cart_orb_weights =
      three_center_source.factored()
          ? pullback_matrix_weights(three_center_source.orbital_matrix, cartesian_nbf, public_aos)
          : std::vector<double>{};
  const std::vector<double> cart_aux_weights =
      three_center_source.factored() ? pullback_vector_weights(three_center_source.auxiliary_vec,
                                                               cartesian_naux, public_auxiliary_aos)
                                     : std::vector<double>{};

  std::size_t max_ci = 0;
  for (const auto& span : orb_spans) max_ci = std::max(max_ci, span.ao_count);
  std::size_t max_cp = 0;
  for (const auto& span : aux_spans) max_cp = std::max(max_cp, span.ao_count);
  std::size_t max_pi = 0;
  for (const auto& pb : orb_pullbacks) max_pi = std::max(max_pi, pb.pub_count);
  const std::size_t per_worker_staging =
      three_center_source.factored()
          ? (max_ci * max_ci * max_cp)
          : (max_pi * max_pi * max_cp + max_pi * max_ci * max_cp + max_ci * max_ci * max_cp);
  if (max_extra_doubles < std::numeric_limits<std::size_t>::max() &&
      per_worker_staging > max_extra_doubles) {
    throw std::length_error("density-fitting derivative shell staging exceeds memory budget");
  }

  const auto bounded_workers = [&](std::size_t items, std::size_t worker_staging_doubles) {
    unsigned workers = df_host_worker_count(items);
    if (max_extra_doubles < std::numeric_limits<std::size_t>::max() && workers > 1U) {
      const std::size_t per_worker = ncoord + worker_staging_doubles;
      if (per_worker > 0) {
        const std::size_t budget_workers = max_extra_doubles / per_worker;
        if (budget_workers < workers) workers = static_cast<unsigned>(budget_workers);
      }
    }
    return std::max(workers, 1U);
  };

  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
  for (std::size_t si = 0; si < orb_spans.size(); ++si) {
    for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
  }

  if (three_center_source.factored()) {
    // Fast scalar McMurchie-Davidson Hermite J-engine nuclear derivative for
    // rank-1 factored pure-Coulomb weights W(mu,nu,P) = D(mu,nu) * c(P).
    // Works for arbitrary angular momentum (s/p/d/f/g/h+) and all omega >= 0:
    //  - Uses dR_{0,T,U,V}/dP_x = R_{0,T+1,U,V} so the inner sp loop is 100%
    //    scalar FP64 with ZERO Jet objects.
    //  - Hoists orbital Hermite tables (D_H, dD_H/dA, dD_H/dB) outside the sp
    //    loop and auxiliary Hermite vectors C_H outside the (si, sj) loop.
    const auto aux_hermite = precompute_aux_shell_hermite(auxiliary_system);
    std::vector<double> result(ncoord, 0.0);

    // 1. Two-center metric derivative (shell-pair scalar MD with L+1).
    {
      const std::vector<double> cartesian_metric_weights =
          pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);
      std::vector<std::pair<std::size_t, std::size_t>> metric_shell_pairs;
      metric_shell_pairs.reserve(aux_spans.size() * (aux_spans.size() + 1) / 2);
      for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
        const std::size_t atom_a = auxiliary_system.shells[sp].atom_index;
        for (std::size_t sq = sp; sq < aux_spans.size(); ++sq) {
          // Translation invariance: two-center integral on one atom has zero gradient.
          if (atom_a == auxiliary_system.shells[sq].atom_index) continue;
          const auto& span_p = aux_spans[sp];
          const auto& span_q = aux_spans[sq];
          bool any_nonzero = false;
          for (std::size_t lp = 0; lp < span_p.ao_count && !any_nonzero; ++lp) {
            const std::size_t p = span_p.ao_begin + lp;
            for (std::size_t lq = 0; lq < span_q.ao_count; ++lq) {
              const std::size_t q = span_q.ao_begin + lq;
              const double ext = cartesian_metric_weights[matrix_index(p, q, cartesian_naux)] +
                                 cartesian_metric_weights[matrix_index(q, p, cartesian_naux)];
              if (ext != 0.0) {
                any_nonzero = true;
                break;
              }
            }
          }
          if (any_nonzero) metric_shell_pairs.emplace_back(sp, sq);
        }
      }
      const unsigned nthreads = bounded_workers(metric_shell_pairs.size(), 0);
      std::vector<std::vector<double>> partials;
      if (nthreads > 1U) partials.assign(nthreads, std::vector<double>(ncoord, 0.0));
      run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
        auto& local = nthreads > 1U ? partials[tid] : result;
        std::vector<double> r_cur, r_prev, wp_h;
        for (std::size_t idx = tid; idx < metric_shell_pairs.size(); idx += active) {
          const auto [sp, sq] = metric_shell_pairs[idx];
          const auto& span_p = aux_spans[sp];
          const auto& span_q = aux_spans[sq];
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const core::Shell& shell_q = auxiliary_system.shells[sq];
          const std::size_t atom_a = shell_p.atom_index;
          const std::size_t atom_b = shell_q.atom_index;
          const auto& pos_a = orbital_system.atoms[atom_a].position;
          const auto& pos_b = orbital_system.atoms[atom_b].position;
          const double dx = pos_a[0] - pos_b[0];
          const double dy = pos_a[1] - pos_b[1];
          const double dz = pos_a[2] - pos_b[2];
          const unsigned lp = span_p.angular_momentum;
          const unsigned lq = span_q.angular_momentum;
          const unsigned dim_p = lp + 1;
          const unsigned dim_r = lp + lq + 2;
          const std::size_t p_cube = static_cast<std::size_t>(dim_p) * dim_p * dim_p;
          if (wp_h.size() < p_cube) wp_h.resize(p_cube);

          double gx = 0.0, gy = 0.0, gz = 0.0;
          for (std::size_t ip = 0; ip < shell_p.primitives.size(); ++ip) {
            const auto& prim_p = shell_p.primitives[ip];
            const auto& hp = aux_hermite[sp].prim_hermite[ip];
            const double p_exp = prim_p.exponent;
            for (std::size_t iq = 0; iq < shell_q.primitives.size(); ++iq) {
              const auto& prim_q = shell_q.primitives[iq];
              const auto& hq = aux_hermite[sq].prim_hermite[iq];
              const double q_exp = prim_q.exponent;
              const double rho = p_exp * q_exp / (p_exp + q_exp);
              const double prefactor =
                  kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
              const double prim_w = prefactor * prim_p.coefficient * prim_q.coefficient;
              fill_coulomb_scalar(lp + lq + 1, rho, dx, dy, dz, omega, r_cur, r_prev);

              for (std::size_t lq_idx = 0; lq_idx < span_q.ao_count; ++lq_idx) {
                const std::size_t q_ao = span_q.ao_begin + lq_idx;
                const AoView& ao_q = auxiliary_aos[q_ao];
                const unsigned bx = ao_q.angular[0], by = ao_q.angular[1], bz = ao_q.angular[2];
                // Contract Cartesian metric weights into Hermite coefficients for shell p.
                std::fill_n(wp_h.data(), p_cube, 0.0);
                bool any_w = false;
                for (std::size_t lp_idx = 0; lp_idx < span_p.ao_count; ++lp_idx) {
                  const std::size_t p_ao = span_p.ao_begin + lp_idx;
                  const double ext =
                      cartesian_metric_weights[matrix_index(p_ao, q_ao, cartesian_naux)] +
                      cartesian_metric_weights[matrix_index(q_ao, p_ao, cartesian_naux)];
                  if (ext == 0.0) continue;
                  any_w = true;
                  const AoView& ao_p = auxiliary_aos[p_ao];
                  const unsigned ax = ao_p.angular[0], ay = ao_p.angular[1], az = ao_p.angular[2];
                  const double wp =
                      ext * prim_w * ao_p.component_normalization * ao_q.component_normalization;
                  for (unsigned t = 0; t <= ax; ++t) {
                    const double ex = wp * hp.at(ax, 0, t);
                    if (ex == 0.0) continue;
                    for (unsigned u = 0; u <= ay; ++u) {
                      const double ey = ex * hp.at(ay, 0, u);
                      if (ey == 0.0) continue;
                      double* dst = wp_h.data() + (static_cast<std::size_t>(t) * dim_p + u) * dim_p;
                      for (unsigned v = 0; v <= az; ++v) {
                        const double ez = hp.at(az, 0, v);
                        if (ez != 0.0) dst[v] += ey * ez;
                      }
                    }
                  }
                }
                if (!any_w) continue;
                for (unsigned tau = 0; tau <= bx; ++tau) {
                  const double qx = hq.at(bx, 0, tau);
                  if (qx == 0.0) continue;
                  for (unsigned nu = 0; nu <= by; ++nu) {
                    const double qy = qx * hq.at(by, 0, nu);
                    if (qy == 0.0) continue;
                    for (unsigned phi = 0; phi <= bz; ++phi) {
                      const double qz = hq.at(bz, 0, phi);
                      if (qz == 0.0) continue;
                      const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                      const double cq = sign * qy * qz;
                      for (unsigned t = 0; t <= lp; ++t) {
                        const std::size_t t0_off =
                            static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                        const std::size_t t1_off =
                            static_cast<std::size_t>(t + tau + 1) * dim_r * dim_r;
                        for (unsigned u = 0; u + t <= lp; ++u) {
                          const double* wp_row =
                              wp_h.data() + (static_cast<std::size_t>(t) * dim_p + u) * dim_p;
                          const double* rx_row = r_cur.data() + t1_off +
                                                 static_cast<std::size_t>(u + nu) * dim_r + phi;
                          const double* ry_row = r_cur.data() + t0_off +
                                                 static_cast<std::size_t>(u + nu + 1) * dim_r + phi;
                          const double* rz_row = r_cur.data() + t0_off +
                                                 static_cast<std::size_t>(u + nu) * dim_r +
                                                 (phi + 1);
                          for (unsigned v = 0; v + u + t <= lp; ++v) {
                            const double w = wp_row[v];
                            if (w == 0.0) continue;
                            const double wc = w * cq;
                            gx += wc * rx_row[v];
                            gy += wc * ry_row[v];
                            gz += wc * rz_row[v];
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          local[3 * atom_a] += gx;
          local[3 * atom_a + 1] += gy;
          local[3 * atom_a + 2] += gz;
          local[3 * atom_b] -= gx;
          local[3 * atom_b + 1] -= gy;
          local[3 * atom_b + 2] -= gz;
        }
      });
      for (const auto& local : partials) {
        for (std::size_t c = 0; c < ncoord; ++c) result[c] += local[c];
      }
    }

    // 2. Three-center factored derivative via Hermite J-engine.
    {
      // Precompute auxiliary Hermite coefficient tables C_H[sp][pp] ONCE.
      struct AuxPrimCoeff {
        double q_exp{};
        std::vector<double> coeff;  // flat [dim_c^3] with (-1)^(tau+nu+phi) baked in
      };
      struct AuxShellCoeff {
        std::size_t atom_index{};
        unsigned lc{};
        bool active{};
        std::vector<AuxPrimCoeff> prims;
      };
      std::vector<AuxShellCoeff> aux_coeffs(aux_spans.size());
      for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
        const auto& span_p = aux_spans[sp];
        const core::Shell& shell_p = auxiliary_system.shells[sp];
        auto& entry = aux_coeffs[sp];
        entry.atom_index = shell_p.atom_index;
        entry.lc = span_p.angular_momentum;
        bool any_nonzero = false;
        for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
          if (cart_aux_weights[span_p.ao_begin + lp] != 0.0) {
            any_nonzero = true;
            break;
          }
        }
        entry.active = any_nonzero;
        if (!any_nonzero) continue;
        const unsigned dim_c = entry.lc + 1;
        const std::size_t c_cube = static_cast<std::size_t>(dim_c) * dim_c * dim_c;
        entry.prims.resize(shell_p.primitives.size());
        for (std::size_t pp = 0; pp < shell_p.primitives.size(); ++pp) {
          const auto& prim_p = shell_p.primitives[pp];
          const auto& hp = aux_hermite[sp].prim_hermite[pp];
          auto& pc = entry.prims[pp];
          pc.q_exp = prim_p.exponent;
          pc.coeff.assign(c_cube, 0.0);
          for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
            const std::size_t p_ao = span_p.ao_begin + lp;
            const double cw = cart_aux_weights[p_ao];
            if (cw == 0.0) continue;
            const AoView& aux_ao = auxiliary_aos[p_ao];
            const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1], cz = aux_ao.angular[2];
            const double w_p = cw * prim_p.coefficient * aux_ao.component_normalization;
            for (unsigned tau = 0; tau <= cx; ++tau) {
              const double ex = w_p * hp.at(cx, 0, tau);
              if (ex == 0.0) continue;
              for (unsigned nu = 0; nu <= cy; ++nu) {
                const double ey = ex * hp.at(cy, 0, nu);
                if (ey == 0.0) continue;
                double* dst =
                    pc.coeff.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
                for (unsigned phi = 0; phi <= cz; ++phi) {
                  const double ez = hp.at(cz, 0, phi);
                  if (ez == 0.0) continue;
                  const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                  dst[phi] += sign * ey * ez;
                }
              }
            }
          }
        }
      }

      auto make_local_center6 = [&](std::size_t atom, std::size_t slot_offset) {
        Vec3 position;
        for (std::size_t axis = 0; axis < 3; ++axis) {
          position[axis] =
              Jet::variable(orbital_system.atoms[atom].position[axis], 6, slot_offset + axis);
        }
        return position;
      };

      const unsigned nthreads = bounded_workers(shell_pairs.size(), 0);
      std::vector<std::vector<double>> partials;
      if (nthreads > 1U) partials.assign(nthreads, std::vector<double>(ncoord, 0.0));
      run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
        auto& local = nthreads > 1U ? partials[tid] : result;
        std::vector<double> r_cur, r_prev, d_val, d_deriv, v_val;
        for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
          const auto [si, sj] = shell_pairs[idx];
          const auto& span_i = orb_spans[si];
          const auto& span_j = orb_spans[sj];
          const core::Shell& shell_i = orbital_system.shells[si];
          const core::Shell& shell_j = orbital_system.shells[sj];
          const bool same_shell = (si == sj);

          bool any_orb_w = false;
          for (std::size_t li = 0; li < span_i.ao_count && !any_orb_w; ++li) {
            const std::size_t i = span_i.ao_begin + li;
            for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
              const std::size_t j = span_j.ao_begin + lj;
              const double orb_w = (i == j) ? cart_orb_weights[matrix_index(i, j, cartesian_nbf)]
                                            : (cart_orb_weights[matrix_index(i, j, cartesian_nbf)] +
                                               cart_orb_weights[matrix_index(j, i, cartesian_nbf)]);
              if (orb_w != 0.0) {
                any_orb_w = true;
                break;
              }
            }
          }
          if (!any_orb_w) continue;

          const std::size_t atom_a = shell_i.atom_index;
          const std::size_t atom_b = shell_j.atom_index;
          const auto& pos_a = orbital_system.atoms[atom_a].position;
          const auto& pos_b = orbital_system.atoms[atom_b].position;
          const double rab2 = (pos_a[0] - pos_b[0]) * (pos_a[0] - pos_b[0]) +
                              (pos_a[1] - pos_b[1]) * (pos_a[1] - pos_b[1]) +
                              (pos_a[2] - pos_b[2]) * (pos_a[2] - pos_b[2]);
          const unsigned la = span_i.angular_momentum;
          const unsigned lb = span_j.angular_momentum;
          const unsigned lab = la + lb;
          const unsigned dim_ab = lab + 1;
          const std::size_t ab_cube = static_cast<std::size_t>(dim_ab) * dim_ab * dim_ab;
          if (d_val.size() < ab_cube) {
            d_val.resize(ab_cube);
            d_deriv.resize(ab_cube * 6U);
            v_val.resize(ab_cube);
          }

          const Vec3 center_a = make_local_center6(atom_a, 0);
          const Vec3 center_b = make_local_center6(atom_b, 3);

          for (const core::Primitive& prim_i : shell_i.primitives) {
            for (const core::Primitive& prim_j : shell_j.primitives) {
              const double p_exp = prim_i.exponent + prim_j.exponent;
              const double mu = prim_i.exponent * prim_j.exponent / p_exp;
              if (mu * rab2 > kPrimitiveOverlapCutoff) continue;

              const Vec3 prod_p =
                  product_center(prim_i.exponent, center_a, prim_j.exponent, center_b);
              const std::array<HermiteCoefficients, 3> h_ab{
                  fill_hermite(la, lb, prod_p[0], center_a[0], center_b[0], prim_i.exponent,
                               prim_j.exponent),
                  fill_hermite(la, lb, prod_p[1], center_a[1], center_b[1], prim_i.exponent,
                               prim_j.exponent),
                  fill_hermite(la, lb, prod_p[2], center_a[2], center_b[2], prim_i.exponent,
                               prim_j.exponent)};
              const double px = prod_p[0].value;
              const double py = prod_p[1].value;
              const double pz = prod_p[2].value;
              const double frac_a = prim_i.exponent / p_exp;
              const double frac_b = prim_j.exponent / p_exp;
              const double cij = prim_i.coefficient * prim_j.coefficient;

              // Contract D_cart with h_ab ONCE outside the auxiliary shell loop.
              std::fill_n(d_val.data(), ab_cube, 0.0);
              std::fill_n(d_deriv.data(), ab_cube * 6U, 0.0);
              for (std::size_t li = 0; li < span_i.ao_count; ++li) {
                const std::size_t i = span_i.ao_begin + li;
                const AoView& ao_i = orbital_aos[i];
                const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
                for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                  const std::size_t j = span_j.ao_begin + lj;
                  const double orb_w = (i == j)
                                           ? cart_orb_weights[matrix_index(i, j, cartesian_nbf)]
                                           : (cart_orb_weights[matrix_index(i, j, cartesian_nbf)] +
                                              cart_orb_weights[matrix_index(j, i, cartesian_nbf)]);
                  if (orb_w == 0.0) continue;
                  const AoView& ao_j = orbital_aos[j];
                  const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                  const double w_ij =
                      orb_w * cij * ao_i.component_normalization * ao_j.component_normalization;
                  for (unsigned t = 0; t <= ax + bx; ++t) {
                    const Jet& ex = h_ab[0].at(ax, bx, t);
                    const double ex_v = ex.value;
                    const double* ex_d = ex.derivative.data();
                    for (unsigned u = 0; u <= ay + by; ++u) {
                      const Jet& ey = h_ab[1].at(ay, by, u);
                      const double ey_v = ey.value;
                      const double* ey_d = ey.derivative.data();
                      const double exy_v = ex_v * ey_v;
                      const std::size_t row_base =
                          (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                      double* dv_row = d_val.data() + row_base;
                      double* dd_row = d_deriv.data() + row_base * 6U;
                      for (unsigned v = 0; v <= az + bz; ++v) {
                        const Jet& ez = h_ab[2].at(az, bz, v);
                        const double ez_v = ez.value;
                        const double* ez_d = ez.derivative.data();
                        dv_row[v] += w_ij * (exy_v * ez_v);
                        const double eyz_v = ey_v * ez_v;
                        const double exz_v = ex_v * ez_v;
                        double* dd = dd_row + v * 6U;
                        for (std::size_t c = 0; c < 6U; ++c) {
                          dd[c] += w_ij * (ex_d[c] * eyz_v + ey_d[c] * exz_v + ez_d[c] * exy_v);
                        }
                      }
                    }
                  }
                }
              }

              std::fill_n(v_val.data(), ab_cube, 0.0);
              for (std::size_t sp = 0; sp < aux_coeffs.size(); ++sp) {
                const auto& aux_entry = aux_coeffs[sp];
                if (!aux_entry.active) continue;
                const std::size_t atom_c = aux_entry.atom_index;
                if (atom_a == atom_b && atom_b == atom_c) continue;
                const auto& pos_c = orbital_system.atoms[atom_c].position;
                const double dx = px - pos_c[0];
                const double dy = py - pos_c[1];
                const double dz = pz - pos_c[2];
                const unsigned lc = aux_entry.lc;
                const unsigned dim_c = lc + 1;
                const unsigned dim_r = lab + lc + 2;

                double gx = 0.0, gy = 0.0, gz = 0.0;
                for (const auto& pc : aux_entry.prims) {
                  const double q_exp = pc.q_exp;
                  const double rho = p_exp * q_exp / (p_exp + q_exp);
                  const double prefactor =
                      kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
                  fill_coulomb_scalar(lab + lc + 1, rho, dx, dy, dz, omega, r_cur, r_prev);

                  for (unsigned tau = 0; tau <= lc; ++tau) {
                    for (unsigned nu = 0; nu + tau <= lc; ++nu) {
                      const double* c_row =
                          pc.coeff.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
                      for (unsigned phi = 0; phi + nu + tau <= lc; ++phi) {
                        const double cw = prefactor * c_row[phi];
                        if (cw == 0.0) continue;
                        double s_gx = 0.0, s_gy = 0.0, s_gz = 0.0;
                        for (unsigned t = 0; t <= lab; ++t) {
                          const std::size_t t0_off =
                              static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                          const std::size_t t1_off =
                              static_cast<std::size_t>(t + tau + 1) * dim_r * dim_r;
                          for (unsigned u = 0; u + t <= lab; ++u) {
                            const std::size_t ab_off =
                                (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                            const double* dv_row = d_val.data() + ab_off;
                            double* vv_row = v_val.data() + ab_off;
                            const double* r0_row = r_cur.data() + t0_off +
                                                   static_cast<std::size_t>(u + nu) * dim_r + phi;
                            const double* rx_row = r_cur.data() + t1_off +
                                                   static_cast<std::size_t>(u + nu) * dim_r + phi;
                            const double* ry_row = r_cur.data() + t0_off +
                                                   static_cast<std::size_t>(u + nu + 1) * dim_r +
                                                   phi;
                            const double* rz_row = r_cur.data() + t0_off +
                                                   static_cast<std::size_t>(u + nu) * dim_r +
                                                   (phi + 1);
                            const unsigned max_v = lab - t - u;
                            for (unsigned v = 0; v <= max_v; ++v) {
                              vv_row[v] += cw * r0_row[v];
                              const double d = dv_row[v];
                              s_gx += d * rx_row[v];
                              s_gy += d * ry_row[v];
                              s_gz += d * rz_row[v];
                            }
                          }
                        }
                        gx += cw * s_gx;
                        gy += cw * s_gy;
                        gz += cw * s_gz;
                      }
                    }
                  }
                }
                local[3 * atom_a] += frac_a * gx;
                local[3 * atom_a + 1] += frac_a * gy;
                local[3 * atom_a + 2] += frac_a * gz;
                local[3 * atom_b] += frac_b * gx;
                local[3 * atom_b + 1] += frac_b * gy;
                local[3 * atom_b + 2] += frac_b * gz;
                local[3 * atom_c] -= gx;
                local[3 * atom_c + 1] -= gy;
                local[3 * atom_c + 2] -= gz;
              }

              // Contract accumulated V_H with dD_H/dA and dD_H/dB ONCE per (prim_i, prim_j).
              std::array<double, 6> ab_grad{};
              for (unsigned t = 0; t <= lab; ++t) {
                for (unsigned u = 0; u + t <= lab; ++u) {
                  const std::size_t ab_off = (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                  const double* vv_row = v_val.data() + ab_off;
                  const double* dd_row = d_deriv.data() + ab_off * 6U;
                  const unsigned max_v = lab - t - u;
                  for (unsigned v = 0; v <= max_v; ++v) {
                    const double vv = vv_row[v];
                    if (vv == 0.0) continue;
                    const double* dd = dd_row + v * 6U;
                    for (std::size_t c = 0; c < 6U; ++c) ab_grad[c] += vv * dd[c];
                  }
                }
              }
              for (std::size_t axis = 0; axis < 3; ++axis) {
                local[3 * atom_a + axis] += ab_grad[axis];
                local[3 * atom_b + axis] += ab_grad[3 + axis];
              }
            }
          }
        }
      });
      for (const auto& local : partials) {
        for (std::size_t c = 0; c < ncoord; ++c) result[c] += local[c];
      }
    }

    return result;
  }

  if (!generated_supported) {
    // Streamed local-Jet Coulomb and long-range derivative contraction for arbitrary
    // angular momentum (e.g. g shells in def2-universal-jfit / def2-universal-jkfit /
    // def2-tzvp-rifit). Pulls back weights per shell triple (~27 KiB/thread) so neither
    // the O(ncoord * nbf^2 * naux) derivative tensor nor O(cart_nbf^2 * cart_naux)
    // Cartesian weight tensor is ever materialized.
    const molecule::CartesianComponent zero_angular{0, 0, 0};

    auto make_local_center = [&](std::size_t atom, std::size_t local_ncoord,
                                 std::size_t slot_offset) {
      Vec3 position;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        position[axis] = Jet::variable(orbital_system.atoms[atom].position[axis], local_ncoord,
                                       slot_offset + axis);
      }
      return position;
    };

    std::vector<double> result(ncoord, 0.0);

    {
      const std::vector<double> cartesian_metric_weights =
          pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);
      std::vector<std::pair<std::size_t, std::size_t>> metric_pairs;
      metric_pairs.reserve(cartesian_naux * (cartesian_naux + 1) / 2);
      for (std::size_t p = 0; p < cartesian_naux; ++p) {
        const std::size_t atom_a = auxiliary_aos[p].shell->atom_index;
        for (std::size_t q = p; q < cartesian_naux; ++q) {
          // Translation invariance: two-center integral on one atom has zero nuclear gradient.
          if (atom_a == auxiliary_aos[q].shell->atom_index) continue;
          const double external =
              (p == q) ? cartesian_metric_weights[matrix_index(p, q, cartesian_naux)]
                       : (cartesian_metric_weights[matrix_index(p, q, cartesian_naux)] +
                          cartesian_metric_weights[matrix_index(q, p, cartesian_naux)]);
          if (external != 0.0) metric_pairs.emplace_back(p, q);
        }
      }
      const unsigned nthreads = bounded_workers(metric_pairs.size(), 0);
      std::vector<std::vector<double>> partials;
      if (nthreads > 1U) partials.assign(nthreads, std::vector<double>(ncoord, 0.0));
      run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
        auto& local = nthreads > 1U ? partials[tid] : result;
        for (std::size_t idx = tid; idx < metric_pairs.size(); idx += active) {
          const auto [p, q] = metric_pairs[idx];
          const AoView& first_aux = auxiliary_aos[p];
          const AoView& second_aux = auxiliary_aos[q];
          const std::size_t atom_a = first_aux.shell->atom_index;
          const std::size_t atom_b = second_aux.shell->atom_index;
          const double external =
              (p == q) ? cartesian_metric_weights[matrix_index(p, q, cartesian_naux)]
                       : (cartesian_metric_weights[matrix_index(p, q, cartesian_naux)] +
                          cartesian_metric_weights[matrix_index(q, p, cartesian_naux)]);
          const Vec3 first_center = make_local_center(atom_a, 6, 0);
          const Vec3 second_center = make_local_center(atom_b, 6, 3);
          Jet value(0.0, 6);
          const double component_factor =
              first_aux.component_normalization * second_aux.component_normalization;
          for (const core::Primitive& first_primitive : first_aux.shell->primitives) {
            for (const core::Primitive& second_primitive : second_aux.shell->primitives) {
              const double weight =
                  component_factor * first_primitive.coefficient * second_primitive.coefficient;
              value =
                  value + weight * primitive_eri_cartesian(first_primitive.exponent, first_center,
                                                           first_aux.angular, 0.0, first_center,
                                                           zero_angular, second_primitive.exponent,
                                                           second_center, second_aux.angular, 0.0,
                                                           second_center, zero_angular, omega);
            }
          }
          for (std::size_t axis = 0; axis < 3; ++axis) {
            local[3 * atom_a + axis] += external * value.derivative[axis];
            local[3 * atom_b + axis] += external * value.derivative[3 + axis];
          }
        }
      });
      for (const auto& local : partials) {
        for (std::size_t c = 0; c < ncoord; ++c) result[c] += local[c];
      }
    }

    {
      const unsigned nthreads = bounded_workers(shell_pairs.size(), per_worker_staging);
      std::vector<std::vector<double>> partials;
      if (nthreads > 1U) partials.assign(nthreads, std::vector<double>(ncoord, 0.0));
      run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
        auto& local = nthreads > 1U ? partials[tid] : result;
        std::vector<double> g_val;
        std::vector<double> g_deriv;
        std::vector<double> t1, t2, w_blk;
        for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
          const auto [si, sj] = shell_pairs[idx];
          const auto& span_i = orb_spans[si];
          const auto& span_j = orb_spans[sj];
          const core::Shell& shell_i = orbital_system.shells[si];
          const core::Shell& shell_j = orbital_system.shells[sj];
          const std::size_t atom_a = shell_i.atom_index;
          const std::size_t atom_b = shell_j.atom_index;
          const unsigned la = span_i.angular_momentum;
          const unsigned lb = span_j.angular_momentum;
          const unsigned lab = la + lb;
          const unsigned dim_ab = lab + 1;
          const bool same_shell = (si == sj);
          const std::size_t g_stride =
              static_cast<std::size_t>(dim_ab) * static_cast<std::size_t>(dim_ab) * dim_ab;
          if (g_val.size() < g_stride) {
            g_val.resize(g_stride);
            g_deriv.resize(g_stride * 9U);
          }

          const Vec3 first_center = make_local_center(atom_a, 9, 0);
          const Vec3 second_center = make_local_center(atom_b, 9, 3);
          for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
            const auto& span_p = aux_spans[sp];
            const core::Shell& shell_p = auxiliary_system.shells[sp];
            const std::size_t atom_c = shell_p.atom_index;
            if (atom_a == atom_b && atom_b == atom_c) continue;
            const bool any_nonzero =
                three_center_source.factored()
                    ? pullback_shell_triple_factored(cart_orb_weights, cart_aux_weights,
                                                     cartesian_nbf, span_i, span_j, span_p,
                                                     same_shell, w_blk)
                    : pullback_shell_triple_dense(three_center_source.dense, public_nbf,
                                                  public_naux, orb_pullbacks[si], orb_pullbacks[sj],
                                                  aux_pullbacks[sp], same_shell, t1, t2, w_blk);
            if (!any_nonzero) continue;

            const unsigned lc = span_p.angular_momentum;
            const std::size_t cj = span_j.ao_count;
            const std::size_t cp = span_p.ao_count;
            const Vec3 auxiliary_center = make_local_center(atom_c, 9, 6);
            std::array<double, 9> triple_deriv{};
            for (const core::Primitive& prim_i : shell_i.primitives) {
              for (const core::Primitive& prim_j : shell_j.primitives) {
                const double p_exp = prim_i.exponent + prim_j.exponent;
                const Vec3 prod_p =
                    product_center(prim_i.exponent, first_center, prim_j.exponent, second_center);
                const std::array<HermiteCoefficients, 3> h_ab{
                    fill_hermite(la, lb, prod_p[0], first_center[0], second_center[0],
                                 prim_i.exponent, prim_j.exponent),
                    fill_hermite(la, lb, prod_p[1], first_center[1], second_center[1],
                                 prim_i.exponent, prim_j.exponent),
                    fill_hermite(la, lb, prod_p[2], first_center[2], second_center[2],
                                 prim_i.exponent, prim_j.exponent)};
                const double cij = prim_i.coefficient * prim_j.coefficient;
                for (const core::Primitive& prim_p : shell_p.primitives) {
                  const double q_exp = prim_p.exponent;
                  const double rho = p_exp * q_exp / (p_exp + q_exp);
                  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) /
                                           (p_exp * q_exp * std::sqrt(p_exp + q_exp));
                  const double prim_weight = prefactor * cij * prim_p.coefficient;
                  const std::array<HermiteCoefficients, 3> h_c{
                      fill_hermite(lc, 0, auxiliary_center[0], auxiliary_center[0],
                                   auxiliary_center[0], q_exp, 0.0),
                      fill_hermite(lc, 0, auxiliary_center[1], auxiliary_center[1],
                                   auxiliary_center[1], q_exp, 0.0),
                      fill_hermite(lc, 0, auxiliary_center[2], auxiliary_center[2],
                                   auxiliary_center[2], q_exp, 0.0)};
                  const CoulombAuxiliary aux =
                      fill_coulomb(lab + lc, rho, prod_p, auxiliary_center, omega);

                  for (std::size_t lp = 0; lp < cp; ++lp) {
                    const std::size_t p = span_p.ao_begin + lp;
                    const AoView& aux_ao = auxiliary_aos[p];
                    const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1],
                                   cz = aux_ao.angular[2];
                    const double w_p = prim_weight * aux_ao.component_normalization;
                    // h_c is centered on (auxiliary_center, auxiliary_center) with beta=0,
                    // so its Hermite coefficients have strictly zero nuclear derivatives.
                    for (unsigned t = 0; t <= lab; ++t) {
                      for (unsigned u = 0; u + t <= lab; ++u) {
                        for (unsigned v = 0; v + u + t <= lab; ++v) {
                          const std::size_t g_idx =
                              (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v;
                          double acc_v = 0.0;
                          double* acc_d = g_deriv.data() + g_idx * 9U;
                          std::fill_n(acc_d, 9U, 0.0);
                          for (unsigned tau = 0; tau <= cx; ++tau) {
                            const double ex = h_c[0].at(cx, 0, tau).value;
                            if (ex == 0.0) continue;
                            for (unsigned nu = 0; nu <= cy; ++nu) {
                              const double ey = ex * h_c[1].at(cy, 0, nu).value;
                              if (ey == 0.0) continue;
                              for (unsigned phi = 0; phi <= cz; ++phi) {
                                const double ez = h_c[2].at(cz, 0, phi).value;
                                if (ez == 0.0) continue;
                                const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                                const double w_c = sign * ey * ez;
                                const Jet& aux_jet = aux.at(0, t + tau, u + nu, v + phi);
                                acc_v += w_c * aux_jet.value;
                                for (std::size_t c = 0; c < 9U; ++c) {
                                  acc_d[c] += w_c * aux_jet.derivative[c];
                                }
                              }
                            }
                          }
                          g_val[g_idx] = acc_v;
                        }
                      }
                    }
                    for (std::size_t li = 0; li < span_i.ao_count; ++li) {
                      const std::size_t i = span_i.ao_begin + li;
                      const AoView& ao_i = orbital_aos[i];
                      const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1],
                                     az = ao_i.angular[2];
                      const double w_ip = w_p * ao_i.component_normalization;
                      for (std::size_t lj = same_shell ? li : 0; lj < cj; ++lj) {
                        const double ext = w_blk[(li * cj + lj) * cp + lp];
                        if (ext == 0.0) continue;
                        const std::size_t j = span_j.ao_begin + lj;
                        const AoView& ao_j = orbital_aos[j];
                        const unsigned bx = ao_j.angular[0], by = ao_j.angular[1],
                                       bz = ao_j.angular[2];
                        std::array<double, 9> sum_d{};
                        for (unsigned t = 0; t <= ax + bx; ++t) {
                          const Jet& ex = h_ab[0].at(ax, bx, t);
                          const double ex_v = ex.value;
                          const double* ex_d = ex.derivative.data();
                          for (unsigned u = 0; u <= ay + by; ++u) {
                            const Jet& ey = h_ab[1].at(ay, by, u);
                            const double ey_v = ey.value;
                            const double* ey_d = ey.derivative.data();
                            const double exy_v = ex_v * ey_v;
                            const std::size_t row_base =
                                (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                            const double* gv_row = g_val.data() + row_base;
                            const double* gd_row = g_deriv.data() + row_base * 9U;
                            for (unsigned v = 0; v <= az + bz; ++v) {
                              const Jet& ez = h_ab[2].at(az, bz, v);
                              const double ez_v = ez.value;
                              const double* ez_d = ez.derivative.data();
                              const double exyz_v = exy_v * ez_v;
                              const double gv = gv_row[v];
                              const double* gd = gd_row + v * 9U;
                              const double eyz_v = ey_v * ez_v;
                              const double exz_v = ex_v * ez_v;
                              for (std::size_t c = 0; c < 9U; ++c) {
                                const double d_exyz =
                                    ex_d[c] * eyz_v + ey_d[c] * exz_v + ez_d[c] * exy_v;
                                sum_d[c] += d_exyz * gv + exyz_v * gd[c];
                              }
                            }
                          }
                        }
                        const double w_all = ext * w_ip * ao_j.component_normalization;
                        for (std::size_t c = 0; c < 9U; ++c) triple_deriv[c] += w_all * sum_d[c];
                      }
                    }
                  }
                }
              }
            }
            for (std::size_t axis = 0; axis < 3; ++axis) {
              local[3 * atom_a + axis] += triple_deriv[axis];
              local[3 * atom_b + axis] += triple_deriv[3 + axis];
              local[3 * atom_c + axis] += triple_deriv[6 + axis];
            }
          }
        }
      });
      for (const auto& local : partials) {
        for (std::size_t c = 0; c < ncoord; ++c) result[c] += local[c];
      }
    }

    return result;
  }

  const std::vector<double> cartesian_metric_weights =
      pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);

  using GeneratedAngular = generated_df_cpu::Angular;
  using GeneratedVec3 = generated_df_cpu::Vec3;
  const auto center = [&](std::size_t atom) {
    const auto& r = orbital_system.atoms[atom].position;
    return GeneratedVec3{r[0], r[1], r[2]};
  };
  const auto angular = [](const molecule::CartesianComponent& a) {
    return GeneratedAngular{a[0], a[1], a[2]};
  };
  std::vector<double> result(ncoord, 0.0);
  const auto scatter_into = [](std::vector<double>& target, std::size_t atom, double weight,
                               GeneratedVec3 value) {
    target[3 * atom] += weight * value.x;
    target[3 * atom + 1] += weight * value.y;
    target[3 * atom + 2] += weight * value.z;
  };

  const unsigned nthreads =
      bounded_workers(std::max(cartesian_naux, shell_pairs.size()), per_worker_staging);
  std::vector<std::vector<double>> partials;
  if (nthreads > 1U) partials.assign(nthreads, std::vector<double>(ncoord, 0.0));
  run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
    auto& local = nthreads > 1U ? partials[tid] : result;
    for (std::size_t p = tid; p < cartesian_naux; p += active) {
      const AoView& first = auxiliary_aos[p];
      const std::size_t atom_a = first.shell->atom_index;
      const auto first_center = center(atom_a);
      for (std::size_t q = p; q < cartesian_naux; ++q) {
        const AoView& second = auxiliary_aos[q];
        const std::size_t atom_b = second.shell->atom_index;
        if (atom_a == atom_b) continue;
        const double external =
            (p == q) ? cartesian_metric_weights[matrix_index(p, q, cartesian_naux)]
                     : (cartesian_metric_weights[matrix_index(p, q, cartesian_naux)] +
                        cartesian_metric_weights[matrix_index(q, p, cartesian_naux)]);
        if (external == 0.0) continue;
        const auto second_center = center(atom_b);
        const double component_factor =
            first.component_normalization * second.component_normalization;
        for (const auto& first_primitive : first.shell->primitives) {
          for (const auto& second_primitive : second.shell->primitives) {
            const double weight = external * component_factor * first_primitive.coefficient *
                                  second_primitive.coefficient;
            const auto response = generated_df_cpu::metric_derivative(
                first_primitive.exponent, first_center, angular(first.angular),
                second_primitive.exponent, second_center, angular(second.angular), omega);
            scatter_into(local, atom_a, weight, response.first);
            scatter_into(local, atom_b, weight, response.third);
          }
        }
      }
    }
    std::vector<double> t1, t2, w_blk;
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const auto [si, sj] = shell_pairs[idx];
      const auto& span_i = orb_spans[si];
      const auto& span_j = orb_spans[sj];
      const core::Shell& shell_i = orbital_system.shells[si];
      const core::Shell& shell_j = orbital_system.shells[sj];
      const std::size_t atom_a = shell_i.atom_index;
      const std::size_t atom_b = shell_j.atom_index;
      const auto first_center = center(atom_a);
      const auto second_center = center(atom_b);
      const bool same_shell = (si == sj);
      const std::size_t cj = span_j.ao_count;
      for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
        const auto& span_p = aux_spans[sp];
        const core::Shell& shell_p = auxiliary_system.shells[sp];
        const std::size_t atom_c = shell_p.atom_index;
        if (atom_a == atom_b && atom_b == atom_c) continue;
        const bool any_nonzero =
            three_center_source.factored()
                ? pullback_shell_triple_factored(cart_orb_weights, cart_aux_weights, cartesian_nbf,
                                                 span_i, span_j, span_p, same_shell, w_blk)
                : pullback_shell_triple_dense(three_center_source.dense, public_nbf, public_naux,
                                              orb_pullbacks[si], orb_pullbacks[sj],
                                              aux_pullbacks[sp], same_shell, t1, t2, w_blk);
        if (!any_nonzero) continue;
        const std::size_t cp = span_p.ao_count;
        const auto auxiliary_center = center(atom_c);
        for (std::size_t li = 0; li < span_i.ao_count; ++li) {
          const AoView& first = orbital_aos[span_i.ao_begin + li];
          for (std::size_t lj = same_shell ? li : 0; lj < cj; ++lj) {
            const AoView& second = orbital_aos[span_j.ao_begin + lj];
            const double ij_norm = first.component_normalization * second.component_normalization;
            const double* w_row = w_blk.data() + (li * cj + lj) * cp;
            for (std::size_t lp = 0; lp < cp; ++lp) {
              const double external = w_row[lp];
              if (external == 0.0) continue;
              const AoView& auxiliary = auxiliary_aos[span_p.ao_begin + lp];
              const double component_factor = ij_norm * auxiliary.component_normalization;
              for (const auto& first_primitive : shell_i.primitives) {
                for (const auto& second_primitive : shell_j.primitives) {
                  const double ij_coeff = external * component_factor *
                                          first_primitive.coefficient *
                                          second_primitive.coefficient;
                  for (const auto& auxiliary_primitive : shell_p.primitives) {
                    const double weight = ij_coeff * auxiliary_primitive.coefficient;
                    const auto response = generated_df_cpu::three_center_derivative(
                        first_primitive.exponent, first_center, angular(first.angular),
                        second_primitive.exponent, second_center, angular(second.angular),
                        auxiliary_primitive.exponent, auxiliary_center, angular(auxiliary.angular),
                        omega);
                    scatter_into(local, atom_a, weight, response.first);
                    scatter_into(local, atom_b, weight, response.second);
                    scatter_into(local, atom_c, weight, response.third);
                  }
                }
              }
            }
          }
        }
      }
    }
  });
  for (const auto& local : partials)
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
      result[coordinate] += local[coordinate];
  return result;
}

}  // namespace

std::vector<double> contract_weighted_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights) {
  return contract_weighted_range_density_fitting_derivative(
      orbital_system, auxiliary_system, metric_weights, three_center_weights, 0.0);
}

std::vector<double> contract_weighted_range_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights,
    double omega) {
  return contract_weighted_range_density_fitting_derivative_impl(
      orbital_system, auxiliary_system, metric_weights,
      ThreeCenterWeightSource{three_center_weights, {}, {}}, omega,
      std::numeric_limits<std::size_t>::max());
}

std::vector<double> contract_weighted_range_density_fitting_derivative_factored(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> orbital_weights,
    std::span<const double> auxiliary_weights, double omega) {
  return contract_weighted_range_density_fitting_derivative_impl(
      orbital_system, auxiliary_system, metric_weights,
      ThreeCenterWeightSource{{}, orbital_weights, auxiliary_weights, true}, omega,
      std::numeric_limits<std::size_t>::max());
}

DensityFittingIntegralData build_density_fitting_integrals(const core::System& orbital_system,
                                                           const core::System& auxiliary_system,
                                                           bool include_derivatives, double omega) {
  if (!std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("DF range omega must be finite and nonnegative");
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);

  if (!include_derivatives) {
    // Direct-to-public value build: transforms each tiny Cartesian shell-triple
    // block (<= 12 KiB/thread) into the public (spherical or Cartesian) output
    // tensor without ever allocating the 1.6x larger Cartesian three-center copy,
    // using pure-FP64 scalar McMurchie-Davidson recurrences for all l (s..g+).
    const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
    const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
    const auto orb_spans = group_cartesian_shells(orbital_system);
    const auto aux_spans = group_cartesian_shells(auxiliary_system);
    const auto orb_pb = build_shell_pullbacks(orbital_system);
    const auto aux_pb = build_shell_pullbacks(auxiliary_system);
    const auto aux_hermite = precompute_aux_shell_hermite(auxiliary_system);
    const std::vector<GlobalAoExpansion> target_auxiliary_aos =
        public_ao_expansions(auxiliary_system);

    DensityFittingIntegralData result;
    result.nbf = molecule::ao_count(orbital_system);
    result.naux = molecule::ao_count(auxiliary_system);
    result.ncoord = 0;

    std::vector<double> cart_metric = build_cartesian_metric_scalar(auxiliary_system, auxiliary_aos,
                                                                    aux_spans, aux_hermite, omega);
    if (target_auxiliary_aos.size() == auxiliary_aos.size()) {
      result.metric = std::move(cart_metric);
    } else {
      result.metric =
          transform_matrix(cart_metric.data(), auxiliary_aos.size(), target_auxiliary_aos);
    }

    const std::size_t tensor_size =
        checked_product(checked_product(result.nbf, result.nbf), result.naux);
    result.three_center.assign(tensor_size, 0.0);

    std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
    shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
    }

    struct PrimPairVal {
      double p_exp{};
      double cij{};
      std::array<double, 3> center{};
      std::array<ScalarHermite, 3> h;
    };

    run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
      std::vector<PrimPairVal> pp_list;
      std::vector<double> r_cur, r_prev, g_val, blk_cart, t1, t2, blk_pub;
      for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
        const auto [si, sj] = shell_pairs[idx];
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const auto& pb_i = orb_pb[si];
        const auto& pb_j = orb_pb[sj];
        const core::Shell& shell_i = orbital_system.shells[si];
        const core::Shell& shell_j = orbital_system.shells[sj];
        const auto& pos_a = orbital_system.atoms[shell_i.atom_index].position;
        const auto& pos_b = orbital_system.atoms[shell_j.atom_index].position;
        const double rab2 = (pos_a[0] - pos_b[0]) * (pos_a[0] - pos_b[0]) +
                            (pos_a[1] - pos_b[1]) * (pos_a[1] - pos_b[1]) +
                            (pos_a[2] - pos_b[2]) * (pos_a[2] - pos_b[2]);
        const unsigned la = span_i.angular_momentum;
        const unsigned lb = span_j.angular_momentum;
        const unsigned lab = la + lb;
        const unsigned dim_ab = lab + 1;
        const std::size_t g_stride = static_cast<std::size_t>(dim_ab) * dim_ab * dim_ab;
        if (g_val.size() < g_stride) g_val.resize(g_stride);

        pp_list.clear();
        for (const auto& pi : shell_i.primitives) {
          for (const auto& pj : shell_j.primitives) {
            const double p_exp = pi.exponent + pj.exponent;
            const double mu = pi.exponent * pj.exponent / p_exp;
            if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
            PrimPairVal entry;
            entry.p_exp = p_exp;
            entry.cij = pi.coefficient * pj.coefficient;
            for (std::size_t axis = 0; axis < 3; ++axis) {
              entry.center[axis] = (pi.exponent * pos_a[axis] + pj.exponent * pos_b[axis]) / p_exp;
              fill_hermite_scalar(la, lb, entry.center[axis], pos_a[axis], pos_b[axis], pi.exponent,
                                  pj.exponent, entry.h[axis]);
            }
            pp_list.push_back(std::move(entry));
          }
        }
        if (pp_list.empty()) continue;

        const bool same_shell = (si == sj);
        const std::size_t ci = span_i.ao_count;
        const std::size_t cj = span_j.ao_count;
        const std::size_t pi_n = pb_i.pub_count;
        const std::size_t pj_n = pb_j.pub_count;

        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const auto& span_p = aux_spans[sp];
          const auto& pb_p = aux_pb[sp];
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const auto& pos_c = orbital_system.atoms[shell_p.atom_index].position;
          const unsigned lc = span_p.angular_momentum;
          const unsigned dim_r = lab + lc + 1;
          const std::size_t cp = span_p.ao_count;
          const std::size_t pp_n = pb_p.pub_count;
          const std::size_t blk_size = ci * cj * cp;
          if (blk_cart.size() < blk_size) blk_cart.resize(blk_size);
          std::fill_n(blk_cart.data(), blk_size, 0.0);

          for (const auto& pp : pp_list) {
            const double dx = pp.center[0] - pos_c[0];
            const double dy = pp.center[1] - pos_c[1];
            const double dz = pp.center[2] - pos_c[2];
            for (std::size_t ip = 0; ip < shell_p.primitives.size(); ++ip) {
              const auto& prim_p = shell_p.primitives[ip];
              const auto& hp = aux_hermite[sp].prim_hermite[ip];
              const double q_exp = prim_p.exponent;
              const double rho = pp.p_exp * q_exp / (pp.p_exp + q_exp);
              const double prefactor =
                  kTwoPiFiveHalves / (pp.p_exp * q_exp * std::sqrt(pp.p_exp + q_exp));
              const double prim_w = prefactor * pp.cij * prim_p.coefficient;
              fill_coulomb_scalar(lab + lc, rho, dx, dy, dz, omega, r_cur, r_prev);

              for (std::size_t lp = 0; lp < cp; ++lp) {
                const AoView& aux_ao = auxiliary_aos[span_p.ao_begin + lp];
                const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1],
                               cz = aux_ao.angular[2];
                const double w_p = prim_w * aux_ao.component_normalization;
                for (unsigned t = 0; t <= lab; ++t) {
                  for (unsigned u = 0; u + t <= lab; ++u) {
                    for (unsigned v = 0; v + u + t <= lab; ++v) {
                      double acc = 0.0;
                      for (unsigned tau = 0; tau <= cx; ++tau) {
                        const double ex = hp.at(cx, 0, tau);
                        if (ex == 0.0) continue;
                        const std::size_t t_off = static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                        for (unsigned nu = 0; nu <= cy; ++nu) {
                          const double ey = ex * hp.at(cy, 0, nu);
                          if (ey == 0.0) continue;
                          const double* r_row =
                              r_cur.data() + t_off + static_cast<std::size_t>(u + nu) * dim_r + v;
                          for (unsigned phi = 0; phi <= cz; ++phi) {
                            const double ez = hp.at(cz, 0, phi);
                            if (ez == 0.0) continue;
                            const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                            acc += sign * ey * ez * r_row[phi];
                          }
                        }
                      }
                      g_val[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] = acc;
                    }
                  }
                }
                for (std::size_t li = 0; li < ci; ++li) {
                  const AoView& ao_i = orbital_aos[span_i.ao_begin + li];
                  const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
                  const double w_ip = w_p * ao_i.component_normalization;
                  for (std::size_t lj = same_shell ? li : 0; lj < cj; ++lj) {
                    const AoView& ao_j = orbital_aos[span_j.ao_begin + lj];
                    const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                    double sum = 0.0;
                    for (unsigned t = 0; t <= ax + bx; ++t) {
                      const double ex = pp.h[0].at(ax, bx, t);
                      if (ex == 0.0) continue;
                      for (unsigned u = 0; u <= ay + by; ++u) {
                        const double ey = ex * pp.h[1].at(ay, by, u);
                        if (ey == 0.0) continue;
                        const double* g_row =
                            g_val.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                        for (unsigned v = 0; v <= az + bz; ++v) {
                          const double ez = pp.h[2].at(az, bz, v);
                          if (ez != 0.0) sum += ey * ez * g_row[v];
                        }
                      }
                    }
                    blk_cart[(li * cj + lj) * cp + lp] += w_ip * ao_j.component_normalization * sum;
                  }
                }
              }
            }
          }

          if (same_shell) {
            for (std::size_t li = 0; li < ci; ++li) {
              for (std::size_t lj = li + 1; lj < ci; ++lj) {
                std::copy_n(blk_cart.data() + (li * ci + lj) * cp, cp,
                            blk_cart.data() + (lj * ci + li) * cp);
              }
            }
          }

          // Transform blk_cart[ci, cj, cp] -> public[pi_n, pj_n, pp_n] in-block.
          const double* s1 = blk_cart.data();
          if (!pb_p.is_identity) {
            const std::size_t t1_size = ci * cj * pp_n;
            if (t1.size() < t1_size) t1.resize(t1_size);
            for (std::size_t pair = 0; pair < ci * cj; ++pair) {
              const double* src = blk_cart.data() + pair * cp;
              double* dst = t1.data() + pair * pp_n;
              for (std::size_t p_out = 0; p_out < pp_n; ++p_out) {
                const double* c_row = pb_p.coeff.data() + p_out * cp;
                double acc = 0.0;
                for (std::size_t lp = 0; lp < cp; ++lp) acc += c_row[lp] * src[lp];
                dst[p_out] = acc;
              }
            }
            s1 = t1.data();
          }
          const double* s2 = s1;
          if (!pb_j.is_identity) {
            const std::size_t t2_size = ci * pj_n * pp_n;
            if (t2.size() < t2_size) t2.resize(t2_size);
            for (std::size_t li = 0; li < ci; ++li) {
              for (std::size_t pj = 0; pj < pj_n; ++pj) {
                const double* c_row = pb_j.coeff.data() + pj * cj;
                double* dst = t2.data() + (li * pj_n + pj) * pp_n;
                std::fill_n(dst, pp_n, 0.0);
                for (std::size_t lj = 0; lj < cj; ++lj) {
                  const double c = c_row[lj];
                  if (c == 0.0) continue;
                  const double* src = s1 + (li * cj + lj) * pp_n;
                  for (std::size_t p_out = 0; p_out < pp_n; ++p_out) dst[p_out] += c * src[p_out];
                }
              }
            }
            s2 = t2.data();
          }
          const double* s3 = s2;
          if (!pb_i.is_identity) {
            const std::size_t pub_size = pi_n * pj_n * pp_n;
            if (blk_pub.size() < pub_size) blk_pub.resize(pub_size);
            const std::size_t slice = pj_n * pp_n;
            for (std::size_t pi = 0; pi < pi_n; ++pi) {
              const double* c_row = pb_i.coeff.data() + pi * ci;
              double* dst = blk_pub.data() + pi * slice;
              std::fill_n(dst, slice, 0.0);
              for (std::size_t li = 0; li < ci; ++li) {
                const double c = c_row[li];
                if (c == 0.0) continue;
                const double* src = s2 + li * slice;
                for (std::size_t k = 0; k < slice; ++k) dst[k] += c * src[k];
              }
            }
            s3 = blk_pub.data();
          }

          for (std::size_t pi = 0; pi < pi_n; ++pi) {
            const std::size_t gpi = pb_i.pub_begin + pi;
            for (std::size_t pj = same_shell ? pi : 0; pj < pj_n; ++pj) {
              const std::size_t gpj = pb_j.pub_begin + pj;
              const double* src = s3 + (pi * pj_n + pj) * pp_n;
              double* dst_ij = result.three_center.data() + (gpi * result.nbf + gpj) * result.naux +
                               pb_p.pub_begin;
              std::copy_n(src, pp_n, dst_ij);
              if (gpi != gpj) {
                double* dst_ji = result.three_center.data() +
                                 (gpj * result.nbf + gpi) * result.naux + pb_p.pub_begin;
                std::copy_n(src, pp_n, dst_ji);
              }
            }
          }
        }
      }
    });
    return result;
  }

  DensityFittingIntegralData cartesian;
  cartesian.nbf = molecule::cartesian_ao_count(orbital_system);
  cartesian.naux = molecule::cartesian_ao_count(auxiliary_system);
  cartesian.ncoord = include_derivatives ? orbital_system.atoms.size() * 3 : 0;
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);

  const bool generated_supported =
      std::all_of(orbital_aos.begin(), orbital_aos.end(),
                  [](const AoView& ao) { return ao.shell->angular_momentum <= 3; }) &&
      std::all_of(auxiliary_aos.begin(), auxiliary_aos.end(),
                  [](const AoView& ao) { return ao.shell->angular_momentum <= 3; });
  const bool generated_derivatives = include_derivatives && generated_supported;
  const bool generated_values = !include_derivatives && generated_supported;
  if (generated_derivatives) {
    using GeneratedAngular = generated_df_cpu::Angular;
    using GeneratedVec3 = generated_df_cpu::Vec3;
    auto center = [&](std::size_t atom) {
      const auto& r = orbital_system.atoms[atom].position;
      return GeneratedVec3{r[0], r[1], r[2]};
    };
    auto angular = [](const molecule::CartesianComponent& a) {
      return GeneratedAngular{a[0], a[1], a[2]};
    };
    auto scatter = [](std::vector<double>& derivative, std::size_t stride, std::size_t item,
                      std::size_t atom, double weight, GeneratedVec3 value) {
      derivative[(3 * atom) * stride + item] += weight * value.x;
      derivative[(3 * atom + 1) * stride + item] += weight * value.y;
      derivative[(3 * atom + 2) * stride + item] += weight * value.z;
    };

    const std::size_t metric_size = cartesian.naux * cartesian.naux;
    cartesian.metric.assign(metric_size, 0.0);
    cartesian.metric_derivative.assign(cartesian.ncoord * metric_size, 0.0);
    for (std::size_t p = 0; p < cartesian.naux; ++p) {
      const AoView& first = auxiliary_aos[p];
      const auto first_center = center(first.shell->atom_index);
      for (std::size_t q = 0; q < cartesian.naux; ++q) {
        const AoView& second = auxiliary_aos[q];
        const auto second_center = center(second.shell->atom_index);
        const std::size_t item = matrix_index(p, q, cartesian.naux);
        const double component_factor =
            first.component_normalization * second.component_normalization;
        for (const auto& first_primitive : first.shell->primitives) {
          for (const auto& second_primitive : second.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            const auto response = generated_df_cpu::metric_derivative(
                first_primitive.exponent, first_center, angular(first.angular),
                second_primitive.exponent, second_center, angular(second.angular), omega);
            cartesian.metric[item] += weight * response.value;
            scatter(cartesian.metric_derivative, metric_size, item, first.shell->atom_index, weight,
                    response.first);
            scatter(cartesian.metric_derivative, metric_size, item, second.shell->atom_index,
                    weight, response.third);
          }
        }
      }
    }

    const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
    cartesian.three_center.assign(tensor_size, 0.0);
    cartesian.three_center_derivative.assign(cartesian.ncoord * tensor_size, 0.0);
    for (std::size_t i = 0; i < cartesian.nbf; ++i) {
      const AoView& first = orbital_aos[i];
      const auto first_center = center(first.shell->atom_index);
      for (std::size_t j = 0; j < cartesian.nbf; ++j) {
        const AoView& second = orbital_aos[j];
        const auto second_center = center(second.shell->atom_index);
        for (std::size_t p = 0; p < cartesian.naux; ++p) {
          const AoView& auxiliary = auxiliary_aos[p];
          const auto auxiliary_center = center(auxiliary.shell->atom_index);
          const std::size_t item = three_center_index(i, j, p, cartesian.nbf, cartesian.naux);
          const double component_factor = first.component_normalization *
                                          second.component_normalization *
                                          auxiliary.component_normalization;
          for (const auto& first_primitive : first.shell->primitives) {
            for (const auto& second_primitive : second.shell->primitives) {
              for (const auto& auxiliary_primitive : auxiliary.shell->primitives) {
                const double weight = component_factor * first_primitive.coefficient *
                                      second_primitive.coefficient *
                                      auxiliary_primitive.coefficient;
                const auto response = generated_df_cpu::three_center_derivative(
                    first_primitive.exponent, first_center, angular(first.angular),
                    second_primitive.exponent, second_center, angular(second.angular),
                    auxiliary_primitive.exponent, auxiliary_center, angular(auxiliary.angular),
                    omega);
                cartesian.three_center[item] += weight * response.value;
                scatter(cartesian.three_center_derivative, tensor_size, item,
                        first.shell->atom_index, weight, response.first);
                scatter(cartesian.three_center_derivative, tensor_size, item,
                        second.shell->atom_index, weight, response.second);
                scatter(cartesian.three_center_derivative, tensor_size, item,
                        auxiliary.shell->atom_index, weight, response.third);
              }
            }
          }
        }
      }
    }
  } else if (generated_values) {
    using GeneratedAngular = generated_df_cpu::Angular;
    using GeneratedVec3 = generated_df_cpu::Vec3;
    auto center = [&](std::size_t atom) {
      const auto& r = orbital_system.atoms[atom].position;
      return GeneratedVec3{r[0], r[1], r[2]};
    };
    auto angular = [](const molecule::CartesianComponent& a) {
      return GeneratedAngular{a[0], a[1], a[2]};
    };

    // Mirror the symmetric lower triangle to halve CPU 2c/3c generation work
    // and guarantee bit-exact symmetry before M^(-1/2) orthonormalization.
    const std::size_t metric_size = cartesian.naux * cartesian.naux;
    cartesian.metric.assign(metric_size, 0.0);
    for (std::size_t p = 0; p < cartesian.naux; ++p) {
      const AoView& first = auxiliary_aos[p];
      const auto first_center = center(first.shell->atom_index);
      for (std::size_t q = 0; q <= p; ++q) {
        const AoView& second = auxiliary_aos[q];
        const auto second_center = center(second.shell->atom_index);
        const double component_factor =
            first.component_normalization * second.component_normalization;
        double value = 0.0;
        for (const auto& first_primitive : first.shell->primitives) {
          for (const auto& second_primitive : second.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            value += weight * generated_df_cpu::metric_value(
                                  first_primitive.exponent, first_center, angular(first.angular),
                                  second_primitive.exponent, second_center, angular(second.angular),
                                  omega);
          }
        }
        cartesian.metric[matrix_index(p, q, cartesian.naux)] = value;
        if (q != p) cartesian.metric[matrix_index(q, p, cartesian.naux)] = value;
      }
    }

    const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
    cartesian.three_center.assign(tensor_size, 0.0);
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(cartesian.nbf * (cartesian.nbf + 1) / 2);
    for (std::size_t i = 0; i < cartesian.nbf; ++i) {
      for (std::size_t j = 0; j <= i; ++j) pairs.emplace_back(i, j);
    }
    run_df_host_parallel(pairs.size(), [&](unsigned tid, unsigned active) {
      for (std::size_t idx = tid; idx < pairs.size(); idx += active) {
        const auto [i, j] = pairs[idx];
        const AoView& first = orbital_aos[i];
        const auto first_center = center(first.shell->atom_index);
        const AoView& second = orbital_aos[j];
        const auto second_center = center(second.shell->atom_index);
        for (std::size_t p = 0; p < cartesian.naux; ++p) {
          const AoView& auxiliary = auxiliary_aos[p];
          const auto auxiliary_center = center(auxiliary.shell->atom_index);
          const double component_factor = first.component_normalization *
                                          second.component_normalization *
                                          auxiliary.component_normalization;
          double value = 0.0;
          for (const auto& first_primitive : first.shell->primitives) {
            for (const auto& second_primitive : second.shell->primitives) {
              for (const auto& auxiliary_primitive : auxiliary.shell->primitives) {
                const double weight = component_factor * first_primitive.coefficient *
                                      second_primitive.coefficient *
                                      auxiliary_primitive.coefficient;
                value +=
                    weight * generated_df_cpu::three_center_value(
                                 first_primitive.exponent, first_center, angular(first.angular),
                                 second_primitive.exponent, second_center, angular(second.angular),
                                 auxiliary_primitive.exponent, auxiliary_center,
                                 angular(auxiliary.angular), omega);
              }
            }
          }
          cartesian.three_center[three_center_index(i, j, p, cartesian.nbf, cartesian.naux)] =
              value;
          if (j != i)
            cartesian.three_center[three_center_index(j, i, p, cartesian.nbf, cartesian.naux)] =
                value;
        }
      }
    });
  } else {
    std::vector<Vec3> atom_coordinates;
    atom_coordinates.reserve(orbital_system.atoms.size());
    for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
      Vec3 position;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double coordinate = orbital_system.atoms[atom].position[axis];
        position[axis] = include_derivatives
                             ? Jet::variable(coordinate, cartesian.ncoord, atom * 3 + axis)
                             : Jet(coordinate, 0);
      }
      atom_coordinates.push_back(std::move(position));
    }

    const molecule::CartesianComponent zero_angular{0, 0, 0};
    const std::size_t metric_size = cartesian.naux * cartesian.naux;
    cartesian.metric.assign(metric_size, 0.0);
    if (cartesian.ncoord > 0) {
      cartesian.metric_derivative.assign(cartesian.ncoord * metric_size, 0.0);
    }
    std::vector<std::pair<std::size_t, std::size_t>> metric_pairs;
    metric_pairs.reserve(cartesian.naux * (cartesian.naux + 1) / 2);
    for (std::size_t p = 0; p < cartesian.naux; ++p) {
      for (std::size_t q = p; q < cartesian.naux; ++q) metric_pairs.emplace_back(p, q);
    }
    run_df_host_parallel(metric_pairs.size(), [&](unsigned tid, unsigned active) {
      for (std::size_t idx = tid; idx < metric_pairs.size(); idx += active) {
        const auto [p, q] = metric_pairs[idx];
        const AoView& first_auxiliary = auxiliary_aos[p];
        const Vec3& first_center = atom_coordinates[first_auxiliary.shell->atom_index];
        const AoView& second_auxiliary = auxiliary_aos[q];
        const Vec3& second_center = atom_coordinates[second_auxiliary.shell->atom_index];
        Jet value(0.0, cartesian.ncoord);
        const double component_factor =
            first_auxiliary.component_normalization * second_auxiliary.component_normalization;
        for (const core::Primitive& first_primitive : first_auxiliary.shell->primitives) {
          for (const core::Primitive& second_primitive : second_auxiliary.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            value =
                value + weight * primitive_eri_cartesian(first_primitive.exponent, first_center,
                                                         first_auxiliary.angular, 0.0, first_center,
                                                         zero_angular, second_primitive.exponent,
                                                         second_center, second_auxiliary.angular,
                                                         0.0, second_center, zero_angular, omega);
          }
        }
        const std::size_t pq = matrix_index(p, q, cartesian.naux);
        cartesian.metric[pq] = value.value;
        for (std::size_t c = 0; c < cartesian.ncoord; ++c) {
          cartesian.metric_derivative[c * metric_size + pq] = value.derivative[c];
        }
        if (q != p) {
          const std::size_t qp = matrix_index(q, p, cartesian.naux);
          cartesian.metric[qp] = value.value;
          for (std::size_t c = 0; c < cartesian.ncoord; ++c) {
            cartesian.metric_derivative[c * metric_size + qp] = value.derivative[c];
          }
        }
      }
    });

    const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
    cartesian.three_center.assign(tensor_size, 0.0);
    if (cartesian.ncoord > 0) {
      cartesian.three_center_derivative.assign(cartesian.ncoord * tensor_size, 0.0);
    }
    const auto orb_spans = group_cartesian_shells(orbital_system);
    const auto aux_spans = group_cartesian_shells(auxiliary_system);
    std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
    shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
    }
    run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
      for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
        const auto [si, sj] = shell_pairs[idx];
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const core::Shell& shell_i = orbital_system.shells[si];
        const core::Shell& shell_j = orbital_system.shells[sj];
        const Vec3& center_i = atom_coordinates[shell_i.atom_index];
        const Vec3& center_j = atom_coordinates[shell_j.atom_index];
        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const Vec3& center_p = atom_coordinates[shell_p.atom_index];
          accumulate_shell_triple_3c(
              orbital_aos, auxiliary_aos, span_i, span_j, aux_spans[sp], center_i, center_j,
              center_p, shell_i, shell_j, shell_p, cartesian.nbf, cartesian.naux, cartesian.ncoord,
              [omega](unsigned max_ang, double rho, const Vec3& prod_p, const Vec3& cen_p) {
                return fill_coulomb(max_ang, rho, prod_p, cen_p, omega);
              },
              cartesian.three_center, cartesian.three_center_derivative);
        }
      }
    });
  }

  const std::vector<GlobalAoExpansion> target_orbital_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> target_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  if (target_orbital_aos.size() == cartesian.nbf && target_auxiliary_aos.size() == cartesian.naux) {
    return cartesian;
  }

  DensityFittingIntegralData transformed;
  transformed.nbf = target_orbital_aos.size();
  transformed.naux = target_auxiliary_aos.size();
  transformed.ncoord = cartesian.ncoord;
  transformed.metric =
      transform_matrix(cartesian.metric.data(), cartesian.naux, target_auxiliary_aos);
  transformed.three_center =
      transform_three_center(cartesian.three_center.data(), cartesian.nbf, cartesian.naux,
                             target_orbital_aos, target_auxiliary_aos);
  const std::size_t cartesian_metric_size = cartesian.naux * cartesian.naux;
  const std::size_t cartesian_three_center_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
  transformed.metric_derivative.reserve(transformed.ncoord * transformed.naux * transformed.naux);
  transformed.three_center_derivative.reserve(transformed.ncoord * transformed.nbf *
                                              transformed.nbf * transformed.naux);
  for (std::size_t coordinate = 0; coordinate < transformed.ncoord; ++coordinate) {
    std::vector<double> metric_derivative =
        transform_matrix(cartesian.metric_derivative.data() + coordinate * cartesian_metric_size,
                         cartesian.naux, target_auxiliary_aos);
    std::vector<double> three_center_derivative = transform_three_center(
        cartesian.three_center_derivative.data() + coordinate * cartesian_three_center_size,
        cartesian.nbf, cartesian.naux, target_orbital_aos, target_auxiliary_aos);
    transformed.metric_derivative.insert(transformed.metric_derivative.end(),
                                         metric_derivative.begin(), metric_derivative.end());
    transformed.three_center_derivative.insert(transformed.three_center_derivative.end(),
                                               three_center_derivative.begin(),
                                               three_center_derivative.end());
  }
  return transformed;
}

StreamedCoulombDfData prepare_streamed_coulomb_df(const core::System& orbital_system,
                                                  const core::System& auxiliary_system,
                                                  double screening_tolerance) {
  if (!std::isfinite(screening_tolerance) || screening_tolerance < 0.0)
    throw std::invalid_argument("streamed DF screening tolerance must be finite and nonnegative");
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);

  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
  const auto orb_spans = group_cartesian_shells(orbital_system);
  const auto aux_spans = group_cartesian_shells(auxiliary_system);
  const auto aux_hermite = precompute_aux_shell_hermite(auxiliary_system);
  const std::vector<GlobalAoExpansion> target_auxiliary_aos =
      public_ao_expansions(auxiliary_system);

  StreamedCoulombDfData state;
  state.orbital_system = orbital_system;
  state.auxiliary_system = auxiliary_system;
  state.nbf = molecule::ao_count(orbital_system);
  state.naux = molecule::ao_count(auxiliary_system);
  state.cartesian_nbf = orbital_aos.size();
  state.cartesian_naux = auxiliary_aos.size();
  state.screening_tolerance = screening_tolerance;

  std::vector<double> cart_metric =
      build_cartesian_metric_scalar(auxiliary_system, auxiliary_aos, aux_spans, aux_hermite, 0.0);
  state.auxiliary_shell_bounds.assign(aux_spans.size(), 0.0);
  double max_aux_bound = 0.0;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    double max_diag = 0.0;
    const auto& span_p = aux_spans[sp];
    for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
      const std::size_t p = span_p.ao_begin + lp;
      const double diag = cart_metric[matrix_index(p, p, state.cartesian_naux)];
      if (!std::isfinite(diag)) throw std::runtime_error("nonfinite DF auxiliary metric diagonal");
      max_diag = std::max(max_diag, std::max(0.0, diag));
    }
    const double bound = std::sqrt(max_diag);
    state.auxiliary_shell_bounds[sp] = bound;
    max_aux_bound = std::max(max_aux_bound, bound);
  }
  state.max_auxiliary_shell_bound = max_aux_bound;

  if (target_auxiliary_aos.size() == state.cartesian_naux) {
    state.metric = std::move(cart_metric);
  } else {
    state.metric = transform_matrix(cart_metric.data(), state.cartesian_naux, target_auxiliary_aos);
  }
  compute_auxiliary_primitive_bounds_scalar(auxiliary_system, auxiliary_aos, aux_spans, aux_hermite,
                                            state.auxiliary_primitive_bounds,
                                            state.auxiliary_shell_prim_offsets);
  state.orbital_pair_bounds = compute_orbital_schwarz_bounds_scalar(
      orbital_system, orbital_aos, orb_spans, state.orbital_primitive_pair_bounds,
      state.orbital_pair_prim_offsets);
  return state;
}

std::vector<double> streamed_df_coulomb_gamma(const StreamedCoulombDfData& state,
                                              std::span<const double> density_public,
                                              double screening_scale) {
  const std::size_t pub_matrix = checked_product(state.nbf, state.nbf);
  if (density_public.size() != pub_matrix)
    throw std::invalid_argument("streamed DF gamma density shape mismatch");
  if (!std::isfinite(screening_scale) || screening_scale < 0.0)
    throw std::invalid_argument("streamed DF screening scale must be finite and nonnegative");

  const std::vector<GlobalAoExpansion> public_orbital_aos =
      public_ao_expansions(state.orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(state.auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(state.orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(state.auxiliary_system);
  const auto orb_spans = group_cartesian_shells(state.orbital_system);
  const auto aux_spans = group_cartesian_shells(state.auxiliary_system);
  const auto aux_hermite = precompute_aux_shell_hermite(state.auxiliary_system);

  // Pull back D_pub -> D_cart once (O(N_bf^2)).
  const std::vector<double> cart_density =
      (public_orbital_aos.size() == state.cartesian_nbf)
          ? std::vector<double>(density_public.begin(), density_public.end())
          : pullback_matrix_weights(density_public, state.cartesian_nbf, public_orbital_aos);

  // Build compact per-auxiliary-primitive Hermite accumulator offsets and group
  // auxiliary primitives by atom sorted by descending exponent q_exp so every
  // well-separated prefix collapses into a single point-Coulomb interaction.
  struct AuxPrimLayout {
    std::size_t offset{};
    double q_exp{};
  };
  struct AuxShellLayout {
    std::size_t atom_index{};
    unsigned lc{};
    std::vector<AuxPrimLayout> prims;
  };
  struct AuxAtomPrim {
    double q_exp{};
    double pi_over_q_32{};
    double bound{};
    unsigned lc{};
    std::size_t aux_h_offset{};
  };
  struct AuxAtomGroup {
    std::size_t atom_index{};
    std::array<double, 3> pos{};
    unsigned max_lc{};
    std::size_t ntriples{};
    double max_bound{};
    std::size_t ff_slot_offset{};
    std::vector<AuxAtomPrim> prims;
    std::vector<unsigned> prefix_lmax;
    std::vector<double> prefix_max_bound;
    std::vector<double> suffix_max_bound;
  };

  const bool has_aux_prim_bounds =
      state.auxiliary_shell_prim_offsets.size() == aux_spans.size() + 1 &&
      state.auxiliary_primitive_bounds.size() == state.auxiliary_shell_prim_offsets.back();
  const std::size_t natoms = state.orbital_system.atoms.size();
  std::vector<AuxShellLayout> aux_layout(aux_spans.size());
  std::vector<AuxAtomGroup> aux_atoms(natoms);
  for (std::size_t a = 0; a < natoms; ++a) {
    aux_atoms[a].atom_index = a;
    aux_atoms[a].pos = state.orbital_system.atoms[a].position;
  }
  std::size_t total_aux_h = 0;
  unsigned global_max_aux_l = 0;
  double max_aux_prim_bound = 0.0;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const core::Shell& shell_p = state.auxiliary_system.shells[sp];
    auto& entry = aux_layout[sp];
    entry.atom_index = shell_p.atom_index;
    entry.lc = aux_spans[sp].angular_momentum;
    global_max_aux_l = std::max(global_max_aux_l, entry.lc);
    const unsigned dim_c = entry.lc + 1;
    const std::size_t cube = static_cast<std::size_t>(dim_c) * dim_c * dim_c;
    entry.prims.resize(shell_p.primitives.size());
    auto& atom_group = aux_atoms[entry.atom_index];
    atom_group.max_lc = std::max(atom_group.max_lc, entry.lc);
    for (std::size_t pp = 0; pp < shell_p.primitives.size(); ++pp) {
      const double q_exp = shell_p.primitives[pp].exponent;
      const double pbound =
          has_aux_prim_bounds
              ? state.auxiliary_primitive_bounds[state.auxiliary_shell_prim_offsets[sp] + pp]
              : state.auxiliary_shell_bounds[sp];
      entry.prims[pp] = {total_aux_h, q_exp};
      const double pi_over_q = std::numbers::pi / q_exp;
      atom_group.prims.push_back(
          {q_exp, pi_over_q * std::sqrt(pi_over_q), pbound, entry.lc, total_aux_h});
      atom_group.max_bound = std::max(atom_group.max_bound, pbound);
      max_aux_prim_bound = std::max(max_aux_prim_bound, pbound);
      total_aux_h += cube;
    }
  }

  const AuxHermiteTripleTable aux_table = build_aux_hermite_triple_table(global_max_aux_l);
  const bool use_marij = marij_far_field_enabled();
  std::size_t total_ff_slots = 0;
  std::vector<std::size_t> active_atoms;
  active_atoms.reserve(natoms);
  for (std::size_t a = 0; a < natoms; ++a) {
    auto& atom = aux_atoms[a];
    if (atom.prims.empty() || atom.max_bound == 0.0) continue;
    std::sort(atom.prims.begin(), atom.prims.end(),
              [](const AuxAtomPrim& lhs, const AuxAtomPrim& rhs) {
                if (lhs.q_exp != rhs.q_exp) return lhs.q_exp > rhs.q_exp;
                return lhs.aux_h_offset < rhs.aux_h_offset;
              });
    atom.ntriples = aux_table.deg_end[atom.max_lc];
    atom.ff_slot_offset = total_ff_slots;
    if (use_marij) total_ff_slots += atom.prims.size() * atom.ntriples;
    atom.prefix_lmax.resize(atom.prims.size() + 1, 0);
    atom.prefix_max_bound.resize(atom.prims.size() + 1, 0.0);
    atom.suffix_max_bound.resize(atom.prims.size() + 1, 0.0);
    for (std::size_t k = 0; k < atom.prims.size(); ++k) {
      atom.prefix_lmax[k + 1] = std::max(atom.prefix_lmax[k], atom.prims[k].lc);
      atom.prefix_max_bound[k + 1] = std::max(atom.prefix_max_bound[k], atom.prims[k].bound);
    }
    for (std::size_t k = atom.prims.size(); k > 0; --k) {
      atom.suffix_max_bound[k - 1] = std::max(atom.suffix_max_bound[k], atom.prims[k - 1].bound);
    }
    active_atoms.push_back(a);
  }

  const bool large_system = (natoms >= 16);
  const double m2l_theta_max = large_system ? 0.15 : kMarijTwoCenterThetaMax;
  const double m2l_boys_cutoff = large_system ? 34.0 : kMarijM2lBoysCutoff;
  const double level_a_t_base = large_system ? 32.0 : 42.0;
  const double level_a_t_slope = large_system ? 1.2 : 1.8;

  // Precompute Atom-Centered MARI-J (Level B) well-separatedness split table
  // m2l_splits[(B * kMarijBinCount + b) * natoms + A] for all (B, b, A).
  const AuxHermiteTripleTable orb_table = build_aux_hermite_triple_table(kMarijTwoCenterL);
  std::vector<std::size_t> m2l_splits;
  std::vector<std::uint8_t> bin_has_m2l;
  std::vector<std::size_t> bin_m_offsets;
  std::size_t total_m_doubles = 0;
  if (use_marij && natoms >= 2) {
    m2l_splits.assign(natoms * kMarijBinCount * natoms, 0);
    bin_has_m2l.assign(natoms * kMarijBinCount, 0);
    bin_m_offsets.assign(natoms * kMarijBinCount, 0);
    for (std::size_t b_atom = 0; b_atom < natoms; ++b_atom) {
      const auto& pos_b_atom = state.orbital_system.atoms[b_atom].position;
      for (std::size_t bin = 0; bin < kMarijBinCount; ++bin) {
        const auto& spec = kMarijBins[bin];
        bool any_split = false;
        std::size_t* row = m2l_splits.data() + (b_atom * kMarijBinCount + bin) * natoms;
        for (const std::size_t a_atom : active_atoms) {
          if (a_atom == b_atom) continue;
          const auto& atom = aux_atoms[a_atom];
          const double dx = pos_b_atom[0] - atom.pos[0];
          const double dy = pos_b_atom[1] - atom.pos[1];
          const double dz = pos_b_atom[2] - atom.pos[2];
          const double r_ba = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (!spec.same_atom && spec.delta_max > m2l_theta_max * r_ba) continue;
          const double r_min = r_ba - spec.delta_max;
          if (r_min <= 0.0) continue;
          const double pr2 = spec.p_min * r_min * r_min;
          if (pr2 <= m2l_boys_cutoff) continue;
          const double q_crit = (m2l_boys_cutoff * spec.p_min) / (pr2 - m2l_boys_cutoff);
          std::size_t split = 0;
          if (atom.prims.back().q_exp >= q_crit) {
            split = atom.prims.size();
          } else if (atom.prims.front().q_exp >= q_crit) {
            auto it = std::upper_bound(
                atom.prims.begin(), atom.prims.end(), q_crit,
                [](double crit, const AuxAtomPrim& ap) { return crit > ap.q_exp; });
            split = static_cast<std::size_t>(it - atom.prims.begin());
          }
          if (split > 0) {
            row[a_atom] = split;
            any_split = true;
          }
        }
        if (any_split) {
          const std::size_t slot = b_atom * kMarijBinCount + bin;
          bin_has_m2l[slot] = 1;
          bin_m_offsets[slot] = total_m_doubles;
          total_m_doubles += orb_table.deg_end[spec.l_orb];
        }
      }
    }
  }

  const double tol = state.screening_tolerance * std::min(1.0, screening_scale);
  const double max_aux_bound = state.max_auxiliary_shell_bound;
  const std::size_t total_shell_pairs = orb_spans.size() * (orb_spans.size() + 1) / 2;
  const bool has_orb_prim_bounds =
      state.orbital_pair_prim_offsets.size() == total_shell_pairs + 1 &&
      state.orbital_primitive_pair_bounds.size() == state.orbital_pair_prim_offsets.back();

  // Pre-filter active shell pairs and order by descending lab so static strided
  // dispatch balances heavy dd/df/ff pairs evenly across workers while staying
  // bit-exact deterministic.
  struct ActiveGammaPair {
    std::size_t pair_idx{};
    std::size_t si{};
    std::size_t sj{};
    double pair_l1{};
    unsigned lab{};
  };
  std::vector<ActiveGammaPair> active_pairs;
  active_pairs.reserve(total_shell_pairs / 2);
  {
    std::size_t pair_idx = 0;
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      const auto& span_i = orb_spans[si];
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj, ++pair_idx) {
        const double q_ab = state.orbital_pair_bounds[pair_idx];
        if (q_ab == 0.0) continue;
        const auto& span_j = orb_spans[sj];
        const bool same_shell = (si == sj);
        double pair_l1 = 0.0;
        for (std::size_t li = 0; li < span_i.ao_count; ++li) {
          const std::size_t i = span_i.ao_begin + li;
          for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
            const std::size_t j = span_j.ao_begin + lj;
            const double d_sym = (i == j) ? cart_density[matrix_index(i, j, state.cartesian_nbf)]
                                          : (cart_density[matrix_index(i, j, state.cartesian_nbf)] +
                                             cart_density[matrix_index(j, i, state.cartesian_nbf)]);
            pair_l1 += std::abs(d_sym);
          }
        }
        if (pair_l1 == 0.0 || q_ab * max_aux_bound * pair_l1 < tol) continue;
        active_pairs.push_back(
            {pair_idx, si, sj, pair_l1, span_i.angular_momentum + span_j.angular_momentum});
      }
    }
    std::stable_sort(
        active_pairs.begin(), active_pairs.end(),
        [](const ActiveGammaPair& a, const ActiveGammaPair& b) { return a.lab > b.lab; });
  }

  const unsigned nthreads = df_host_worker_count(active_pairs.size());
  // Use Neumaier compensated summation on the Hermite/far-field accumulators so
  // summing O(10^4) opposite-sign primitive contributions preserves ~106-bit
  // precision before the Coulomb metric inverse M^+ (kappa ~ 10^5) amplifies it,
  // and pair with static cyclic striding over `active_pairs` (already sorted by
  // descending `lab`) for bit-for-bit deterministic multi-threaded reduction.
  const auto neumaier_add = [](double& sum, double& comp, double val) noexcept {
    const double t = sum + val;
    if (std::abs(sum) >= std::abs(val))
      comp += (sum - t) + val;
    else
      comp += (val - t) + sum;
    sum = t;
  };
  std::vector<std::vector<double>> partials(nthreads, std::vector<double>(total_aux_h, 0.0));
  std::vector<std::vector<double>> partials_comp(nthreads, std::vector<double>(total_aux_h, 0.0));
  std::vector<std::vector<double>> partials_ff;
  std::vector<std::vector<double>> partials_ff_comp;
  if (use_marij && total_ff_slots > 0) {
    partials_ff.assign(nthreads, std::vector<double>(total_ff_slots, 0.0));
    partials_ff_comp.assign(nthreads, std::vector<double>(total_ff_slots, 0.0));
  }
  std::vector<std::vector<double>> partials_m;
  std::vector<std::vector<std::uint8_t>> partials_bin_used;
  if (total_m_doubles > 0) {
    partials_m.assign(nthreads, std::vector<double>(total_m_doubles, 0.0));
    partials_bin_used.assign(nthreads, std::vector<std::uint8_t>(natoms * kMarijBinCount, 0));
  }

  struct NonzeroDh {
    unsigned t{};
    unsigned u{};
    unsigned v{};
    double val{};
    double val_p{};
  };

  run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
    auto& local_aux = partials[tid];
    auto& local_aux_comp = partials_comp[tid];
    double* local_ff = (use_marij && total_ff_slots > 0) ? partials_ff[tid].data() : nullptr;
    double* local_ff_comp =
        (use_marij && total_ff_slots > 0) ? partials_ff_comp[tid].data() : nullptr;
    double* local_m = (total_m_doubles > 0) ? partials_m[tid].data() : nullptr;
    std::uint8_t* local_used = (total_m_doubles > 0) ? partials_bin_used[tid].data() : nullptr;
    std::vector<double> d_h, r_cur, r_prev;
    std::vector<NonzeroDh> nz_dh;
    std::vector<std::size_t> d_offs;
    std::array<ScalarHermite, 3> h_ab;
    for (std::size_t work_idx = tid; work_idx < active_pairs.size(); work_idx += active) {
      {
        const auto& work = active_pairs[work_idx];
        const std::size_t idx = work.pair_idx;
        const std::size_t si = work.si;
        const std::size_t sj = work.sj;
        const double q_ab = state.orbital_pair_bounds[idx];
        const double pair_l1 = work.pair_l1;
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const bool same_shell = (si == sj);

        const core::Shell& shell_i = state.orbital_system.shells[si];
        const core::Shell& shell_j = state.orbital_system.shells[sj];
        const auto& pos_a = state.orbital_system.atoms[shell_i.atom_index].position;
        const auto& pos_b = state.orbital_system.atoms[shell_j.atom_index].position;
        const double rab2 = (pos_a[0] - pos_b[0]) * (pos_a[0] - pos_b[0]) +
                            (pos_a[1] - pos_b[1]) * (pos_a[1] - pos_b[1]) +
                            (pos_a[2] - pos_b[2]) * (pos_a[2] - pos_b[2]);
        const unsigned la = span_i.angular_momentum;
        const unsigned lb = span_j.angular_momentum;
        const unsigned lab = la + lb;
        const unsigned dim_ab = lab + 1;
        const std::size_t ab_cube = static_cast<std::size_t>(dim_ab) * dim_ab * dim_ab;
        if (d_h.size() < ab_cube) d_h.resize(ab_cube);

        const bool same_atom = (shell_i.atom_index == shell_j.atom_index);
        const std::size_t nj = shell_j.primitives.size();
        const std::size_t prim_pair_base =
            has_orb_prim_bounds ? state.orbital_pair_prim_offsets[idx] : 0;
        for (std::size_t pi_idx = 0; pi_idx < shell_i.primitives.size(); ++pi_idx) {
          const core::Primitive& prim_i = shell_i.primitives[pi_idx];
          for (std::size_t pj_idx = 0; pj_idx < nj; ++pj_idx) {
            const core::Primitive& prim_j = shell_j.primitives[pj_idx];
            const double p_exp = prim_i.exponent + prim_j.exponent;
            const double mu = prim_i.exponent * prim_j.exponent / p_exp;
            if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
            const double q_prim =
                has_orb_prim_bounds
                    ? state.orbital_primitive_pair_bounds[prim_pair_base + pi_idx * nj + pj_idx]
                    : q_ab;
            if (q_prim == 0.0 || q_prim * max_aux_prim_bound * pair_l1 < tol) continue;

            const double px = (prim_i.exponent * pos_a[0] + prim_j.exponent * pos_b[0]) / p_exp;
            const double py = (prim_i.exponent * pos_a[1] + prim_j.exponent * pos_b[1]) / p_exp;
            const double pz = (prim_i.exponent * pos_a[2] + prim_j.exponent * pos_b[2]) / p_exp;
            fill_hermite_scalar(la, lb, px, pos_a[0], pos_b[0], prim_i.exponent, prim_j.exponent,
                                h_ab[0]);
            fill_hermite_scalar(la, lb, py, pos_a[1], pos_b[1], prim_i.exponent, prim_j.exponent,
                                h_ab[1]);
            fill_hermite_scalar(la, lb, pz, pos_a[2], pos_b[2], prim_i.exponent, prim_j.exponent,
                                h_ab[2]);

            // Pre-contract D_cart into compact nonzero Hermite density D_H(t,u,v) ONCE.
            const double cij = prim_i.coefficient * prim_j.coefficient;
            std::fill_n(d_h.data(), ab_cube, 0.0);
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i = span_i.ao_begin + li;
              const AoView& ao_i = orbital_aos[i];
              const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
              for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                const std::size_t j = span_j.ao_begin + lj;
                const double d_sym = (i == j)
                                         ? cart_density[matrix_index(i, j, state.cartesian_nbf)]
                                         : (cart_density[matrix_index(i, j, state.cartesian_nbf)] +
                                            cart_density[matrix_index(j, i, state.cartesian_nbf)]);
                if (d_sym == 0.0) continue;
                const AoView& ao_j = orbital_aos[j];
                const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                const double w =
                    d_sym * cij * ao_i.component_normalization * ao_j.component_normalization;
                for (unsigned t = 0; t <= ax + bx; ++t) {
                  const double ex = w * h_ab[0].at(ax, bx, t);
                  if (ex == 0.0) continue;
                  for (unsigned u = 0; u <= ay + by; ++u) {
                    const double ey = ex * h_ab[1].at(ay, by, u);
                    if (ey == 0.0) continue;
                    double* dst = d_h.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                    for (unsigned v = 0; v <= az + bz; ++v) {
                      const double ez = h_ab[2].at(az, bz, v);
                      if (ez != 0.0) dst[v] += ey * ez;
                    }
                  }
                }
              }
            }

            const double pi_over_p = std::numbers::pi / p_exp;
            const double p_scale = pi_over_p * std::sqrt(pi_over_p);
            nz_dh.clear();
            for (unsigned t = 0; t <= lab; ++t) {
              for (unsigned u = 0; u + t <= lab; ++u) {
                const double* d_row =
                    d_h.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                const unsigned max_v = lab - t - u;
                for (unsigned v = 0; v <= max_v; ++v) {
                  const double val = d_row[v];
                  if (val != 0.0) nz_dh.push_back({t, u, v, val, p_scale * val});
                }
              }
            }
            if (nz_dh.empty()) continue;
            const std::size_t n_nz = nz_dh.size();
            if (d_offs.size() < n_nz) d_offs.resize(n_nz);

            // Atom-Centered MARI-J (Level B) P2M accumulation: offload all well-separated
            // auxiliary prefixes across all atoms A into a single O(1) multipole update.
            const std::size_t* m2l_row = nullptr;
            if (local_m != nullptr) {
              const std::size_t b_atom =
                  same_atom ? shell_i.atom_index
                            : (prim_i.exponent >= prim_j.exponent ? shell_i.atom_index
                                                                  : shell_j.atom_index);
              const auto& pos_b_atom = state.orbital_system.atoms[b_atom].position;
              const double dxb = same_atom ? 0.0 : (px - pos_b_atom[0]);
              const double dyb = same_atom ? 0.0 : (py - pos_b_atom[1]);
              const double dzb = same_atom ? 0.0 : (pz - pos_b_atom[2]);
              const double delta_norm =
                  same_atom ? 0.0 : std::sqrt(dxb * dxb + dyb * dyb + dzb * dzb);
              const std::size_t bin = select_marij_bin(same_atom, lab, p_exp, delta_norm);
              if (bin < kMarijBinCount) {
                const std::size_t slot = b_atom * kMarijBinCount + bin;
                if (bin_has_m2l[slot]) {
                  marij_p2m_accumulate(lab, kMarijBins[bin].l_orb, d_h.data(), p_scale, dxb, dyb,
                                       dzb, orb_table, local_m + bin_m_offsets[slot]);
                  local_used[slot] = 1;
                  m2l_row = m2l_splits.data() + slot * natoms;
                }
              }
            }

            for (const std::size_t atom_idx : active_atoms) {
              const auto& atom = aux_atoms[atom_idx];
              const std::size_t m2l_count = m2l_row ? m2l_row[atom_idx] : 0;
              if (m2l_count >= atom.prims.size()) continue;
              if (q_prim * atom.suffix_max_bound[m2l_count] * pair_l1 < tol) continue;
              const double dx = px - atom.pos[0];
              const double dy = py - atom.pos[1];
              const double dz = pz - atom.pos[2];
              const double r2 = dx * dx + dy * dy + dz * dz;

              // Level A fallback: collapse any remaining far-field sub-interval [m2l_count,
              // ff_count) using a 1D difference-array update (+phi at ff_count-1, -phi at
              // m2l_count-1).
              std::size_t ff_count = m2l_count;
              if (local_ff != nullptr && r2 > 0.0) {
                const double t_ff =
                    level_a_t_base + level_a_t_slope * static_cast<double>(lab + atom.max_lc);
                const double pr2 = p_exp * r2;
                if (pr2 > t_ff) {
                  const double q_crit = (t_ff * p_exp) / (pr2 - t_ff);
                  if (atom.prims.back().q_exp >= q_crit) {
                    ff_count = atom.prims.size();
                  } else if (atom.prims[m2l_count].q_exp >= q_crit) {
                    auto it = std::upper_bound(
                        atom.prims.begin() + static_cast<std::ptrdiff_t>(m2l_count),
                        atom.prims.end(), q_crit,
                        [](double crit, const AuxAtomPrim& ap) { return crit > ap.q_exp; });
                    ff_count = static_cast<std::size_t>(it - atom.prims.begin());
                  }
                }
              }

              if (ff_count > m2l_count) {
                unsigned lmax_sub = 0;
                double sub_max_bound = 0.0;
                for (std::size_t k = m2l_count; k < ff_count; ++k) {
                  lmax_sub = std::max(lmax_sub, atom.prims[k].lc);
                  sub_max_bound = std::max(sub_max_bound, atom.prims[k].bound);
                }
                if (q_prim * sub_max_bound * pair_l1 >= tol) {
                  const std::size_t ntri_ff = aux_table.deg_end[lmax_sub];
                  const unsigned dim_r = lab + lmax_sub + 1U;
                  fill_point_coulomb_scalar(lab + lmax_sub, dx, dy, dz, r2, r_cur, r_prev);
                  const std::size_t add_off = atom.ff_slot_offset + (ff_count - 1U) * atom.ntriples;
                  const std::size_t sub_off =
                      (m2l_count > 0) ? (atom.ff_slot_offset + (m2l_count - 1U) * atom.ntriples)
                                      : 0;
                  double* dst_add = local_ff + add_off;
                  double* dst_add_c = local_ff_comp + add_off;
                  double* dst_sub = (m2l_count > 0) ? (local_ff + sub_off) : nullptr;
                  double* dst_sub_c = (m2l_count > 0) ? (local_ff_comp + sub_off) : nullptr;
                  const std::size_t r_stride = static_cast<std::size_t>(dim_r) * dim_r;
                  if (lab == 0) {
                    const double d0p = p_scale * d_h[0];
                    for (std::size_t ti = 0; ti < ntri_ff; ++ti) {
                      const auto& tr = aux_table.triples[ti];
                      const double v = d0p * r_cur[tr.tau * r_stride + tr.nu * dim_r + tr.phi];
                      neumaier_add(dst_add[ti], dst_add_c[ti], v);
                      if (dst_sub != nullptr) neumaier_add(dst_sub[ti], dst_sub_c[ti], -v);
                    }
                  } else if (lab == 1) {
                    const double d000 = p_scale * d_h[0], d001 = p_scale * d_h[1];
                    const double d010 = p_scale * d_h[2], d100 = p_scale * d_h[4];
                    for (std::size_t ti = 0; ti < ntri_ff; ++ti) {
                      const auto& tr = aux_table.triples[ti];
                      const double* r0 = r_cur.data() + tr.tau * r_stride + tr.nu * dim_r + tr.phi;
                      const double v =
                          d000 * r0[0] + d001 * r0[1] + d010 * r0[dim_r] + d100 * r0[r_stride];
                      neumaier_add(dst_add[ti], dst_add_c[ti], v);
                      if (dst_sub != nullptr) neumaier_add(dst_sub[ti], dst_sub_c[ti], -v);
                    }
                  } else if (lab == 2) {
                    const double d000 = p_scale * d_h[0], d001 = p_scale * d_h[1],
                                 d002 = p_scale * d_h[2];
                    const double d010 = p_scale * d_h[3], d011 = p_scale * d_h[4],
                                 d020 = p_scale * d_h[6];
                    const double d100 = p_scale * d_h[9], d101 = p_scale * d_h[10],
                                 d110 = p_scale * d_h[12], d200 = p_scale * d_h[18];
                    const std::size_t r_2d = 2U * dim_r;
                    const std::size_t r_2s = 2U * r_stride;
                    for (std::size_t ti = 0; ti < ntri_ff; ++ti) {
                      const auto& tr = aux_table.triples[ti];
                      const double* r0 = r_cur.data() + tr.tau * r_stride + tr.nu * dim_r + tr.phi;
                      const double v = d000 * r0[0] + d001 * r0[1] + d002 * r0[2] +
                                       d010 * r0[dim_r] + d011 * r0[dim_r + 1] + d020 * r0[r_2d] +
                                       d100 * r0[r_stride] + d101 * r0[r_stride + 1] +
                                       d110 * r0[r_stride + dim_r] + d200 * r0[r_2s];
                      neumaier_add(dst_add[ti], dst_add_c[ti], v);
                      if (dst_sub != nullptr) neumaier_add(dst_sub[ti], dst_sub_c[ti], -v);
                    }
                  } else {
                    for (std::size_t k = 0; k < n_nz; ++k) {
                      d_offs[k] = nz_dh[k].t * r_stride + nz_dh[k].u * dim_r + nz_dh[k].v;
                    }
                    for (std::size_t ti = 0; ti < ntri_ff; ++ti) {
                      const auto& tr = aux_table.triples[ti];
                      const double* r_base =
                          r_cur.data() + tr.tau * r_stride + tr.nu * dim_r + tr.phi;
                      double acc = 0.0;
                      for (std::size_t k = 0; k < n_nz; ++k)
                        acc += nz_dh[k].val_p * r_base[d_offs[k]];
                      neumaier_add(dst_add[ti], dst_add_c[ti], acc);
                      if (dst_sub != nullptr) neumaier_add(dst_sub[ti], dst_sub_c[ti], -acc);
                    }
                  }
                }
              }

              // Near-field suffix: exact Boys evaluation for overlapping primitives.
              for (std::size_t ap_idx = ff_count; ap_idx < atom.prims.size(); ++ap_idx) {
                const auto& ap = atom.prims[ap_idx];
                if (q_prim * ap.bound * pair_l1 < tol) continue;
                const double q_exp = ap.q_exp;
                const double rho = p_exp * q_exp / (p_exp + q_exp);
                const double prefactor =
                    kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
                const unsigned lc = ap.lc;
                const unsigned dim_c = lc + 1U;
                const unsigned dim_r = lab + lc + 1U;
                const std::size_t r_stride = static_cast<std::size_t>(dim_r) * dim_r;
                const unsigned lc_parity = lc & 1U;
                fill_coulomb_scalar<true>(lab + lc, rho, dx, dy, dz, 0.0, r_cur, r_prev);

                double* aux_dst = local_aux.data() + ap.aux_h_offset;
                double* aux_dst_c = local_aux_comp.data() + ap.aux_h_offset;
                if (lab == 0) {
                  const double scale = prefactor * d_h[0];
                  for (std::size_t ti = 0; ti < aux_table.deg_end[lc]; ++ti) {
                    const auto& tr = aux_table.triples[ti];
                    if (tr.parity != lc_parity) continue;
                    const std::size_t dst_i =
                        (static_cast<std::size_t>(tr.tau) * dim_c + tr.nu) * dim_c + tr.phi;
                    neumaier_add(aux_dst[dst_i], aux_dst_c[dst_i],
                                 scale * r_cur[tr.tau * r_stride + tr.nu * dim_r + tr.phi]);
                  }
                } else if (lab == 1) {
                  const double d000 = d_h[0], d001 = d_h[1], d010 = d_h[2], d100 = d_h[4];
                  for (std::size_t ti = 0; ti < aux_table.deg_end[lc]; ++ti) {
                    const auto& tr = aux_table.triples[ti];
                    if (tr.parity != lc_parity) continue;
                    const double* r0 = r_cur.data() + tr.tau * r_stride + tr.nu * dim_r + tr.phi;
                    const double acc =
                        d000 * r0[0] + d001 * r0[1] + d010 * r0[dim_r] + d100 * r0[r_stride];
                    const std::size_t dst_i =
                        (static_cast<std::size_t>(tr.tau) * dim_c + tr.nu) * dim_c + tr.phi;
                    neumaier_add(aux_dst[dst_i], aux_dst_c[dst_i], prefactor * acc);
                  }
                } else if (lab == 2) {
                  const double d000 = d_h[0], d001 = d_h[1], d002 = d_h[2];
                  const double d010 = d_h[3], d011 = d_h[4], d020 = d_h[6];
                  const double d100 = d_h[9], d101 = d_h[10], d110 = d_h[12], d200 = d_h[18];
                  const std::size_t r_2d = 2U * dim_r;
                  const std::size_t r_2s = 2U * r_stride;
                  for (std::size_t ti = 0; ti < aux_table.deg_end[lc]; ++ti) {
                    const auto& tr = aux_table.triples[ti];
                    if (tr.parity != lc_parity) continue;
                    const double* r0 = r_cur.data() + tr.tau * r_stride + tr.nu * dim_r + tr.phi;
                    const double acc = d000 * r0[0] + d001 * r0[1] + d002 * r0[2] +
                                       d010 * r0[dim_r] + d011 * r0[dim_r + 1] + d020 * r0[r_2d] +
                                       d100 * r0[r_stride] + d101 * r0[r_stride + 1] +
                                       d110 * r0[r_stride + dim_r] + d200 * r0[r_2s];
                    const std::size_t dst_i =
                        (static_cast<std::size_t>(tr.tau) * dim_c + tr.nu) * dim_c + tr.phi;
                    neumaier_add(aux_dst[dst_i], aux_dst_c[dst_i], prefactor * acc);
                  }
                } else {
                  for (std::size_t k = 0; k < n_nz; ++k) {
                    d_offs[k] = nz_dh[k].t * r_stride + nz_dh[k].u * dim_r + nz_dh[k].v;
                  }
                  for (std::size_t ti = 0; ti < aux_table.deg_end[lc]; ++ti) {
                    const auto& tr = aux_table.triples[ti];
                    if (tr.parity != lc_parity) continue;
                    const double* r_base =
                        r_cur.data() + tr.tau * r_stride + tr.nu * dim_r + tr.phi;
                    double acc = 0.0;
                    for (std::size_t k = 0; k < n_nz; ++k) acc += nz_dh[k].val * r_base[d_offs[k]];
                    const std::size_t dst_i =
                        (static_cast<std::size_t>(tr.tau) * dim_c + tr.nu) * dim_c + tr.phi;
                    neumaier_add(aux_dst[dst_i], aux_dst_c[dst_i], prefactor * acc);
                  }
                }
              }
            }
          }
        }
      }
    }
  });

  // Deterministic compensated reduction across threads, Atom-Centered M2L,
  // far-field reverse suffix scatter, then transform Hermite -> Cartesian -> public.
  std::vector<double> aux_h(total_aux_h, 0.0);
  std::vector<double> aux_h_comp(total_aux_h, 0.0);
  for (unsigned tid = 0; tid < nthreads; ++tid) {
    const auto& local = partials[tid];
    const auto& local_c = partials_comp[tid];
    for (std::size_t k = 0; k < total_aux_h; ++k) {
      neumaier_add(aux_h[k], aux_h_comp[k], local[k]);
      neumaier_add(aux_h[k], aux_h_comp[k], local_c[k]);
    }
  }
  for (std::size_t k = 0; k < total_aux_h; ++k) aux_h[k] += aux_h_comp[k];
  if (use_marij && total_ff_slots > 0) {
    std::vector<double> ff_total(total_ff_slots, 0.0);
    std::vector<double> ff_total_comp(total_ff_slots, 0.0);
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      const auto& local = partials_ff[tid];
      const auto& local_c = partials_ff_comp[tid];
      for (std::size_t k = 0; k < total_ff_slots; ++k) {
        neumaier_add(ff_total[k], ff_total_comp[k], local[k]);
        neumaier_add(ff_total[k], ff_total_comp[k], local_c[k]);
      }
    }
    for (std::size_t k = 0; k < total_ff_slots; ++k) ff_total[k] += ff_total_comp[k];

    if (total_m_doubles > 0) {
      std::vector<double> total_m(total_m_doubles, 0.0);
      std::vector<std::uint8_t> bin_used(natoms * kMarijBinCount, 0);
      for (unsigned tid = 0; tid < nthreads; ++tid) {
        const auto& lm = partials_m[tid];
        const auto& lu = partials_bin_used[tid];
        for (std::size_t s = 0; s < bin_used.size(); ++s) {
          if (!lu[s]) continue;
          bin_used[s] = 1;
          const std::size_t bin = s % kMarijBinCount;
          const std::size_t ntri = orb_table.deg_end[kMarijBins[bin].l_orb];
          const std::size_t off = bin_m_offsets[s];
          double* dst = total_m.data() + off;
          const double* src = lm.data() + off;
          for (std::size_t k = 0; k < ntri; ++k) dst[k] += src[k];
        }
      }

      struct NonzeroM {
        unsigned r{};
        unsigned s{};
        unsigned w{};
        double val{};
      };
      std::vector<std::vector<NonzeroM>> bin_nz(natoms * kMarijBinCount);
      std::vector<unsigned> bin_max_deg(natoms * kMarijBinCount, 0);
      for (std::size_t s = 0; s < bin_used.size(); ++s) {
        if (!bin_used[s] || !bin_has_m2l[s]) continue;
        const std::size_t bin = s % kMarijBinCount;
        const std::size_t ntri = orb_table.deg_end[kMarijBins[bin].l_orb];
        const double* m_ptr = total_m.data() + bin_m_offsets[s];
        auto& nz = bin_nz[s];
        unsigned max_d = 0;
        for (std::size_t ti = 0; ti < ntri; ++ti) {
          if (m_ptr[ti] != 0.0) {
            const auto& tr = orb_table.triples[ti];
            nz.push_back({tr.tau, tr.nu, tr.phi, m_ptr[ti]});
            max_d = std::max(max_d, tr.tau + tr.nu + tr.phi);
          }
        }
        bin_max_deg[s] = max_d;
      }

      // Parallel M2L over target auxiliary atoms A (disjoint writes into ff_total).
      run_df_host_parallel(active_atoms.size(), [&](unsigned tid, unsigned active) {
        std::vector<double> r_cur, r_prev;
        std::vector<std::size_t> m_offs;
        for (std::size_t ai = tid; ai < active_atoms.size(); ai += active) {
          const std::size_t a_atom = active_atoms[ai];
          const auto& atom = aux_atoms[a_atom];
          for (std::size_t b_atom = 0; b_atom < natoms; ++b_atom) {
            if (b_atom == a_atom) continue;
            unsigned max_l_orb_pair = 0;
            unsigned max_l_aux_pair = 0;
            bool any_bin = false;
            for (std::size_t bin = 0; bin < kMarijBinCount; ++bin) {
              const std::size_t slot = b_atom * kMarijBinCount + bin;
              if (bin_nz[slot].empty()) continue;
              const std::size_t split = m2l_splits[slot * natoms + a_atom];
              if (split == 0) continue;
              max_l_orb_pair = std::max(max_l_orb_pair, bin_max_deg[slot]);
              max_l_aux_pair = std::max(max_l_aux_pair, atom.prefix_lmax[split]);
              any_bin = true;
            }
            if (!any_bin) continue;

            const auto& pos_b_atom = state.orbital_system.atoms[b_atom].position;
            const double dx = pos_b_atom[0] - atom.pos[0];
            const double dy = pos_b_atom[1] - atom.pos[1];
            const double dz = pos_b_atom[2] - atom.pos[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const unsigned max_l_tot = max_l_orb_pair + max_l_aux_pair;
            const unsigned dim_r = max_l_tot + 1U;
            fill_point_coulomb_scalar(max_l_tot, dx, dy, dz, r2, r_cur, r_prev);

            for (std::size_t bin = 0; bin < kMarijBinCount; ++bin) {
              const std::size_t slot = b_atom * kMarijBinCount + bin;
              const auto& nz = bin_nz[slot];
              if (nz.empty()) continue;
              const std::size_t split = m2l_splits[slot * natoms + a_atom];
              if (split == 0) continue;
              const unsigned lmax_aux = atom.prefix_lmax[split];
              const std::size_t ntri_aux = aux_table.deg_end[lmax_aux];
              if (m_offs.size() < nz.size()) m_offs.resize(nz.size());
              for (std::size_t k = 0; k < nz.size(); ++k) {
                m_offs[k] = (static_cast<std::size_t>(nz[k].r) * dim_r + nz[k].s) * dim_r + nz[k].w;
              }
              double* dst_ff = ff_total.data() + atom.ff_slot_offset + (split - 1U) * atom.ntriples;
              for (std::size_t ti = 0; ti < ntri_aux; ++ti) {
                const auto& tr = aux_table.triples[ti];
                const double* r_base = r_cur.data() +
                                       (static_cast<std::size_t>(tr.tau) * dim_r + tr.nu) * dim_r +
                                       tr.phi;
                double acc = 0.0;
                for (std::size_t k = 0; k < nz.size(); ++k) acc += nz[k].val * r_base[m_offs[k]];
                dst_ff[ti] += acc;
              }
            }
          }
        }
      });
    }

    std::vector<double> running;
    for (const std::size_t atom_idx : active_atoms) {
      const auto& atom = aux_atoms[atom_idx];
      running.assign(atom.ntriples, 0.0);
      for (std::size_t rev = atom.prims.size(); rev > 0; --rev) {
        const std::size_t k = rev - 1U;
        const double* slot = ff_total.data() + atom.ff_slot_offset + k * atom.ntriples;
        for (std::size_t ti = 0; ti < atom.ntriples; ++ti) running[ti] += slot[ti];
        const auto& ap = atom.prims[k];
        const double q_scale = ap.pi_over_q_32;
        const unsigned dim_c = ap.lc + 1U;
        const unsigned lc_parity = ap.lc & 1U;
        double* aux_dst = aux_h.data() + ap.aux_h_offset;
        for (std::size_t ti = 0; ti < aux_table.deg_end[ap.lc]; ++ti) {
          const auto& tr = aux_table.triples[ti];
          if (tr.parity != lc_parity) continue;
          aux_dst[(static_cast<std::size_t>(tr.tau) * dim_c + tr.nu) * dim_c + tr.phi] +=
              q_scale * running[ti];
        }
      }
    }
  }

  std::vector<double> gamma_cart(state.cartesian_naux, 0.0);
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const auto& span_p = aux_spans[sp];
    const core::Shell& shell_p = state.auxiliary_system.shells[sp];
    const auto& entry = aux_layout[sp];
    const unsigned dim_c = entry.lc + 1;
    for (std::size_t pp = 0; pp < shell_p.primitives.size(); ++pp) {
      const double cp_coeff = shell_p.primitives[pp].coefficient;
      const auto& hp = aux_hermite[sp].prim_hermite[pp];
      const double* h_block = aux_h.data() + entry.prims[pp].offset;
      for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
        const std::size_t p_ao = span_p.ao_begin + lp;
        const AoView& aux_ao = auxiliary_aos[p_ao];
        const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1], cz = aux_ao.angular[2];
        double sum = 0.0;
        for (unsigned tau = 0; tau <= cx; ++tau) {
          const double ex = hp.at(cx, 0, tau);
          if (ex == 0.0) continue;
          for (unsigned nu = 0; nu <= cy; ++nu) {
            const double ey = ex * hp.at(cy, 0, nu);
            if (ey == 0.0) continue;
            const double* h_row = h_block + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
            for (unsigned phi = 0; phi <= cz; ++phi) {
              const double ez = hp.at(cz, 0, phi);
              if (ez == 0.0) continue;
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              sum += sign * ey * ez * h_row[phi];
            }
          }
        }
        gamma_cart[p_ao] += cp_coeff * aux_ao.component_normalization * sum;
      }
    }
  }

  if (public_auxiliary_aos.size() == state.cartesian_naux) return gamma_cart;
  std::vector<double> gamma_public(state.naux, 0.0);
  for (std::size_t p = 0; p < state.naux; ++p) {
    double acc = 0.0;
    for (const GlobalExpansionTerm& term : public_auxiliary_aos[p]) {
      acc += term.coefficient * gamma_cart[term.cartesian_ao];
    }
    gamma_public[p] = acc;
  }
  return gamma_public;
}

std::vector<double> streamed_df_coulomb_potential(const StreamedCoulombDfData& state,
                                                  std::span<const double> coeffs_public,
                                                  double screening_scale) {
  if (coeffs_public.size() != state.naux)
    throw std::invalid_argument("streamed DF potential coefficient shape mismatch");
  if (!std::isfinite(screening_scale) || screening_scale < 0.0)
    throw std::invalid_argument("streamed DF screening scale must be finite and nonnegative");

  const std::vector<GlobalAoExpansion> public_orbital_aos =
      public_ao_expansions(state.orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(state.auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(state.orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(state.auxiliary_system);
  const auto orb_spans = group_cartesian_shells(state.orbital_system);
  const auto aux_spans = group_cartesian_shells(state.auxiliary_system);
  const auto aux_hermite = precompute_aux_shell_hermite(state.auxiliary_system);

  const std::vector<double> cart_coeffs =
      (public_auxiliary_aos.size() == state.cartesian_naux)
          ? std::vector<double>(coeffs_public.begin(), coeffs_public.end())
          : pullback_vector_weights(coeffs_public, state.cartesian_naux, public_auxiliary_aos);

  // Precompute active auxiliary Hermite coefficients grouped by atom and sorted
  // by descending exponent q_exp, with compact nonzero prefix sums for exact
  // far-field point-Coulomb collapse.
  struct NonzeroAuxCoeff {
    unsigned tau{};
    unsigned nu{};
    unsigned phi{};
    double val{};
  };
  struct AuxAtomPrimCoeff {
    double q_exp{};
    double pi_over_q_32{};
    double weight_bound{};
    unsigned lc{};
    std::size_t order_key{};
    std::vector<NonzeroAuxCoeff> nz;
  };
  struct AuxAtomPotGroup {
    std::size_t atom_index{};
    std::array<double, 3> pos{};
    unsigned max_lc{};
    std::size_t ntriples{};
    double sum_weight_bound{};
    std::vector<AuxAtomPrimCoeff> prims;
    std::vector<double> prefix_sum_weight_bound;
    std::vector<unsigned> prefix_lmax;
    std::vector<double> prefix_q;  // dense [(m_count + 1) * ntriples]
    std::vector<std::vector<NonzeroAuxCoeff>> prefix_nz;
  };

  const bool has_aux_prim_bounds =
      state.auxiliary_shell_prim_offsets.size() == aux_spans.size() + 1 &&
      state.auxiliary_primitive_bounds.size() == state.auxiliary_shell_prim_offsets.back();
  const std::size_t natoms = state.orbital_system.atoms.size();
  std::vector<AuxAtomPotGroup> aux_atoms(natoms);
  for (std::size_t a = 0; a < natoms; ++a) {
    aux_atoms[a].atom_index = a;
    aux_atoms[a].pos = state.orbital_system.atoms[a].position;
  }

  double max_aux_weight = 0.0;
  double max_aux_prim_weight = 0.0;
  unsigned global_max_aux_l = 0;
  std::size_t order_key = 0;
  std::vector<double> c_buf;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const auto& span_p = aux_spans[sp];
    const core::Shell& shell_p = state.auxiliary_system.shells[sp];
    double shell_l1 = 0.0;
    for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
      shell_l1 += std::abs(cart_coeffs[span_p.ao_begin + lp]);
    }
    const double shell_weight_bound = state.auxiliary_shell_bounds[sp] * shell_l1;
    max_aux_weight = std::max(max_aux_weight, shell_weight_bound);
    if (shell_l1 == 0.0) continue;

    const unsigned lc = span_p.angular_momentum;
    global_max_aux_l = std::max(global_max_aux_l, lc);
    const unsigned dim_c = lc + 1U;
    const std::size_t c_cube = static_cast<std::size_t>(dim_c) * dim_c * dim_c;
    const unsigned lc_parity = lc & 1U;
    auto& atom_group = aux_atoms[shell_p.atom_index];

    for (std::size_t pp = 0; pp < shell_p.primitives.size(); ++pp) {
      const auto& prim_p = shell_p.primitives[pp];
      const double pbound =
          has_aux_prim_bounds
              ? state.auxiliary_primitive_bounds[state.auxiliary_shell_prim_offsets[sp] + pp]
              : state.auxiliary_shell_bounds[sp];
      const double prim_weight_bound = pbound * shell_l1;
      if (prim_weight_bound == 0.0) continue;

      const auto& hp = aux_hermite[sp].prim_hermite[pp];
      c_buf.assign(c_cube, 0.0);
      for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
        const std::size_t p_ao = span_p.ao_begin + lp;
        const double cw = cart_coeffs[p_ao];
        if (cw == 0.0) continue;
        const AoView& aux_ao = auxiliary_aos[p_ao];
        const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1], cz = aux_ao.angular[2];
        const double w_p = cw * prim_p.coefficient * aux_ao.component_normalization;
        for (unsigned tau = 0; tau <= cx; ++tau) {
          const double ex = w_p * hp.at(cx, 0, tau);
          if (ex == 0.0) continue;
          for (unsigned nu = 0; nu <= cy; ++nu) {
            const double ey = ex * hp.at(cy, 0, nu);
            if (ey == 0.0) continue;
            double* dst = c_buf.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
            for (unsigned phi = 0; phi <= cz; ++phi) {
              const double ez = hp.at(cz, 0, phi);
              if (ez == 0.0) continue;
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              dst[phi] += sign * ey * ez;
            }
          }
        }
      }

      AuxAtomPrimCoeff pc;
      pc.q_exp = prim_p.exponent;
      const double pi_over_q = std::numbers::pi / pc.q_exp;
      pc.pi_over_q_32 = pi_over_q * std::sqrt(pi_over_q);
      pc.weight_bound = prim_weight_bound;
      pc.lc = lc;
      pc.order_key = order_key++;
      for (unsigned tau = 0; tau <= lc; ++tau) {
        for (unsigned nu = 0; nu + tau <= lc; ++nu) {
          const double* c_row = c_buf.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
          const unsigned max_phi = lc - tau - nu;
          const unsigned phi0 = ((tau + nu) & 1U) == lc_parity ? 0U : 1U;
          for (unsigned phi = phi0; phi <= max_phi; phi += 2U) {
            const double val = c_row[phi];
            if (val != 0.0) pc.nz.push_back({tau, nu, phi, val});
          }
        }
      }
      if (pc.nz.empty()) continue;
      atom_group.max_lc = std::max(atom_group.max_lc, lc);
      atom_group.sum_weight_bound += prim_weight_bound;
      max_aux_prim_weight = std::max(max_aux_prim_weight, prim_weight_bound);
      atom_group.prims.push_back(std::move(pc));
    }
  }

  std::vector<double> j_cart(checked_product(state.cartesian_nbf, state.cartesian_nbf), 0.0);
  if (max_aux_weight == 0.0 || max_aux_prim_weight == 0.0) {
    return std::vector<double>(checked_product(state.nbf, state.nbf), 0.0);
  }

  const AuxHermiteTripleTable aux_table = build_aux_hermite_triple_table(global_max_aux_l);
  const bool use_marij = marij_far_field_enabled();
  std::vector<std::size_t> active_atoms;
  active_atoms.reserve(natoms);
  double max_atom_sum_weight = 0.0;
  std::vector<double> accum;
  for (std::size_t a = 0; a < natoms; ++a) {
    auto& atom = aux_atoms[a];
    if (atom.prims.empty() || atom.sum_weight_bound == 0.0) continue;
    std::sort(atom.prims.begin(), atom.prims.end(),
              [](const AuxAtomPrimCoeff& lhs, const AuxAtomPrimCoeff& rhs) {
                if (lhs.q_exp != rhs.q_exp) return lhs.q_exp > rhs.q_exp;
                return lhs.order_key < rhs.order_key;
              });
    max_atom_sum_weight = std::max(max_atom_sum_weight, atom.sum_weight_bound);
    const std::size_t m_count = atom.prims.size();
    atom.ntriples = aux_table.deg_end[atom.max_lc];
    atom.prefix_sum_weight_bound.assign(m_count + 1, 0.0);
    atom.prefix_lmax.assign(m_count + 1, 0);
    if (use_marij) {
      atom.prefix_nz.resize(m_count + 1);
      const std::size_t ntri = atom.ntriples;
      atom.prefix_q.assign((m_count + 1) * ntri, 0.0);
      accum.assign(ntri, 0.0);
      for (std::size_t k = 0; k < m_count; ++k) {
        const auto& pc = atom.prims[k];
        atom.prefix_sum_weight_bound[k + 1] = atom.prefix_sum_weight_bound[k] + pc.weight_bound;
        for (const auto& term : pc.nz) {
          accum[aux_table.index_of(term.tau, term.nu, term.phi)] += pc.pi_over_q_32 * term.val;
        }
        std::copy_n(accum.data(), ntri, atom.prefix_q.data() + (k + 1) * ntri);
        auto& pnz = atom.prefix_nz[k + 1];
        unsigned max_deg = 0;
        for (std::size_t ti = 0; ti < ntri; ++ti) {
          const double v = accum[ti];
          if (v != 0.0) {
            const auto& tr = aux_table.triples[ti];
            pnz.push_back({tr.tau, tr.nu, tr.phi, v});
            max_deg = std::max(max_deg, tr.tau + tr.nu + tr.phi);
          }
        }
        atom.prefix_lmax[k + 1] = max_deg;
      }
    }
    active_atoms.push_back(a);
  }
  if (active_atoms.empty()) {
    return std::vector<double>(checked_product(state.nbf, state.nbf), 0.0);
  }

  // Precompute Atom-Centered MARI-J (Level B) well-separatedness split table and
  // evaluate parallel atom-to-atom M2L potential tensors Psi[B, b] ONCE before
  // the orbital-pair loop.
  const bool large_system = (natoms >= 16);
  const double m2l_theta_max = large_system ? 0.15 : kMarijTwoCenterThetaMax;
  const double m2l_boys_cutoff = large_system ? 34.0 : kMarijM2lBoysCutoff;
  const double level_a_t_base = large_system ? 32.0 : 42.0;
  const double level_a_t_slope = large_system ? 1.2 : 1.8;

  const AuxHermiteTripleTable orb_table = build_aux_hermite_triple_table(kMarijTwoCenterL);
  std::vector<std::size_t> m2l_splits;
  std::vector<std::uint8_t> bin_has_m2l;
  std::vector<std::size_t> bin_m_offsets;
  std::vector<double> m2l_psi;
  std::vector<std::uint8_t> psi_nonzero;
  std::size_t total_psi_doubles = 0;
  if (use_marij && natoms >= 2) {
    m2l_splits.assign(natoms * kMarijBinCount * natoms, 0);
    bin_has_m2l.assign(natoms * kMarijBinCount, 0);
    bin_m_offsets.assign(natoms * kMarijBinCount, 0);
    for (std::size_t b_atom = 0; b_atom < natoms; ++b_atom) {
      const auto& pos_b_atom = state.orbital_system.atoms[b_atom].position;
      for (std::size_t bin = 0; bin < kMarijBinCount; ++bin) {
        const auto& spec = kMarijBins[bin];
        bool any_split = false;
        std::size_t* row = m2l_splits.data() + (b_atom * kMarijBinCount + bin) * natoms;
        for (const std::size_t a_atom : active_atoms) {
          if (a_atom == b_atom) continue;
          const auto& atom = aux_atoms[a_atom];
          const double dx = pos_b_atom[0] - atom.pos[0];
          const double dy = pos_b_atom[1] - atom.pos[1];
          const double dz = pos_b_atom[2] - atom.pos[2];
          const double r_ba = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (!spec.same_atom && spec.delta_max > m2l_theta_max * r_ba) continue;
          const double r_min = r_ba - spec.delta_max;
          if (r_min <= 0.0) continue;
          const double pr2 = spec.p_min * r_min * r_min;
          if (pr2 <= m2l_boys_cutoff) continue;
          const double q_crit = (m2l_boys_cutoff * spec.p_min) / (pr2 - m2l_boys_cutoff);
          std::size_t split = 0;
          if (atom.prims.back().q_exp >= q_crit) {
            split = atom.prims.size();
          } else if (atom.prims.front().q_exp >= q_crit) {
            auto it = std::upper_bound(
                atom.prims.begin(), atom.prims.end(), q_crit,
                [](double crit, const AuxAtomPrimCoeff& pc) { return crit > pc.q_exp; });
            split = static_cast<std::size_t>(it - atom.prims.begin());
          }
          if (split > 0) {
            row[a_atom] = split;
            any_split = true;
          }
        }
        if (any_split) {
          const std::size_t slot = b_atom * kMarijBinCount + bin;
          bin_has_m2l[slot] = 1;
          bin_m_offsets[slot] = total_psi_doubles;
          total_psi_doubles += orb_table.deg_end[spec.l_orb];
        }
      }
    }

    if (total_psi_doubles > 0) {
      m2l_psi.assign(total_psi_doubles, 0.0);
      psi_nonzero.assign(natoms * kMarijBinCount, 0);
      // Parallel M2L over target orbital atoms B (disjoint writes to m2l_psi[B, b]).
      run_df_host_parallel(natoms, [&](unsigned tid, unsigned active) {
        std::vector<double> r_cur, r_prev;
        for (std::size_t b_atom = tid; b_atom < natoms; b_atom += active) {
          const auto& pos_b_atom = state.orbital_system.atoms[b_atom].position;
          for (const std::size_t a_atom : active_atoms) {
            if (a_atom == b_atom) continue;
            const auto& atom = aux_atoms[a_atom];
            unsigned max_l_orb_pair = 0;
            unsigned max_l_aux_pair = 0;
            bool any_bin = false;
            for (std::size_t bin = 0; bin < kMarijBinCount; ++bin) {
              const std::size_t slot = b_atom * kMarijBinCount + bin;
              if (!bin_has_m2l[slot]) continue;
              const std::size_t split = m2l_splits[slot * natoms + a_atom];
              if (split == 0 || atom.prefix_nz[split].empty()) continue;
              max_l_orb_pair = std::max(max_l_orb_pair, kMarijBins[bin].l_orb);
              max_l_aux_pair = std::max(max_l_aux_pair, atom.prefix_lmax[split]);
              any_bin = true;
            }
            if (!any_bin) continue;

            const double dx = pos_b_atom[0] - atom.pos[0];
            const double dy = pos_b_atom[1] - atom.pos[1];
            const double dz = pos_b_atom[2] - atom.pos[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const unsigned max_l_tot = max_l_orb_pair + max_l_aux_pair;
            const unsigned dim_r = max_l_tot + 1U;
            fill_point_coulomb_scalar(max_l_tot, dx, dy, dz, r2, r_cur, r_prev);

            for (std::size_t bin = 0; bin < kMarijBinCount; ++bin) {
              const std::size_t slot = b_atom * kMarijBinCount + bin;
              if (!bin_has_m2l[slot]) continue;
              const std::size_t split = m2l_splits[slot * natoms + a_atom];
              if (split == 0 || atom.prefix_nz[split].empty()) continue;
              const auto& pnz = atom.prefix_nz[split];
              const std::size_t ntri_orb = orb_table.deg_end[kMarijBins[bin].l_orb];
              double* dst_psi = m2l_psi.data() + bin_m_offsets[slot];
              psi_nonzero[slot] = 1;
              for (const auto& term : pnz) {
                const double val = term.val;
                const double* r_base =
                    r_cur.data() + (static_cast<std::size_t>(term.tau) * dim_r + term.nu) * dim_r +
                    term.phi;
                for (std::size_t ti = 0; ti < ntri_orb; ++ti) {
                  const auto& tr = orb_table.triples[ti];
                  dst_psi[ti] +=
                      val *
                      r_base[(static_cast<std::size_t>(tr.tau) * dim_r + tr.nu) * dim_r + tr.phi];
                }
              }
            }
          }
        }
      });
    }
  }

  const double tol = state.screening_tolerance * std::min(1.0, screening_scale);
  const std::size_t total_shell_pairs = orb_spans.size() * (orb_spans.size() + 1) / 2;
  const bool has_orb_prim_bounds =
      state.orbital_pair_prim_offsets.size() == total_shell_pairs + 1 &&
      state.orbital_primitive_pair_bounds.size() == state.orbital_pair_prim_offsets.back();

  struct ActivePotPair {
    std::size_t pair_idx{};
    std::size_t si{};
    std::size_t sj{};
    unsigned lab{};
  };
  std::vector<ActivePotPair> active_pairs;
  active_pairs.reserve(total_shell_pairs / 2);
  {
    std::size_t pair_idx = 0;
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      const unsigned la = orb_spans[si].angular_momentum;
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj, ++pair_idx) {
        const double q_ab = state.orbital_pair_bounds[pair_idx];
        if (q_ab == 0.0 || q_ab * max_aux_weight < tol) continue;
        active_pairs.push_back({pair_idx, si, sj, la + orb_spans[sj].angular_momentum});
      }
    }
    std::stable_sort(active_pairs.begin(), active_pairs.end(),
                     [](const ActivePotPair& a, const ActivePotPair& b) { return a.lab > b.lab; });
  }

  const auto accumulate_jh = [](unsigned lab, unsigned dim_ab, unsigned dim_r, double scale,
                                const std::vector<NonzeroAuxCoeff>& terms, const double* r_data,
                                double* j_h) {
    const std::size_t r_stride = static_cast<std::size_t>(dim_r) * dim_r;
    if (lab == 0) {
      double acc = 0.0;
      for (const auto& term : terms) {
        acc += term.val * r_data[term.tau * r_stride + term.nu * dim_r + term.phi];
      }
      j_h[0] += scale * acc;
    } else if (lab == 1) {
      double j000 = 0.0, j001 = 0.0, j010 = 0.0, j100 = 0.0;
      for (const auto& term : terms) {
        const double w = term.val;
        const double* r0 = r_data + term.tau * r_stride + term.nu * dim_r + term.phi;
        j000 += w * r0[0];
        j001 += w * r0[1];
        j010 += w * r0[dim_r];
        j100 += w * r0[r_stride];
      }
      j_h[0] += scale * j000;
      j_h[1] += scale * j001;
      j_h[2] += scale * j010;
      j_h[4] += scale * j100;
    } else if (lab == 2) {
      double j000 = 0.0, j001 = 0.0, j002 = 0.0, j010 = 0.0, j011 = 0.0;
      double j020 = 0.0, j100 = 0.0, j101 = 0.0, j110 = 0.0, j200 = 0.0;
      const std::size_t r_2d = 2U * dim_r;
      const std::size_t r_2s = 2U * r_stride;
      for (const auto& term : terms) {
        const double w = term.val;
        const double* r0 = r_data + term.tau * r_stride + term.nu * dim_r + term.phi;
        j000 += w * r0[0];
        j001 += w * r0[1];
        j002 += w * r0[2];
        j010 += w * r0[dim_r];
        j011 += w * r0[dim_r + 1];
        j020 += w * r0[r_2d];
        j100 += w * r0[r_stride];
        j101 += w * r0[r_stride + 1];
        j110 += w * r0[r_stride + dim_r];
        j200 += w * r0[r_2s];
      }
      j_h[0] += scale * j000;
      j_h[1] += scale * j001;
      j_h[2] += scale * j002;
      j_h[3] += scale * j010;
      j_h[4] += scale * j011;
      j_h[6] += scale * j020;
      j_h[9] += scale * j100;
      j_h[10] += scale * j101;
      j_h[12] += scale * j110;
      j_h[18] += scale * j200;
    } else {
      for (const auto& term : terms) {
        const double cw = scale * term.val;
        for (unsigned t = 0; t <= lab; ++t) {
          const std::size_t t_off = static_cast<std::size_t>(t + term.tau) * r_stride;
          for (unsigned u = 0; u + t <= lab; ++u) {
            double* dst = j_h + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
            const double* r_row =
                r_data + t_off + static_cast<std::size_t>(u + term.nu) * dim_r + term.phi;
            const unsigned max_v = lab - t - u;
            for (unsigned v = 0; v <= max_v; ++v) dst[v] += cw * r_row[v];
          }
        }
      }
    }
  };

  // Disjoint (si, sj) blocks write directly into j_cart with zero locks or thread-local nbf^2
  // buffers. Dynamic chunking over lab-descending pairs eliminates tail load imbalance while
  // staying bit-exact deterministic.
  std::atomic<std::size_t> next_pair{0};
  run_df_host_parallel(active_pairs.size(), [&](unsigned /*tid*/, unsigned /*active*/) {
    std::vector<double> j_h, r_cur, r_prev;
    std::vector<NonzeroAuxCoeff> sub_nz;
    std::array<ScalarHermite, 3> h_ab;
    constexpr std::size_t kChunk = 16;
    for (;;) {
      const std::size_t chunk_begin = next_pair.fetch_add(kChunk, std::memory_order_relaxed);
      if (chunk_begin >= active_pairs.size()) break;
      const std::size_t chunk_end = std::min(chunk_begin + kChunk, active_pairs.size());
      for (std::size_t work_idx = chunk_begin; work_idx < chunk_end; ++work_idx) {
        const auto& work = active_pairs[work_idx];
        const std::size_t idx = work.pair_idx;
        const std::size_t si = work.si;
        const std::size_t sj = work.sj;
        const double q_ab = state.orbital_pair_bounds[idx];
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const core::Shell& shell_i = state.orbital_system.shells[si];
        const core::Shell& shell_j = state.orbital_system.shells[sj];
        const auto& pos_a = state.orbital_system.atoms[shell_i.atom_index].position;
        const auto& pos_b = state.orbital_system.atoms[shell_j.atom_index].position;
        const double rab2 = (pos_a[0] - pos_b[0]) * (pos_a[0] - pos_b[0]) +
                            (pos_a[1] - pos_b[1]) * (pos_a[1] - pos_b[1]) +
                            (pos_a[2] - pos_b[2]) * (pos_a[2] - pos_b[2]);
        const unsigned la = span_i.angular_momentum;
        const unsigned lb = span_j.angular_momentum;
        const unsigned lab = la + lb;
        const unsigned dim_ab = lab + 1U;
        const std::size_t ab_cube = static_cast<std::size_t>(dim_ab) * dim_ab * dim_ab;
        if (j_h.size() < ab_cube) j_h.resize(ab_cube);
        const bool same_shell = (si == sj);
        const bool same_atom = (shell_i.atom_index == shell_j.atom_index);

        const std::size_t nj = shell_j.primitives.size();
        const std::size_t prim_pair_base =
            has_orb_prim_bounds ? state.orbital_pair_prim_offsets[idx] : 0;
        for (std::size_t pi_idx = 0; pi_idx < shell_i.primitives.size(); ++pi_idx) {
          const core::Primitive& prim_i = shell_i.primitives[pi_idx];
          for (std::size_t pj_idx = 0; pj_idx < nj; ++pj_idx) {
            const core::Primitive& prim_j = shell_j.primitives[pj_idx];
            const double p_exp = prim_i.exponent + prim_j.exponent;
            const double mu = prim_i.exponent * prim_j.exponent / p_exp;
            if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
            const double q_prim =
                has_orb_prim_bounds
                    ? state.orbital_primitive_pair_bounds[prim_pair_base + pi_idx * nj + pj_idx]
                    : q_ab;
            if (q_prim == 0.0 || q_prim * max_atom_sum_weight < tol) continue;

            const double px = (prim_i.exponent * pos_a[0] + prim_j.exponent * pos_b[0]) / p_exp;
            const double py = (prim_i.exponent * pos_a[1] + prim_j.exponent * pos_b[1]) / p_exp;
            const double pz = (prim_i.exponent * pos_a[2] + prim_j.exponent * pos_b[2]) / p_exp;
            const double pi_over_p = std::numbers::pi / p_exp;
            const double p_scale = pi_over_p * std::sqrt(pi_over_p);
            std::fill_n(j_h.data(), ab_cube, 0.0);
            bool any_jh = false;

            // Atom-Centered MARI-J (Level B) L2P evaluation: accumulate all well-separated
            // far-field atoms A in O(1) via separable 1D X -> Y -> Z Taylor shift.
            const std::size_t* m2l_row = nullptr;
            if (total_psi_doubles > 0) {
              const std::size_t b_atom =
                  same_atom ? shell_i.atom_index
                            : (prim_i.exponent >= prim_j.exponent ? shell_i.atom_index
                                                                  : shell_j.atom_index);
              const auto& pos_b_atom = state.orbital_system.atoms[b_atom].position;
              const double dxb = same_atom ? 0.0 : (px - pos_b_atom[0]);
              const double dyb = same_atom ? 0.0 : (py - pos_b_atom[1]);
              const double dzb = same_atom ? 0.0 : (pz - pos_b_atom[2]);
              const double delta_norm =
                  same_atom ? 0.0 : std::sqrt(dxb * dxb + dyb * dyb + dzb * dzb);
              const std::size_t bin = select_marij_bin(same_atom, lab, p_exp, delta_norm);
              if (bin < kMarijBinCount) {
                const std::size_t slot = b_atom * kMarijBinCount + bin;
                if (bin_has_m2l[slot]) {
                  if (psi_nonzero[slot]) {
                    marij_l2p_accumulate(lab, kMarijBins[bin].l_orb,
                                         m2l_psi.data() + bin_m_offsets[slot], p_scale, dxb, dyb,
                                         dzb, orb_table, j_h.data());
                    any_jh = true;
                  }
                  m2l_row = m2l_splits.data() + slot * natoms;
                }
              }
            }

            for (const std::size_t atom_idx : active_atoms) {
              const auto& atom = aux_atoms[atom_idx];
              const std::size_t m2l_count = m2l_row ? m2l_row[atom_idx] : 0;
              if (m2l_count >= atom.prims.size()) continue;
              const double rem_weight =
                  atom.sum_weight_bound - atom.prefix_sum_weight_bound[m2l_count];
              if (q_prim * rem_weight < tol) continue;
              const double dx = px - atom.pos[0];
              const double dy = py - atom.pos[1];
              const double dz = pz - atom.pos[2];
              const double r2 = dx * dx + dy * dy + dz * dz;

              std::size_t ff_count = m2l_count;
              if (use_marij && r2 > 0.0) {
                const double t_ff =
                    level_a_t_base + level_a_t_slope * static_cast<double>(lab + atom.max_lc);
                const double pr2 = p_exp * r2;
                if (pr2 > t_ff) {
                  const double q_crit = (t_ff * p_exp) / (pr2 - t_ff);
                  if (atom.prims.back().q_exp >= q_crit) {
                    ff_count = atom.prims.size();
                  } else if (atom.prims[m2l_count].q_exp >= q_crit) {
                    auto it = std::upper_bound(
                        atom.prims.begin() + static_cast<std::ptrdiff_t>(m2l_count),
                        atom.prims.end(), q_crit,
                        [](double crit, const AuxAtomPrimCoeff& pc) { return crit > pc.q_exp; });
                    ff_count = static_cast<std::size_t>(it - atom.prims.begin());
                  }
                }
              }

              if (ff_count > m2l_count) {
                const double sub_weight = atom.prefix_sum_weight_bound[ff_count] -
                                          atom.prefix_sum_weight_bound[m2l_count];
                if (q_prim * sub_weight >= tol) {
                  const std::vector<NonzeroAuxCoeff>* pnz_ptr = nullptr;
                  unsigned lmax_ff = 0;
                  if (m2l_count == 0) {
                    pnz_ptr = &atom.prefix_nz[ff_count];
                    lmax_ff = atom.prefix_lmax[ff_count];
                  } else {
                    sub_nz.clear();
                    const std::size_t ntri = atom.ntriples;
                    const double* q_hi = atom.prefix_q.data() + ff_count * ntri;
                    const double* q_lo = atom.prefix_q.data() + m2l_count * ntri;
                    for (std::size_t ti = 0; ti < ntri; ++ti) {
                      const double v = q_hi[ti] - q_lo[ti];
                      if (v != 0.0) {
                        const auto& tr = aux_table.triples[ti];
                        sub_nz.push_back({tr.tau, tr.nu, tr.phi, v});
                        lmax_ff = std::max(lmax_ff, tr.tau + tr.nu + tr.phi);
                      }
                    }
                    pnz_ptr = &sub_nz;
                  }
                  if (!pnz_ptr->empty()) {
                    const unsigned dim_r = lab + lmax_ff + 1U;
                    fill_point_coulomb_scalar(lab + lmax_ff, dx, dy, dz, r2, r_cur, r_prev);
                    any_jh = true;
                    accumulate_jh(lab, dim_ab, dim_r, p_scale, *pnz_ptr, r_cur.data(), j_h.data());
                  }
                }
              }

              for (std::size_t pc_idx = ff_count; pc_idx < atom.prims.size(); ++pc_idx) {
                const auto& pc = atom.prims[pc_idx];
                if (q_prim * pc.weight_bound < tol) continue;
                const double q_exp = pc.q_exp;
                const double rho = p_exp * q_exp / (p_exp + q_exp);
                const double prefactor =
                    kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
                const unsigned dim_r = lab + pc.lc + 1U;
                fill_coulomb_scalar<true>(lab + pc.lc, rho, dx, dy, dz, 0.0, r_cur, r_prev);
                any_jh = true;
                accumulate_jh(lab, dim_ab, dim_r, prefactor, pc.nz, r_cur.data(), j_h.data());
              }
            }

            if (!any_jh) continue;

            // Transform accumulated J_H(t,u,v) -> J_cart(i,j) ONCE per (prim_i, prim_j).
            fill_hermite_scalar(la, lb, px, pos_a[0], pos_b[0], prim_i.exponent, prim_j.exponent,
                                h_ab[0]);
            fill_hermite_scalar(la, lb, py, pos_a[1], pos_b[1], prim_i.exponent, prim_j.exponent,
                                h_ab[1]);
            fill_hermite_scalar(la, lb, pz, pos_a[2], pos_b[2], prim_i.exponent, prim_j.exponent,
                                h_ab[2]);
            const double cij = prim_i.coefficient * prim_j.coefficient;
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i = span_i.ao_begin + li;
              const AoView& ao_i = orbital_aos[i];
              const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
              const double w_i = cij * ao_i.component_normalization;
              for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                const std::size_t j = span_j.ao_begin + lj;
                const AoView& ao_j = orbital_aos[j];
                const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                double sum = 0.0;
                for (unsigned t = 0; t <= ax + bx; ++t) {
                  const double ex = h_ab[0].at(ax, bx, t);
                  if (ex == 0.0) continue;
                  for (unsigned u = 0; u <= ay + by; ++u) {
                    const double ey = ex * h_ab[1].at(ay, by, u);
                    if (ey == 0.0) continue;
                    const double* j_row =
                        j_h.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                    for (unsigned v = 0; v <= az + bz; ++v) {
                      const double ez = h_ab[2].at(az, bz, v);
                      if (ez != 0.0) sum += ey * ez * j_row[v];
                    }
                  }
                }
                const double contrib = w_i * ao_j.component_normalization * sum;
                j_cart[matrix_index(i, j, state.cartesian_nbf)] += contrib;
                if (i != j) j_cart[matrix_index(j, i, state.cartesian_nbf)] += contrib;
              }
            }
          }
        }
      }
    }
  });

  if (public_orbital_aos.size() == state.cartesian_nbf) return j_cart;
  return transform_matrix(j_cart.data(), state.cartesian_nbf, public_orbital_aos);
}

std::vector<double> contract_weighted_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> three_center_weights, std::span<const double> metric_weights,
    std::size_t maximum_bytes, double omega) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  if (!maximum_bytes)
    throw std::invalid_argument("density-fitting derivative contraction requires a memory budget");
  const auto supported = [](const core::Shell& shell) { return shell.angular_momentum <= 3; };
  if (!std::all_of(orbital_system.shells.begin(), orbital_system.shells.end(), supported) ||
      !std::all_of(auxiliary_system.shells.begin(), auxiliary_system.shells.end(), supported))
    throw std::invalid_argument("bounded DF derivative requires generated s/p/d/f coverage");
  const auto na = molecule::cartesian_ao_count(auxiliary_system);
  const auto metric = checked_product(na, na);
  const auto coordinates = checked_product(orbital_system.atoms.size(), std::size_t{3});
  // Three-center weights are pulled back per shell triple inside the worker loop
  // (charged via per_worker_staging below) rather than materialized as an
  // O(cart_nbf^2 * cart_naux) array, so only the actually allocated metric and
  // coordinate buffers are deducted here.
  auto remaining = maximum_bytes / sizeof(double);
  for (const auto elements : {metric, coordinates}) {
    if (elements > remaining)
      throw std::length_error("density-fitting derivative weights exceed memory budget");
    remaining -= elements;
  }
  // The canonical entry consumes generated derivatives directly. Preserve its
  // metric-first argument order; this compatibility overload is three-center-first.
  return contract_weighted_range_density_fitting_derivative_impl(
      orbital_system, auxiliary_system, metric_weights,
      ThreeCenterWeightSource{three_center_weights, {}, {}}, omega, remaining);
}

DensityFittingIntegralData transform_density_fitting_integrals(
    const DensityFittingIntegralData& cartesian, const core::System& orbital_system,
    const core::System& auxiliary_system) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  const std::size_t cartesian_nbf = molecule::cartesian_ao_count(orbital_system);
  const std::size_t cartesian_naux = molecule::cartesian_ao_count(auxiliary_system);
  const std::size_t ncoord = orbital_system.atoms.size() * 3;
  const std::size_t metric_size = cartesian_naux * cartesian_naux;
  const std::size_t tensor_size = cartesian_nbf * cartesian_nbf * cartesian_naux;
  // A fused consumer may omit both derivative tensors. Partial omission is
  // invalid because the two arrays describe the same physical coordinate set.
  const bool derivatives =
      !cartesian.metric_derivative.empty() || !cartesian.three_center_derivative.empty();
  if (cartesian.nbf != cartesian_nbf || cartesian.naux != cartesian_naux ||
      cartesian.ncoord != ncoord || cartesian.metric.size() != metric_size ||
      cartesian.three_center.size() != tensor_size ||
      (derivatives && (cartesian.metric_derivative.size() != ncoord * metric_size ||
                       cartesian.three_center_derivative.size() != ncoord * tensor_size))) {
    throw std::invalid_argument("Cartesian density-fitting tensor dimensions are inconsistent");
  }

  const std::vector<GlobalAoExpansion> target_orbital_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> target_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  if (target_orbital_aos.size() == cartesian_nbf && target_auxiliary_aos.size() == cartesian_naux) {
    return cartesian;
  }

  DensityFittingIntegralData transformed;
  transformed.nbf = target_orbital_aos.size();
  transformed.naux = target_auxiliary_aos.size();
  transformed.ncoord = ncoord;
  transformed.metric =
      transform_matrix(cartesian.metric.data(), cartesian_naux, target_auxiliary_aos);
  transformed.three_center =
      transform_three_center(cartesian.three_center.data(), cartesian_nbf, cartesian_naux,
                             target_orbital_aos, target_auxiliary_aos);
  if (!derivatives) return transformed;
  transformed.metric_derivative.reserve(ncoord * transformed.naux * transformed.naux);
  transformed.three_center_derivative.reserve(ncoord * transformed.nbf * transformed.nbf *
                                              transformed.naux);
  for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
    const std::vector<double> metric_derivative =
        transform_matrix(cartesian.metric_derivative.data() + coordinate * metric_size,
                         cartesian_naux, target_auxiliary_aos);
    const std::vector<double> three_center_derivative = transform_three_center(
        cartesian.three_center_derivative.data() + coordinate * tensor_size, cartesian_nbf,
        cartesian_naux, target_orbital_aos, target_auxiliary_aos);
    transformed.metric_derivative.insert(transformed.metric_derivative.end(),
                                         metric_derivative.begin(), metric_derivative.end());
    transformed.three_center_derivative.insert(transformed.three_center_derivative.end(),
                                               three_center_derivative.begin(),
                                               three_center_derivative.end());
  }
  return transformed;
}

namespace {

struct ShellTriple3cValScratch {
  std::array<HermiteVal, 3> h_ab;
  std::array<HermiteVal, 3> h_c;
  CoulombAuxVal aux;
  std::vector<double> g_val;
};

template <class FillRadialFn>
void accumulate_shell_triple_3c_val(
    const std::vector<AoView>& orbital_aos, const std::vector<AoView>& auxiliary_aos,
    const CartesianShellSpan& span_i, const CartesianShellSpan& span_j,
    const CartesianShellSpan& span_p, const std::array<double, 3>& center_i,
    const std::array<double, 3>& center_j, const std::array<double, 3>& center_p,
    const core::Shell& shell_i, const core::Shell& shell_j, const core::Shell& shell_p,
    std::size_t nbf, std::size_t naux, FillRadialFn&& fill_radial, ShellTriple3cValScratch& scratch,
    std::vector<double>& out_val) {
  const unsigned la = span_i.angular_momentum;
  const unsigned lb = span_j.angular_momentum;
  const unsigned lc = span_p.angular_momentum;
  const unsigned lab = la + lb;
  const unsigned max_ang = lab + lc;
  const unsigned dim_ab = lab + 1;
  const std::size_t g_stride =
      static_cast<std::size_t>(dim_ab) * static_cast<std::size_t>(dim_ab) * dim_ab;
  const bool same_shell = (span_i.shell_index == span_j.shell_index);
  if (scratch.g_val.size() < g_stride) scratch.g_val.resize(g_stride);

  std::array<double, 32> radial{};
  for (const core::Primitive& prim_i : shell_i.primitives) {
    for (const core::Primitive& prim_j : shell_j.primitives) {
      const double p_exp = prim_i.exponent + prim_j.exponent;
      const double inv_p = 1.0 / p_exp;
      const double px = (prim_i.exponent * center_i[0] + prim_j.exponent * center_j[0]) * inv_p;
      const double py = (prim_i.exponent * center_i[1] + prim_j.exponent * center_j[1]) * inv_p;
      const double pz = (prim_i.exponent * center_i[2] + prim_j.exponent * center_j[2]) * inv_p;
      scratch.h_ab[0].fill(la, lb, px, center_i[0], center_j[0], prim_i.exponent, prim_j.exponent);
      scratch.h_ab[1].fill(la, lb, py, center_i[1], center_j[1], prim_i.exponent, prim_j.exponent);
      scratch.h_ab[2].fill(la, lb, pz, center_i[2], center_j[2], prim_i.exponent, prim_j.exponent);
      const double cij = prim_i.coefficient * prim_j.coefficient;
      const double pcx = px - center_p[0];
      const double pcy = py - center_p[1];
      const double pcz = pz - center_p[2];
      const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

      for (const core::Primitive& prim_p : shell_p.primitives) {
        const double q_exp = prim_p.exponent;
        const double rho = p_exp * q_exp / (p_exp + q_exp);
        const double prefactor =
            2.0 * std::pow(std::numbers::pi, 2.5) / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
        const double prim_weight = prefactor * cij * prim_p.coefficient;
        if (prim_weight == 0.0) continue;
        scratch.h_c[0].fill(lc, 0, center_p[0], center_p[0], center_p[0], q_exp, 0.0);
        scratch.h_c[1].fill(lc, 0, center_p[1], center_p[1], center_p[1], q_exp, 0.0);
        scratch.h_c[2].fill(lc, 0, center_p[2], center_p[2], center_p[2], q_exp, 0.0);
        fill_radial(max_ang, rho, rho * pc2, radial.data());
        scratch.aux.fill(max_ang, rho, pcx, pcy, pcz, radial.data());

        for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
          const std::size_t p_idx = span_p.ao_begin + lp;
          const AoView& aux_ao = auxiliary_aos[p_idx];
          const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1], cz = aux_ao.angular[2];
          const double w_p = prim_weight * aux_ao.component_normalization;

          for (unsigned t = 0; t <= lab; ++t) {
            for (unsigned u = 0; u + t <= lab; ++u) {
              for (unsigned v = 0; v + u + t <= lab; ++v) {
                double acc = 0.0;
                for (unsigned tau = 0; tau <= cx; ++tau) {
                  const double ex = scratch.h_c[0].at(cx, 0, tau);
                  if (ex == 0.0) continue;
                  for (unsigned nu = 0; nu <= cy; ++nu) {
                    const double ey = ex * scratch.h_c[1].at(cy, 0, nu);
                    if (ey == 0.0) continue;
                    for (unsigned phi = 0; phi <= cz; ++phi) {
                      const double ez = scratch.h_c[2].at(cz, 0, phi);
                      if (ez == 0.0) continue;
                      const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                      acc += sign * ey * ez * scratch.aux.at(0, t + tau, u + nu, v + phi);
                    }
                  }
                }
                scratch.g_val[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] = acc;
              }
            }
          }
          for (std::size_t li = 0; li < span_i.ao_count; ++li) {
            const std::size_t i_idx = span_i.ao_begin + li;
            const AoView& ao_i = orbital_aos[i_idx];
            const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
            const double w_ip = w_p * ao_i.component_normalization;
            const std::size_t lj_start = same_shell ? li : 0;
            for (std::size_t lj = lj_start; lj < span_j.ao_count; ++lj) {
              const std::size_t j_idx = span_j.ao_begin + lj;
              const AoView& ao_j = orbital_aos[j_idx];
              const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
              double sum = 0.0;
              for (unsigned t = 0; t <= ax + bx; ++t) {
                const double ex = scratch.h_ab[0].at(ax, bx, t);
                if (ex == 0.0) continue;
                for (unsigned u = 0; u <= ay + by; ++u) {
                  const double ey = ex * scratch.h_ab[1].at(ay, by, u);
                  if (ey == 0.0) continue;
                  const double* g_row =
                      scratch.g_val.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                  for (unsigned v = 0; v <= az + bz; ++v) {
                    const double ez = scratch.h_ab[2].at(az, bz, v);
                    if (ez != 0.0) sum += ey * ez * g_row[v];
                  }
                }
              }
              const double contrib = w_ip * ao_j.component_normalization * sum;
              out_val[three_center_index(i_idx, j_idx, p_idx, nbf, naux)] += contrib;
              if (i_idx != j_idx) {
                out_val[three_center_index(j_idx, i_idx, p_idx, nbf, naux)] += contrib;
              }
            }
          }
        }
      }
    }
  }
}

// Pure-double Helgaker-Jorgensen-Olsen analytic nuclear derivative contraction for
// weighted 2-center (p|q) and 3-center (ab|c) DF integrals (exact to machine precision,
// zero Jet allocations, and O(L^3) inner loop hoisted outside prim_p).
template <class FillRadialFn>
std::vector<double> contract_weighted_df_deriv_helgaker(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights,
    FillRadialFn&& fill_radial) {
  const std::size_t ncoord = checked_product(orbital_system.atoms.size(), std::size_t{3});
  std::vector<double> result(ncoord, 0.0);
  if (metric_weights.empty() && three_center_weights.empty()) return result;

  const std::vector<GlobalAoExpansion> public_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
  const std::size_t cartesian_nbf = orbital_aos.size();
  const std::size_t cartesian_naux = auxiliary_aos.size();
  const auto aux_spans = group_cartesian_shells(auxiliary_system);

  // 1. Weighted 2-center metric derivative (p|q) via shell-pair parallelism.
  const bool has_metric_w =
      !metric_weights.empty() &&
      std::any_of(metric_weights.begin(), metric_weights.end(), [](double x) { return x != 0.0; });
  if (has_metric_w) {
    const std::vector<double> cart_mw =
        pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);
    std::vector<std::pair<std::size_t, std::size_t>> m_shell_pairs;
    for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
      for (std::size_t sq = sp; sq < aux_spans.size(); ++sq) {
        if (auxiliary_system.shells[sp].atom_index == auxiliary_system.shells[sq].atom_index) {
          continue;
        }
        bool nz = false;
        const auto& bp = aux_spans[sp];
        const auto& bq = aux_spans[sq];
        for (std::size_t lp = 0; lp < bp.ao_count && !nz; ++lp) {
          const std::size_t p = bp.ao_begin + lp;
          for (std::size_t lq = 0; lq < bq.ao_count; ++lq) {
            const std::size_t q = bq.ao_begin + lq;
            if (cart_mw[matrix_index(p, q, cartesian_naux)] +
                    cart_mw[matrix_index(q, p, cartesian_naux)] !=
                0.0) {
              nz = true;
              break;
            }
          }
        }
        if (nz) m_shell_pairs.emplace_back(sp, sq);
      }
    }
    const unsigned nthreads = df_host_worker_count(m_shell_pairs.size());
    std::vector<std::vector<double>> partials(nthreads, std::vector<double>(ncoord, 0.0));
    run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      HermiteVal hp, hq;
      CoulombAuxVal aux;
      std::array<double, 32> radial{};
      for (std::size_t idx = tid; idx < m_shell_pairs.size(); idx += active) {
        const auto [sp, sq] = m_shell_pairs[idx];
        const auto& span_p = aux_spans[sp];
        const auto& span_q = aux_spans[sq];
        const core::Shell& shell_p = auxiliary_system.shells[sp];
        const core::Shell& shell_q = auxiliary_system.shells[sq];
        const std::size_t atom_a = shell_p.atom_index;
        const std::size_t atom_b = shell_q.atom_index;
        const auto& ca = auxiliary_system.atoms[atom_a].position;
        const auto& cb = auxiliary_system.atoms[atom_b].position;
        const double abx = ca[0] - cb[0], aby = ca[1] - cb[1], abz = ca[2] - cb[2];
        const double ab2 = abx * abx + aby * aby + abz * abz;
        const unsigned lp_ang = span_p.angular_momentum;
        const unsigned lq_ang = span_q.angular_momentum;
        const unsigned max_ang = lp_ang + 1 + lq_ang;
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (const core::Primitive& prim_p : shell_p.primitives) {
          const double ap = prim_p.exponent;
          hp.fill(lp_ang + 1, 0, 0.0, 0.0, 0.0, ap, 0.0);
          for (const core::Primitive& prim_q : shell_q.primitives) {
            const double aq = prim_q.exponent;
            hq.fill(lq_ang, 0, 0.0, 0.0, 0.0, aq, 0.0);
            const double rho = ap * aq / (ap + aq);
            const double pref = 2.0 * std::pow(std::numbers::pi, 2.5) /
                                (ap * aq * std::sqrt(ap + aq)) * prim_p.coefficient *
                                prim_q.coefficient;
            if (pref == 0.0) continue;
            fill_radial(max_ang, rho, rho * ab2, radial.data());
            aux.fill(max_ang, rho, abx, aby, abz, radial.data());
            for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
              const std::size_t p = span_p.ao_begin + lp;
              const AoView& ao_p = auxiliary_aos[p];
              const unsigned px = ao_p.angular[0], py = ao_p.angular[1], pz = ao_p.angular[2];
              for (std::size_t lq = 0; lq < span_q.ao_count; ++lq) {
                const std::size_t q = span_q.ao_begin + lq;
                const double ext = cart_mw[matrix_index(p, q, cartesian_naux)] +
                                   cart_mw[matrix_index(q, p, cartesian_naux)];
                if (ext == 0.0) continue;
                const AoView& ao_q = auxiliary_aos[q];
                const unsigned qx = ao_q.angular[0], qy = ao_q.angular[1], qz = ao_q.angular[2];
                const double w =
                    ext * pref * ao_p.component_normalization * ao_q.component_normalization;
                double dx = 0.0, dy = 0.0, dz = 0.0;
                for (unsigned t = 0; t <= px + 1; ++t) {
                  const double ex0 = (t <= px) ? hp.at(px, 0, t) : 0.0;
                  const double dex =
                      2.0 * ap * hp.at(px + 1, 0, t) -
                      ((px > 0 && t < px) ? static_cast<double>(px) * hp.at(px - 1, 0, t) : 0.0);
                  if (ex0 == 0.0 && dex == 0.0) continue;
                  for (unsigned u = 0; u <= py + 1; ++u) {
                    const double ey0 = (u <= py) ? hp.at(py, 0, u) : 0.0;
                    const double dey =
                        2.0 * ap * hp.at(py + 1, 0, u) -
                        ((py > 0 && u < py) ? static_cast<double>(py) * hp.at(py - 1, 0, u) : 0.0);
                    if (ey0 == 0.0 && dey == 0.0) continue;
                    for (unsigned v = 0; v <= pz + 1; ++v) {
                      const double ez0 = (v <= pz) ? hp.at(pz, 0, v) : 0.0;
                      const double dez =
                          2.0 * ap * hp.at(pz + 1, 0, v) -
                          ((pz > 0 && v < pz) ? static_cast<double>(pz) * hp.at(pz - 1, 0, v)
                                              : 0.0);
                      const double cx_v = dex * ey0 * ez0;
                      const double cy_v = ex0 * dey * ez0;
                      const double cz_v = ex0 * ey0 * dez;
                      if (cx_v == 0.0 && cy_v == 0.0 && cz_v == 0.0) continue;
                      double gsum = 0.0;
                      for (unsigned tau = 0; tau <= qx; ++tau) {
                        const double fx = hq.at(qx, 0, tau);
                        if (fx == 0.0) continue;
                        for (unsigned nu = 0; nu <= qy; ++nu) {
                          const double fxy = fx * hq.at(qy, 0, nu);
                          if (fxy == 0.0) continue;
                          for (unsigned phi = 0; phi <= qz; ++phi) {
                            const double fz = hq.at(qz, 0, phi);
                            if (fz == 0.0) continue;
                            const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                            gsum += sign * fxy * fz * aux.at(0, t + tau, u + nu, v + phi);
                          }
                        }
                      }
                      dx += cx_v * gsum;
                      dy += cy_v * gsum;
                      dz += cz_v * gsum;
                    }
                  }
                }
                gx += w * dx;
                gy += w * dy;
                gz += w * dz;
              }
            }
          }
        }
        local[3 * atom_a + 0] += gx;
        local[3 * atom_a + 1] += gy;
        local[3 * atom_a + 2] += gz;
        local[3 * atom_b + 0] -= gx;
        local[3 * atom_b + 1] -= gy;
        local[3 * atom_b + 2] -= gz;
      }
    });
    for (const auto& part : partials) {
      for (std::size_t c = 0; c < ncoord; ++c) result[c] += part[c];
    }
  }

  // 2. Weighted 3-center derivative (ab|c) with precontracted Helgaker Hermite weights.
  const bool has_3c_w = !three_center_weights.empty() &&
                        std::any_of(three_center_weights.begin(), three_center_weights.end(),
                                    [](double x) { return x != 0.0; });
  if (has_3c_w) {
    const std::vector<double> cart_3cw = pullback_three_center_weights(
        three_center_weights, cartesian_nbf, cartesian_naux, public_aos, public_auxiliary_aos);
    const auto orb_spans = group_cartesian_shells(orbital_system);
    std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
    shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
    }
    const unsigned nthreads = df_host_worker_count(shell_pairs.size());
    std::vector<std::vector<double>> partials(nthreads, std::vector<double>(ncoord, 0.0));
    run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      std::array<HermiteVal, 3> h_ab;
      HermiteVal h_c;
      CoulombAuxVal aux;
      // 6 precontracted Hermite derivative weight arrays [6][span_p.ao_count * g_stride]
      std::vector<double> d_weights;
      std::vector<std::uint8_t> lp_nonzero;
      std::array<double, 32> radial{};

      for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
        const auto [si, sj] = shell_pairs[idx];
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const core::Shell& shell_i = orbital_system.shells[si];
        const core::Shell& shell_j = orbital_system.shells[sj];
        const std::size_t atom_a = shell_i.atom_index;
        const std::size_t atom_b = shell_j.atom_index;
        const auto& ca = orbital_system.atoms[atom_a].position;
        const auto& cb = orbital_system.atoms[atom_b].position;
        const unsigned la = span_i.angular_momentum;
        const unsigned lb = span_j.angular_momentum;
        const unsigned lab1 = la + lb + 1;
        const unsigned dim_ab1 = lab1 + 1;
        const std::size_t g_stride =
            static_cast<std::size_t>(dim_ab1) * static_cast<std::size_t>(dim_ab1) * dim_ab1;
        const bool same_shell = (si == sj);

        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const auto& span_p = aux_spans[sp];
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const std::size_t atom_c = shell_p.atom_index;
          if (atom_a == atom_b && atom_b == atom_c) continue;

          lp_nonzero.assign(span_p.ao_count, 0);
          bool any_nz = false;
          for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
            const std::size_t p = span_p.ao_begin + lp;
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i = span_i.ao_begin + li;
              for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                const std::size_t j = span_j.ao_begin + lj;
                const double ext =
                    (i == j)
                        ? cart_3cw[three_center_index(i, j, p, cartesian_nbf, cartesian_naux)]
                        : (cart_3cw[three_center_index(i, j, p, cartesian_nbf, cartesian_naux)] +
                           cart_3cw[three_center_index(j, i, p, cartesian_nbf, cartesian_naux)]);
                if (ext != 0.0) {
                  lp_nonzero[lp] = 1;
                  any_nz = true;
                  break;
                }
              }
              if (lp_nonzero[lp]) break;
            }
          }
          if (!any_nz) continue;

          const auto& cc = auxiliary_system.atoms[atom_c].position;
          const unsigned lc = span_p.angular_momentum;
          const unsigned max_ang = lab1 + lc;
          const std::size_t dw_stride = span_p.ao_count * g_stride;
          if (d_weights.size() < 6 * dw_stride) d_weights.resize(6 * dw_stride);

          double ga[3] = {0.0, 0.0, 0.0};
          double gb[3] = {0.0, 0.0, 0.0};

          for (const core::Primitive& prim_i : shell_i.primitives) {
            const double ai = prim_i.exponent;
            for (const core::Primitive& prim_j : shell_j.primitives) {
              const double aj = prim_j.exponent;
              const double p_exp = ai + aj;
              const double inv_p = 1.0 / p_exp;
              const double px = (ai * ca[0] + aj * cb[0]) * inv_p;
              const double py = (ai * ca[1] + aj * cb[1]) * inv_p;
              const double pz = (ai * ca[2] + aj * cb[2]) * inv_p;
              h_ab[0].fill(la + 1, lb + 1, px, ca[0], cb[0], ai, aj);
              h_ab[1].fill(la + 1, lb + 1, py, ca[1], cb[1], ai, aj);
              h_ab[2].fill(la + 1, lb + 1, pz, ca[2], cb[2], ai, aj);
              const double cij = prim_i.coefficient * prim_j.coefficient;
              if (cij == 0.0) continue;

              // Precontract the 6 Helgaker Hermite derivative tables ONCE outside prim_p.
              std::fill_n(d_weights.data(), 6 * dw_stride, 0.0);
              for (std::size_t li = 0; li < span_i.ao_count; ++li) {
                const std::size_t i = span_i.ao_begin + li;
                const AoView& ao_i = orbital_aos[i];
                const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
                for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                  const std::size_t j = span_j.ao_begin + lj;
                  const AoView& ao_j = orbital_aos[j];
                  const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                  const double w_ij =
                      cij * ao_i.component_normalization * ao_j.component_normalization;
                  bool pair_nz = false;
                  for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                    if (!lp_nonzero[lp]) continue;
                    const std::size_t p = span_p.ao_begin + lp;
                    const double ext =
                        (i == j)
                            ? cart_3cw[three_center_index(i, j, p, cartesian_nbf, cartesian_naux)]
                            : (cart_3cw[three_center_index(i, j, p, cartesian_nbf,
                                                           cartesian_naux)] +
                               cart_3cw[three_center_index(j, i, p, cartesian_nbf,
                                                           cartesian_naux)]);
                    if (ext != 0.0) {
                      pair_nz = true;
                      break;
                    }
                  }
                  if (!pair_nz) continue;

                  // Precompute 1D value & Helgaker derivatives for this (li, lj) pair.
                  double ex0[24], dex_a[24], dex_b[24];
                  double ey0[24], dey_a[24], dey_b[24];
                  double ez0[24], dez_a[24], dez_b[24];
                  const unsigned tx_m = ax + bx + 1;
                  const unsigned ty_m = ay + by + 1;
                  const unsigned tz_m = az + bz + 1;
                  for (unsigned t = 0; t <= tx_m; ++t) {
                    ex0[t] = (t <= ax + bx) ? h_ab[0].at(ax, bx, t) : 0.0;
                    dex_a[t] = 2.0 * ai * h_ab[0].at(ax + 1, bx, t) -
                               ((ax > 0 && t < ax + bx)
                                    ? static_cast<double>(ax) * h_ab[0].at(ax - 1, bx, t)
                                    : 0.0);
                    dex_b[t] = 2.0 * aj * h_ab[0].at(ax, bx + 1, t) -
                               ((bx > 0 && t < ax + bx)
                                    ? static_cast<double>(bx) * h_ab[0].at(ax, bx - 1, t)
                                    : 0.0);
                  }
                  for (unsigned u = 0; u <= ty_m; ++u) {
                    ey0[u] = (u <= ay + by) ? h_ab[1].at(ay, by, u) : 0.0;
                    dey_a[u] = 2.0 * ai * h_ab[1].at(ay + 1, by, u) -
                               ((ay > 0 && u < ay + by)
                                    ? static_cast<double>(ay) * h_ab[1].at(ay - 1, by, u)
                                    : 0.0);
                    dey_b[u] = 2.0 * aj * h_ab[1].at(ay, by + 1, u) -
                               ((by > 0 && u < ay + by)
                                    ? static_cast<double>(by) * h_ab[1].at(ay, by - 1, u)
                                    : 0.0);
                  }
                  for (unsigned v = 0; v <= tz_m; ++v) {
                    ez0[v] = (v <= az + bz) ? h_ab[2].at(az, bz, v) : 0.0;
                    dez_a[v] = 2.0 * ai * h_ab[2].at(az + 1, bz, v) -
                               ((az > 0 && v < az + bz)
                                    ? static_cast<double>(az) * h_ab[2].at(az - 1, bz, v)
                                    : 0.0);
                    dez_b[v] = 2.0 * aj * h_ab[2].at(az, bz + 1, v) -
                               ((bz > 0 && v < az + bz)
                                    ? static_cast<double>(bz) * h_ab[2].at(az, bz - 1, v)
                                    : 0.0);
                  }

                  for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                    if (!lp_nonzero[lp]) continue;
                    const std::size_t p = span_p.ao_begin + lp;
                    const double ext =
                        (i == j)
                            ? cart_3cw[three_center_index(i, j, p, cartesian_nbf, cartesian_naux)]
                            : (cart_3cw[three_center_index(i, j, p, cartesian_nbf,
                                                           cartesian_naux)] +
                               cart_3cw[three_center_index(j, i, p, cartesian_nbf,
                                                           cartesian_naux)]);
                    if (ext == 0.0) continue;
                    const double w_tot = ext * w_ij * auxiliary_aos[p].component_normalization;
                    const std::size_t base_lp = lp * g_stride;
                    double* d0 = d_weights.data() + 0 * dw_stride + base_lp;
                    double* d1 = d_weights.data() + 1 * dw_stride + base_lp;
                    double* d2 = d_weights.data() + 2 * dw_stride + base_lp;
                    double* d3 = d_weights.data() + 3 * dw_stride + base_lp;
                    double* d4 = d_weights.data() + 4 * dw_stride + base_lp;
                    double* d5 = d_weights.data() + 5 * dw_stride + base_lp;

                    for (unsigned t = 0; t <= tx_m; ++t) {
                      for (unsigned u = 0; u <= ty_m && t + u <= lab1; ++u) {
                        const std::size_t tu =
                            (static_cast<std::size_t>(t) * dim_ab1 + u) * dim_ab1;
                        const double w_dxa_y0 = w_tot * dex_a[t] * ey0[u];
                        const double w_dxb_y0 = w_tot * dex_b[t] * ey0[u];
                        const double w_x0_dya = w_tot * ex0[t] * dey_a[u];
                        const double w_x0_dyb = w_tot * ex0[t] * dey_b[u];
                        const double w_x0_y0 = w_tot * ex0[t] * ey0[u];
                        const unsigned v_lim = std::min(tz_m, lab1 - t - u);
                        for (unsigned v = 0; v <= v_lim; ++v) {
                          const std::size_t gi = tu + v;
                          d0[gi] += w_dxa_y0 * ez0[v];
                          d1[gi] += w_x0_dya * ez0[v];
                          d2[gi] += w_x0_y0 * dez_a[v];
                          d3[gi] += w_dxb_y0 * ez0[v];
                          d4[gi] += w_x0_dyb * ez0[v];
                          d5[gi] += w_x0_y0 * dez_b[v];
                        }
                      }
                    }
                  }
                }
              }

              const double pcx = px - cc[0], pcy = py - cc[1], pcz = pz - cc[2];
              const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
              for (const core::Primitive& prim_p : shell_p.primitives) {
                const double q_exp = prim_p.exponent;
                const double rho = p_exp * q_exp / (p_exp + q_exp);
                const double pref_p = 2.0 * std::pow(std::numbers::pi, 2.5) /
                                      (p_exp * q_exp * std::sqrt(p_exp + q_exp)) *
                                      prim_p.coefficient;
                if (pref_p == 0.0) continue;
                h_c.fill(lc, 0, 0.0, 0.0, 0.0, q_exp, 0.0);
                fill_radial(max_ang, rho, rho * pc2, radial.data());
                aux.fill(max_ang, rho, pcx, pcy, pcz, radial.data());

                for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                  if (!lp_nonzero[lp]) continue;
                  const AoView& aux_ao = auxiliary_aos[span_p.ao_begin + lp];
                  const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1],
                                 cz = aux_ao.angular[2];
                  const std::size_t base_lp = lp * g_stride;
                  const double* d0 = d_weights.data() + 0 * dw_stride + base_lp;
                  const double* d1 = d_weights.data() + 1 * dw_stride + base_lp;
                  const double* d2 = d_weights.data() + 2 * dw_stride + base_lp;
                  const double* d3 = d_weights.data() + 3 * dw_stride + base_lp;
                  const double* d4 = d_weights.data() + 4 * dw_stride + base_lp;
                  const double* d5 = d_weights.data() + 5 * dw_stride + base_lp;
                  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
                  for (unsigned t = 0; t <= lab1; ++t) {
                    for (unsigned u = 0; u + t <= lab1; ++u) {
                      const std::size_t tu = (static_cast<std::size_t>(t) * dim_ab1 + u) * dim_ab1;
                      for (unsigned v = 0; v + u + t <= lab1; ++v) {
                        const std::size_t gi = tu + v;
                        if (d0[gi] == 0.0 && d1[gi] == 0.0 && d2[gi] == 0.0 && d3[gi] == 0.0 &&
                            d4[gi] == 0.0 && d5[gi] == 0.0) {
                          continue;
                        }
                        double g = 0.0;
                        for (unsigned tau = 0; tau <= cx; ++tau) {
                          const double ex = h_c.at(cx, 0, tau);
                          if (ex == 0.0) continue;
                          for (unsigned nu = 0; nu <= cy; ++nu) {
                            const double ey = ex * h_c.at(cy, 0, nu);
                            if (ey == 0.0) continue;
                            for (unsigned phi = 0; phi <= cz; ++phi) {
                              const double ez = h_c.at(cz, 0, phi);
                              if (ez == 0.0) continue;
                              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                              g += sign * ey * ez * aux.at(0, t + tau, u + nu, v + phi);
                            }
                          }
                        }
                        s0 += d0[gi] * g;
                        s1 += d1[gi] * g;
                        s2 += d2[gi] * g;
                        s3 += d3[gi] * g;
                        s4 += d4[gi] * g;
                        s5 += d5[gi] * g;
                      }
                    }
                  }
                  ga[0] += pref_p * s0;
                  ga[1] += pref_p * s1;
                  ga[2] += pref_p * s2;
                  gb[0] += pref_p * s3;
                  gb[1] += pref_p * s4;
                  gb[2] += pref_p * s5;
                }
              }
            }
          }
          for (std::size_t axis = 0; axis < 3; ++axis) {
            local[3 * atom_a + axis] += ga[axis];
            local[3 * atom_b + axis] += gb[axis];
            local[3 * atom_c + axis] -= (ga[axis] + gb[axis]);
          }
        }
      }
    });
    for (const auto& part : partials) {
      for (std::size_t c = 0; c < ncoord; ++c) result[c] += part[c];
    }
  }
  return result;
}

}  // namespace

DensityFittingIntegralData build_f12_density_fitting_integrals(
    const core::System& orbital_system, const core::System& auxiliary_system, GeminalProduct op,
    const FittedSlater& left, const FittedSlater& right, bool include_derivatives) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);

  DensityFittingIntegralData cartesian;
  cartesian.nbf = molecule::cartesian_ao_count(orbital_system);
  cartesian.naux = molecule::cartesian_ao_count(auxiliary_system);
  const std::size_t jet_ncoord = include_derivatives ? orbital_system.atoms.size() * 3 : 0;
  cartesian.ncoord = orbital_system.atoms.size() * 3;
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);

  std::vector<Vec3> atom_coordinates;
  atom_coordinates.reserve(orbital_system.atoms.size());
  for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
    Vec3 position;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double coordinate = orbital_system.atoms[atom].position[axis];
      position[axis] = include_derivatives ? Jet::variable(coordinate, jet_ncoord, atom * 3 + axis)
                                           : Jet(coordinate, 0);
    }
    atom_coordinates.push_back(std::move(position));
  }

  const molecule::CartesianComponent zero_angular{0, 0, 0};
  const std::size_t metric_size = cartesian.naux * cartesian.naux;
  cartesian.metric.assign(metric_size, 0.0);
  if (jet_ncoord > 0) {
    cartesian.metric_derivative.assign(jet_ncoord * metric_size, 0.0);
  }
  std::vector<std::pair<std::size_t, std::size_t>> metric_pairs;
  metric_pairs.reserve(cartesian.naux * (cartesian.naux + 1) / 2);
  for (std::size_t p = 0; p < cartesian.naux; ++p) {
    for (std::size_t q = p; q < cartesian.naux; ++q) metric_pairs.emplace_back(p, q);
  }
  run_df_host_parallel(metric_pairs.size(), [&](unsigned tid, unsigned active) {
    for (std::size_t idx = tid; idx < metric_pairs.size(); idx += active) {
      const auto [p, q] = metric_pairs[idx];
      const AoView& first_auxiliary = auxiliary_aos[p];
      const Vec3& first_center = atom_coordinates[first_auxiliary.shell->atom_index];
      const AoView& second_auxiliary = auxiliary_aos[q];
      const Vec3& second_center = atom_coordinates[second_auxiliary.shell->atom_index];
      Jet value(0.0, jet_ncoord);
      const double component_factor =
          first_auxiliary.component_normalization * second_auxiliary.component_normalization;
      for (const core::Primitive& first_primitive : first_auxiliary.shell->primitives) {
        for (const core::Primitive& second_primitive : second_auxiliary.shell->primitives) {
          const double weight =
              component_factor * first_primitive.coefficient * second_primitive.coefficient;
          value =
              value + weight * primitive_f12_eri_cartesian(
                                   first_primitive.exponent, first_center, first_auxiliary.angular,
                                   0.0, first_center, zero_angular, second_primitive.exponent,
                                   second_center, second_auxiliary.angular, 0.0, second_center,
                                   zero_angular, op, left, right);
        }
      }
      const std::size_t pq = matrix_index(p, q, cartesian.naux);
      cartesian.metric[pq] = value.value;
      for (std::size_t c = 0; c < jet_ncoord; ++c) {
        cartesian.metric_derivative[c * metric_size + pq] = value.derivative[c];
      }
      if (q != p) {
        const std::size_t qp = matrix_index(q, p, cartesian.naux);
        cartesian.metric[qp] = value.value;
        for (std::size_t c = 0; c < jet_ncoord; ++c) {
          cartesian.metric_derivative[c * metric_size + qp] = value.derivative[c];
        }
      }
    }
  });

  const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
  cartesian.three_center.assign(tensor_size, 0.0);
  if (jet_ncoord > 0) {
    cartesian.three_center_derivative.assign(jet_ncoord * tensor_size, 0.0);
  }
  const auto orb_spans = group_cartesian_shells(orbital_system);
  const auto aux_spans = group_cartesian_shells(auxiliary_system);
  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
  for (std::size_t si = 0; si < orb_spans.size(); ++si) {
    for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
  }
  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    ShellTriple3cValScratch val_scratch;
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const auto [si, sj] = shell_pairs[idx];
      const auto& span_i = orb_spans[si];
      const auto& span_j = orb_spans[sj];
      const core::Shell& shell_i = orbital_system.shells[si];
      const core::Shell& shell_j = orbital_system.shells[sj];
      if (jet_ncoord == 0) {
        const auto& ci = orbital_system.atoms[shell_i.atom_index].position;
        const auto& cj = orbital_system.atoms[shell_j.atom_index].position;
        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const auto& cp = auxiliary_system.atoms[shell_p.atom_index].position;
          accumulate_shell_triple_3c_val(
              orbital_aos, auxiliary_aos, span_i, span_j, aux_spans[sp], ci, cj, cp, shell_i,
              shell_j, shell_p, cartesian.nbf, cartesian.naux,
              [&](unsigned max_ang, double rho, double t_arg, double* rad_out) {
                if (!fitted_geminal_moments<24>(max_ang, t_arg, rho, op, left, right, rad_out)) {
                  throw std::runtime_error(
                      "failed to evaluate fitted Slater geminal radial moments");
                }
              },
              val_scratch, cartesian.three_center);
        }
      } else {
        const Vec3& center_i = atom_coordinates[shell_i.atom_index];
        const Vec3& center_j = atom_coordinates[shell_j.atom_index];
        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const Vec3& center_p = atom_coordinates[shell_p.atom_index];
          accumulate_shell_triple_3c(
              orbital_aos, auxiliary_aos, span_i, span_j, aux_spans[sp], center_i, center_j,
              center_p, shell_i, shell_j, shell_p, cartesian.nbf, cartesian.naux, jet_ncoord,
              [&](unsigned max_ang, double rho, const Vec3& prod_p, const Vec3& cen_p) {
                return fill_f12_geminal(max_ang, rho, prod_p, cen_p, op, left, right);
              },
              cartesian.three_center, cartesian.three_center_derivative);
        }
      }
    }
  });

  auto result = transform_density_fitting_integrals(cartesian, orbital_system, auxiliary_system);
  result.ncoord = jet_ncoord;
  return result;
}

std::vector<double> contract_weighted_f12_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system, GeminalProduct op,
    const FittedSlater& left, const FittedSlater& right, std::span<const double> metric_weights,
    std::span<const double> three_center_weights) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  const std::size_t public_nbf = molecule::ao_count(orbital_system);
  const std::size_t public_naux = molecule::ao_count(auxiliary_system);
  const std::size_t public_matrix = checked_product(public_nbf, public_nbf);
  const std::size_t metric_size = checked_product(public_naux, public_naux);
  const std::size_t three_center_size = checked_product(public_matrix, public_naux);
  if ((!metric_weights.empty() && metric_weights.size() != metric_size) ||
      (!three_center_weights.empty() && three_center_weights.size() != three_center_size)) {
    throw std::invalid_argument("weighted F12 DF derivative dimensions are inconsistent");
  }
  const auto finite = [](double value) { return std::isfinite(value); };
  if (!std::all_of(metric_weights.begin(), metric_weights.end(), finite) ||
      !std::all_of(three_center_weights.begin(), three_center_weights.end(), finite)) {
    throw std::invalid_argument("weighted F12 DF derivative requires finite weights");
  }

  return contract_weighted_df_deriv_helgaker(
      orbital_system, auxiliary_system, metric_weights, three_center_weights,
      [&](unsigned max_ang, double rho, double t_arg, double* rad_out) {
        if (max_ang > 24 ||
            !fitted_geminal_moments<24>(max_ang, t_arg, rho, op, left, right, rad_out)) {
          throw std::runtime_error("failed to evaluate fitted Slater geminal radial moments");
        }
      });
}

#ifdef __EMSCRIPTEN__
ScreenedDfPairList collect_screened_df_pairs(const StreamedCoulombDfData& state,
                                             double pair_tolerance) {
  ScreenedDfPairList out;
  if (state.nbf == 0 || state.nbf > 65535 || state.naux == 0) return out;
  const auto orb_pb = build_shell_pullbacks(state.orbital_system);
  const std::size_t nsh = orb_pb.size();
  const double max_aux = state.max_auxiliary_shell_bound;
  const double tol = std::max(0.0, pair_tolerance);

  std::size_t pidx = 0;
  std::size_t offset = 0;
  for (std::size_t si = 0; si < nsh; ++si) {
    const auto& pb_i = orb_pb[si];
    for (std::size_t sj = si; sj < nsh; ++sj, ++pidx) {
      if (pidx >= state.orbital_pair_bounds.size()) continue;
      if (state.orbital_pair_bounds[pidx] * max_aux < tol) continue;
      const auto& pb_j = orb_pb[sj];
      const bool same_shell = (si == sj);
      const std::size_t count = same_shell ? (pb_i.pub_count * (pb_i.pub_count + 1)) / 2
                                           : (pb_i.pub_count * pb_j.pub_count);
      out.shell_pairs.push_back({si, sj, pidx, offset, count});
      for (std::size_t pi = 0; pi < pb_i.pub_count; ++pi) {
        const std::uint32_t mu = static_cast<std::uint32_t>(pb_i.pub_begin + pi);
        for (std::size_t pj = same_shell ? pi : 0; pj < pb_j.pub_count; ++pj) {
          const std::uint32_t nu = static_cast<std::uint32_t>(pb_j.pub_begin + pj);
          const std::uint32_t lo = std::min(mu, nu);
          const std::uint32_t hi = std::max(mu, nu);
          out.packed_ao_pairs.push_back((lo << 16) | hi);
        }
      }
      offset += count;
    }
  }
  return out;
}

bool stream_screened_df_three_center_ds(const StreamedCoulombDfData& state,
                                        const ScreenedDfPairList& pairs,
                                        std::size_t max_chunk_floats, ScreenedDfChunkSink sink,
                                        void* sink_ctx, double triple_tolerance) {
  if (!sink || pairs.packed_ao_pairs.empty() || state.naux == 0) return false;
  const std::size_t naux = state.naux;
  const std::size_t max_chunk_pairs = max_chunk_floats / (2 * naux);
  if (max_chunk_pairs == 0) return false;

  const std::vector<AoView> orbital_aos = expand_cartesian_aos(state.orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(state.auxiliary_system);
  const auto orb_spans = group_cartesian_shells(state.orbital_system);
  const auto aux_spans = group_cartesian_shells(state.auxiliary_system);
  const auto orb_pb = build_shell_pullbacks(state.orbital_system);
  const auto aux_pb = build_shell_pullbacks(state.auxiliary_system);
  const auto aux_hermite = precompute_aux_shell_hermite(state.auxiliary_system);
  const bool has_orb_prim_bounds =
      state.orbital_pair_prim_offsets.size() == state.orbital_pair_bounds.size() + 1 &&
      state.orbital_primitive_pair_bounds.size() == state.orbital_pair_prim_offsets.back();
  const bool has_aux_prim_bounds =
      state.auxiliary_shell_prim_offsets.size() == aux_spans.size() + 1 &&
      state.auxiliary_primitive_bounds.size() == state.auxiliary_shell_prim_offsets.back();

  // Group auxiliary shells by atom so every orbital primitive pair shares a single
  // fill_point_coulomb_scalar() evaluation across all well-separated shells on that atom.
  struct AtomAuxShell {
    std::size_t sp{};
    std::size_t cart_offset{};
    std::size_t cp{};
    unsigned lc{};
    double shell_bound{};
    double max_q_exp{};
  };
  struct AtomAuxGroup {
    std::array<double, 3> pos{};
    unsigned max_lc{};
    std::size_t total_cart_ao{};
    double max_bound{};
    double max_q_exp{};
    std::vector<AtomAuxShell> shells;
  };
  const std::size_t natoms = state.orbital_system.atoms.size();
  std::vector<AtomAuxGroup> aux_atoms(natoms);
  for (std::size_t a = 0; a < natoms; ++a) {
    aux_atoms[a].pos = state.orbital_system.atoms[a].position;
  }
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const core::Shell& shell_p = state.auxiliary_system.shells[sp];
    auto& ag = aux_atoms[shell_p.atom_index];
    const unsigned lc = aux_spans[sp].angular_momentum;
    const std::size_t cp = aux_spans[sp].ao_count;
    double max_q = 0.0;
    for (const auto& prim : shell_p.primitives) max_q = std::max(max_q, prim.exponent);
    const double sb =
        sp < state.auxiliary_shell_bounds.size() ? state.auxiliary_shell_bounds[sp] : 1.0;
    ag.shells.push_back({sp, ag.total_cart_ao, cp, lc, sb, max_q});
    ag.total_cart_ao += cp;
    ag.max_lc = std::max(ag.max_lc, lc);
    ag.max_bound = std::max(ag.max_bound, sb);
    ag.max_q_exp = std::max(ag.max_q_exp, max_q);
  }
  std::vector<std::size_t> active_atoms;
  active_atoms.reserve(natoms);
  for (std::size_t a = 0; a < natoms; ++a) {
    if (!aux_atoms[a].shells.empty() && aux_atoms[a].max_bound > 0.0) active_atoms.push_back(a);
  }

  // Partition shell pairs into streaming chunks whose total AO pairs <= max_chunk_pairs.
  struct ChunkRange {
    std::size_t sp_begin{};
    std::size_t sp_end{};
    std::size_t pair_offset{};
    std::size_t pair_count{};
  };
  std::vector<ChunkRange> chunks;
  {
    std::size_t sp_idx = 0;
    while (sp_idx < pairs.shell_pairs.size()) {
      const std::size_t beg = sp_idx;
      const std::size_t p_off = pairs.shell_pairs[beg].pair_offset;
      std::size_t p_cnt = 0;
      while (sp_idx < pairs.shell_pairs.size()) {
        const std::size_t next_cnt = pairs.shell_pairs[sp_idx].pair_count;
        if (p_cnt > 0 && p_cnt + next_cnt > max_chunk_pairs) break;
        if (next_cnt > max_chunk_pairs) return false;
        p_cnt += next_cnt;
        ++sp_idx;
      }
      chunks.push_back({beg, sp_idx, p_off, p_cnt});
    }
  }

  struct PrimPairVal {
    double p_exp{};
    double p_scale{};
    double cij{};
    double q_prim{};
    std::array<double, 3> center{};
    std::array<ScalarHermite, 3> h;
  };

  constexpr double kPointCoulombT = 36.0;
  std::vector<float> chunk_buf;

  for (const auto& ch : chunks) {
    chunk_buf.assign(ch.pair_count * naux * 2, 0.0f);
    const std::size_t chunk_sp_count = ch.sp_end - ch.sp_begin;
    const unsigned nthreads = df_host_worker_count(chunk_sp_count);
    std::atomic<std::size_t> next_sp{0};

    run_df_host_parallel_workers(nthreads, [&](unsigned /*tid*/, unsigned /*active*/) {
      std::vector<PrimPairVal> pp_list;
      std::vector<double> r_pt_cur, r_pt_prev, r_cur, r_prev, g_val, blk_atom, t1, t2, blk_pub;
      constexpr std::size_t kStep = 4;
      for (;;) {
        const std::size_t loc_beg = next_sp.fetch_add(kStep, std::memory_order_relaxed);
        if (loc_beg >= chunk_sp_count) break;
        const std::size_t loc_end = std::min(loc_beg + kStep, chunk_sp_count);
        for (std::size_t loc = loc_beg; loc < loc_end; ++loc) {
          const auto& entry_sp = pairs.shell_pairs[ch.sp_begin + loc];
          const std::size_t si = entry_sp.si;
          const std::size_t sj = entry_sp.sj;
          const std::size_t pidx = entry_sp.pair_idx;
          const double q_ab = state.orbital_pair_bounds[pidx];
          const auto& span_i = orb_spans[si];
          const auto& span_j = orb_spans[sj];
          const auto& pb_i = orb_pb[si];
          const auto& pb_j = orb_pb[sj];
          const core::Shell& shell_i = state.orbital_system.shells[si];
          const core::Shell& shell_j = state.orbital_system.shells[sj];
          const auto& pos_a = state.orbital_system.atoms[shell_i.atom_index].position;
          const auto& pos_b = state.orbital_system.atoms[shell_j.atom_index].position;
          const double rab2 = (pos_a[0] - pos_b[0]) * (pos_a[0] - pos_b[0]) +
                              (pos_a[1] - pos_b[1]) * (pos_a[1] - pos_b[1]) +
                              (pos_a[2] - pos_b[2]) * (pos_a[2] - pos_b[2]);
          const unsigned la = span_i.angular_momentum;
          const unsigned lb = span_j.angular_momentum;
          const unsigned lab = la + lb;
          const unsigned dim_ab = lab + 1;
          const std::size_t g_stride = static_cast<std::size_t>(dim_ab) * dim_ab * dim_ab;
          if (g_val.size() < g_stride) g_val.resize(g_stride);

          const std::size_t nj_prim = shell_j.primitives.size();
          const std::size_t prim_base =
              has_orb_prim_bounds ? state.orbital_pair_prim_offsets[pidx] : 0;
          pp_list.clear();
          for (std::size_t pi_i = 0; pi_i < shell_i.primitives.size(); ++pi_i) {
            const auto& pi = shell_i.primitives[pi_i];
            for (std::size_t pj_i = 0; pj_i < nj_prim; ++pj_i) {
              const auto& pj = shell_j.primitives[pj_i];
              const double p_exp = pi.exponent + pj.exponent;
              const double mu = pi.exponent * pj.exponent / p_exp;
              if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
              const double q_prim =
                  has_orb_prim_bounds
                      ? state.orbital_primitive_pair_bounds[prim_base + pi_i * nj_prim + pj_i]
                      : q_ab;
              if (q_prim * state.max_auxiliary_shell_bound < triple_tolerance) continue;
              PrimPairVal pp;
              pp.p_exp = p_exp;
              const double pi_over_p = std::numbers::pi / p_exp;
              pp.p_scale = pi_over_p * std::sqrt(pi_over_p);
              pp.cij = pi.coefficient * pj.coefficient;
              pp.q_prim = q_prim;
              for (std::size_t axis = 0; axis < 3; ++axis) {
                pp.center[axis] = (pi.exponent * pos_a[axis] + pj.exponent * pos_b[axis]) / p_exp;
                fill_hermite_scalar(la, lb, pp.center[axis], pos_a[axis], pos_b[axis], pi.exponent,
                                    pj.exponent, pp.h[axis]);
              }
              pp_list.push_back(std::move(pp));
            }
          }
          if (pp_list.empty()) continue;

          const bool same_shell = (si == sj);
          const std::size_t ci = span_i.ao_count;
          const std::size_t cj = span_j.ao_count;
          const std::size_t pi_n = pb_i.pub_count;
          const std::size_t pj_n = pb_j.pub_count;
          const std::size_t local_pair_base = entry_sp.pair_offset - ch.pair_offset;

          for (const std::size_t a_atom : active_atoms) {
            const auto& ag = aux_atoms[a_atom];
            if (q_ab * ag.max_bound < triple_tolerance) continue;
            const std::size_t atom_blk_size = ci * cj * ag.total_cart_ao;
            if (blk_atom.size() < atom_blk_size) blk_atom.resize(atom_blk_size);
            std::fill_n(blk_atom.data(), atom_blk_size, 0.0);

            for (const auto& pp : pp_list) {
              if (pp.q_prim * ag.max_bound < triple_tolerance) continue;
              const double dx = pp.center[0] - ag.pos[0];
              const double dy = pp.center[1] - ag.pos[1];
              const double dz = pp.center[2] - ag.pos[2];
              const double r2 = dx * dx + dy * dy + dz * dz;
              const double pr2 = pp.p_exp * r2;
              const bool can_point = pr2 > kPointCoulombT;
              const double q_crit = can_point ? (kPointCoulombT * pp.p_exp) / (pr2 - kPointCoulombT)
                                              : std::numeric_limits<double>::infinity();
              const bool use_point_any = can_point && (ag.max_q_exp >= q_crit);
              const unsigned dim_pt = lab + ag.max_lc + 1U;
              if (use_point_any) {
                fill_point_coulomb_scalar(lab + ag.max_lc, dx, dy, dz, r2, r_pt_cur, r_pt_prev);
              }

              for (const auto& as : ag.shells) {
                if (pp.q_prim * as.shell_bound < triple_tolerance) continue;
                const std::size_t sp = as.sp;
                const auto& span_p = aux_spans[sp];
                const core::Shell& shell_p = state.auxiliary_system.shells[sp];
                const unsigned lc = as.lc;
                const std::size_t cp = as.cp;
                double* blk_cart = blk_atom.data() + ci * cj * as.cart_offset;
                const std::size_t aux_prim_base =
                    has_aux_prim_bounds ? state.auxiliary_shell_prim_offsets[sp] : 0;

                for (std::size_t ip = 0; ip < shell_p.primitives.size(); ++ip) {
                  const double aux_pbound =
                      has_aux_prim_bounds ? state.auxiliary_primitive_bounds[aux_prim_base + ip]
                                          : as.shell_bound;
                  if (pp.q_prim * aux_pbound < triple_tolerance) continue;
                  const auto& prim_p = shell_p.primitives[ip];
                  const auto& hp = aux_hermite[sp].prim_hermite[ip];
                  const double q_exp = prim_p.exponent;
                  const bool is_point = use_point_any && (q_exp >= q_crit);
                  const double* r_src = nullptr;
                  unsigned dim_r = 0;
                  double prim_w = 0.0;
                  if (is_point) {
                    const double pi_over_q = std::numbers::pi / q_exp;
                    const double q_scale = pi_over_q * std::sqrt(pi_over_q);
                    prim_w = pp.p_scale * q_scale * pp.cij * prim_p.coefficient;
                    r_src = r_pt_cur.data();
                    dim_r = dim_pt;
                  } else {
                    const double rho = pp.p_exp * q_exp / (pp.p_exp + q_exp);
                    const double prefactor =
                        kTwoPiFiveHalves / (pp.p_exp * q_exp * std::sqrt(pp.p_exp + q_exp));
                    prim_w = prefactor * pp.cij * prim_p.coefficient;
                    fill_coulomb_scalar<true>(lab + lc, rho, dx, dy, dz, 0.0, r_cur, r_prev);
                    r_src = r_cur.data();
                    dim_r = lab + lc + 1U;
                  }

                  const std::size_t r_stride = static_cast<std::size_t>(dim_r) * dim_r;
                  for (std::size_t lp = 0; lp < cp; ++lp) {
                    const AoView& aux_ao = auxiliary_aos[span_p.ao_begin + lp];
                    const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1],
                                   cz = aux_ao.angular[2];
                    const double w_p = prim_w * aux_ao.component_normalization;
                    for (unsigned t = 0; t <= lab; ++t) {
                      for (unsigned u = 0; u + t <= lab; ++u) {
                        for (unsigned v = 0; v + u + t <= lab; ++v) {
                          double acc = 0.0;
                          for (unsigned tau = 0; tau <= cx; ++tau) {
                            const double ex = hp.at(cx, 0, tau);
                            if (ex == 0.0) continue;
                            const std::size_t t_off = static_cast<std::size_t>(t + tau) * r_stride;
                            for (unsigned nu = 0; nu <= cy; ++nu) {
                              const double ey = ex * hp.at(cy, 0, nu);
                              if (ey == 0.0) continue;
                              const double* r_row =
                                  r_src + t_off + static_cast<std::size_t>(u + nu) * dim_r + v;
                              for (unsigned phi = 0; phi <= cz; ++phi) {
                                const double ez = hp.at(cz, 0, phi);
                                if (ez == 0.0) continue;
                                const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                                acc += sign * ey * ez * r_row[phi];
                              }
                            }
                          }
                          g_val[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] = acc;
                        }
                      }
                    }
                    for (std::size_t li = 0; li < ci; ++li) {
                      const AoView& ao_i = orbital_aos[span_i.ao_begin + li];
                      const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1],
                                     az = ao_i.angular[2];
                      const double w_ip = w_p * ao_i.component_normalization;
                      for (std::size_t lj = same_shell ? li : 0; lj < cj; ++lj) {
                        const AoView& ao_j = orbital_aos[span_j.ao_begin + lj];
                        const unsigned bx = ao_j.angular[0], by = ao_j.angular[1],
                                       bz = ao_j.angular[2];
                        double sum = 0.0;
                        for (unsigned t = 0; t <= ax + bx; ++t) {
                          const double ex = pp.h[0].at(ax, bx, t);
                          if (ex == 0.0) continue;
                          for (unsigned u = 0; u <= ay + by; ++u) {
                            const double ey = ex * pp.h[1].at(ay, by, u);
                            if (ey == 0.0) continue;
                            const double* g_row =
                                g_val.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                            for (unsigned v = 0; v <= az + bz; ++v) {
                              const double ez = pp.h[2].at(az, bz, v);
                              if (ez != 0.0) sum += ey * ez * g_row[v];
                            }
                          }
                        }
                        blk_cart[(li * cj + lj) * cp + lp] +=
                            w_ip * ao_j.component_normalization * sum;
                      }
                    }
                  }
                }
              }
            }

            // Transform each auxiliary shell block on this atom to public spherical & pack f32.
            for (const auto& as : ag.shells) {
              if (q_ab * as.shell_bound < triple_tolerance) continue;
              const std::size_t sp = as.sp;
              const auto& pb_p = aux_pb[sp];
              const std::size_t cp = as.cp;
              const std::size_t pp_n = pb_p.pub_count;
              double* blk_cart = blk_atom.data() + ci * cj * as.cart_offset;
              if (same_shell) {
                for (std::size_t li = 0; li < ci; ++li) {
                  for (std::size_t lj = li + 1; lj < ci; ++lj) {
                    std::copy_n(blk_cart + (li * ci + lj) * cp, cp, blk_cart + (lj * ci + li) * cp);
                  }
                }
              }
              const double* s1 = blk_cart;
              if (!pb_p.is_identity) {
                const std::size_t t1_size = ci * cj * pp_n;
                if (t1.size() < t1_size) t1.resize(t1_size);
                for (std::size_t pair = 0; pair < ci * cj; ++pair) {
                  const double* src = blk_cart + pair * cp;
                  double* dst = t1.data() + pair * pp_n;
                  for (std::size_t p_out = 0; p_out < pp_n; ++p_out) {
                    const double* c_row = pb_p.coeff.data() + p_out * cp;
                    double acc = 0.0;
                    for (std::size_t lp = 0; lp < cp; ++lp) acc += c_row[lp] * src[lp];
                    dst[p_out] = acc;
                  }
                }
                s1 = t1.data();
              }
              const double* s2 = s1;
              if (!pb_j.is_identity) {
                const std::size_t t2_size = ci * pj_n * pp_n;
                if (t2.size() < t2_size) t2.resize(t2_size);
                for (std::size_t li = 0; li < ci; ++li) {
                  for (std::size_t pj = 0; pj < pj_n; ++pj) {
                    const double* c_row = pb_j.coeff.data() + pj * cj;
                    double* dst = t2.data() + (li * pj_n + pj) * pp_n;
                    std::fill_n(dst, pp_n, 0.0);
                    for (std::size_t lj = 0; lj < cj; ++lj) {
                      const double c = c_row[lj];
                      if (c == 0.0) continue;
                      const double* src = s1 + (li * cj + lj) * pp_n;
                      for (std::size_t p_out = 0; p_out < pp_n; ++p_out)
                        dst[p_out] += c * src[p_out];
                    }
                  }
                }
                s2 = t2.data();
              }
              const double* s3 = s2;
              if (!pb_i.is_identity) {
                const std::size_t pub_size = pi_n * pj_n * pp_n;
                if (blk_pub.size() < pub_size) blk_pub.resize(pub_size);
                const std::size_t slice = pj_n * pp_n;
                for (std::size_t pi = 0; pi < pi_n; ++pi) {
                  const double* c_row = pb_i.coeff.data() + pi * ci;
                  double* dst = blk_pub.data() + pi * slice;
                  std::fill_n(dst, slice, 0.0);
                  for (std::size_t li = 0; li < ci; ++li) {
                    const double c = c_row[li];
                    if (c == 0.0) continue;
                    const double* src = s2 + li * slice;
                    for (std::size_t k = 0; k < slice; ++k) dst[k] += c * src[k];
                  }
                }
                s3 = blk_pub.data();
              }

              std::size_t local_p = 0;
              for (std::size_t pi = 0; pi < pi_n; ++pi) {
                for (std::size_t pj = same_shell ? pi : 0; pj < pj_n; ++pj, ++local_p) {
                  const double* src = s3 + (pi * pj_n + pj) * pp_n;
                  float* dst =
                      chunk_buf.data() + 2 * ((local_pair_base + local_p) * naux + pb_p.pub_begin);
                  for (std::size_t p_out = 0; p_out < pp_n; ++p_out) {
                    const double val = src[p_out];
                    const float hi = static_cast<float>(val);
                    const float lo = static_cast<float>(val - static_cast<double>(hi));
                    dst[2 * p_out] = hi;
                    dst[2 * p_out + 1] = lo;
                  }
                }
              }
            }
          }
        }
      }
    });

    if (!sink(sink_ctx, ch.pair_offset, ch.pair_count, chunk_buf.data())) return false;
  }
  return true;
}
#endif

}  // namespace generativeqc::integrals
