#include <algorithm>
#include <array>
#include <cmath>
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

inline void boys_values_scalar(unsigned maximum_order, double t, double* out) {
  if (t == 0.0) {
    for (unsigned n = 0; n <= maximum_order; ++n) {
      out[n] = 1.0 / (2.0 * static_cast<double>(n) + 1.0);
    }
    return;
  }
  const double exponential = std::exp(-t);
  if (t < static_cast<double>(maximum_order) + 16.0) {
    // Evaluate F_{max}(t) by its strictly positive power series, then apply the
    // unconditionally stable strictly positive downward recurrence to F_0(t).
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
  if (omega == 0.0) {
    boys_values_scalar(max_angular, rho * r2, radial);
  } else {
    const double scale0 = omega / std::hypot(omega, std::sqrt(rho));
    const double tau = scale0 * scale0;
    boys_values_scalar(max_angular, (rho * tau) * r2, radial);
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

// Compute exact Cartesian orbital shell-pair Cauchy-Schwarz bounds:
//   Q_{ab} = max_{mu in a, nu in b} sqrt(max(0, (mu nu | mu nu))).
std::vector<double> compute_orbital_schwarz_bounds_scalar(
    const core::System& orbital_system, const std::vector<AoView>& orbital_aos,
    const std::vector<CartesianShellSpan>& orb_spans) {
  const std::size_t nshells = orb_spans.size();
  const std::size_t npairs = nshells * (nshells + 1) / 2;
  std::vector<double> bounds(npairs, 0.0);
  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(npairs);
  for (std::size_t si = 0; si < nshells; ++si) {
    for (std::size_t sj = si; sj < nshells; ++sj) shell_pairs.emplace_back(si, sj);
  }

  struct PrimPairHermite {
    double p_exp{};
    double cij{};
    std::array<double, 3> center{};
    std::array<ScalarHermite, 3> h;
  };

  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    std::vector<PrimPairHermite> pp_list;
    std::vector<double> r_cur, r_prev;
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
      for (const auto& pi : shell_i.primitives) {
        for (const auto& pj : shell_j.primitives) {
          const double p_exp = pi.exponent + pj.exponent;
          const double mu = pi.exponent * pj.exponent / p_exp;
          if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
          PrimPairHermite entry;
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
              diag += sym * prefactor * sum;
            }
          }
          const double norm = ao_i.component_normalization * ao_j.component_normalization;
          const double value = diag * norm * norm;
          if (!std::isfinite(value)) throw std::runtime_error("nonfinite DF Schwarz diagonal");
          max_diag = std::max(max_diag, std::max(0.0, value));
        }
      }
      bounds[idx] = std::sqrt(max_diag);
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

std::vector<double> transform_three_center(
    const double* source, std::size_t cartesian_count, std::size_t cartesian_auxiliary_count,
    const std::vector<GlobalAoExpansion>& target_aos,
    const std::vector<GlobalAoExpansion>& target_auxiliary_aos) {
  const std::size_t target_count = target_aos.size();
  const std::size_t target_auxiliary_count = target_auxiliary_aos.size();
  std::vector<double> transformed(target_count * target_count * target_auxiliary_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    for (std::size_t q = 0; q < target_count; ++q) {
      for (std::size_t auxiliary = 0; auxiliary < target_auxiliary_count; ++auxiliary) {
        double value = 0.0;
        for (const GlobalExpansionTerm& i : target_aos[p]) {
          for (const GlobalExpansionTerm& j : target_aos[q]) {
            for (const GlobalExpansionTerm& item : target_auxiliary_aos[auxiliary]) {
              value += i.coefficient * j.coefficient * item.coefficient *
                       source[three_center_index(i.cartesian_ao, j.cartesian_ao, item.cartesian_ao,
                                                 cartesian_count, cartesian_auxiliary_count)];
            }
          }
        }
        transformed[three_center_index(p, q, auxiliary, target_count, target_auxiliary_count)] =
            value;
      }
    }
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

std::vector<double> pullback_three_center_weights(
    std::span<const double> source, std::size_t cartesian_count,
    std::size_t cartesian_auxiliary_count, const std::vector<GlobalAoExpansion>& public_aos,
    const std::vector<GlobalAoExpansion>& public_auxiliary_aos) {
  const std::size_t cartesian_matrix = checked_product(cartesian_count, cartesian_count);
  std::vector<double> result(checked_product(cartesian_matrix, cartesian_auxiliary_count), 0.0);
  const std::size_t public_count = public_aos.size();
  const std::size_t public_auxiliary_count = public_auxiliary_aos.size();
  for (std::size_t p = 0; p < public_count; ++p) {
    for (std::size_t q = 0; q < public_count; ++q) {
      for (std::size_t auxiliary = 0; auxiliary < public_auxiliary_count; ++auxiliary) {
        const double weight =
            source[three_center_index(p, q, auxiliary, public_count, public_auxiliary_count)];
        if (weight == 0.0) continue;
        for (const GlobalExpansionTerm& i : public_aos[p]) {
          for (const GlobalExpansionTerm& j : public_aos[q]) {
            for (const GlobalExpansionTerm& item : public_auxiliary_aos[auxiliary]) {
              result[three_center_index(i.cartesian_ao, j.cartesian_ao, item.cartesian_ao,
                                        cartesian_count, cartesian_auxiliary_count)] +=
                  weight * i.coefficient * j.coefficient * item.coefficient;
            }
          }
        }
      }
    }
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
  state.orbital_pair_bounds =
      compute_orbital_schwarz_bounds_scalar(orbital_system, orbital_aos, orb_spans);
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

  // Build compact per-auxiliary-primitive Hermite accumulator offsets.
  struct AuxPrimLayout {
    std::size_t offset{};
    double q_exp{};
  };
  struct AuxShellLayout {
    std::size_t atom_index{};
    unsigned lc{};
    double bound{};
    std::vector<AuxPrimLayout> prims;
  };
  std::vector<AuxShellLayout> aux_layout(aux_spans.size());
  std::size_t total_aux_h = 0;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const core::Shell& shell_p = state.auxiliary_system.shells[sp];
    auto& entry = aux_layout[sp];
    entry.atom_index = shell_p.atom_index;
    entry.lc = aux_spans[sp].angular_momentum;
    entry.bound = state.auxiliary_shell_bounds[sp];
    const unsigned dim_c = entry.lc + 1;
    const std::size_t cube = static_cast<std::size_t>(dim_c) * dim_c * dim_c;
    entry.prims.resize(shell_p.primitives.size());
    for (std::size_t pp = 0; pp < shell_p.primitives.size(); ++pp) {
      entry.prims[pp] = {total_aux_h, shell_p.primitives[pp].exponent};
      total_aux_h += cube;
    }
  }

  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
  for (std::size_t si = 0; si < orb_spans.size(); ++si) {
    for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
  }

  const unsigned nthreads = df_host_worker_count(shell_pairs.size());
  std::vector<std::vector<double>> partials(nthreads, std::vector<double>(total_aux_h, 0.0));
  const double tol = state.screening_tolerance * std::min(1.0, screening_scale);
  const double max_aux_bound = state.max_auxiliary_shell_bound;

  run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
    auto& local_aux = partials[tid];
    std::vector<double> d_h, r_cur, r_prev;
    std::array<ScalarHermite, 3> h_ab;
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const double q_ab = state.orbital_pair_bounds[idx];
      if (q_ab == 0.0) continue;
      const auto [si, sj] = shell_pairs[idx];
      const auto& span_i = orb_spans[si];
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

      for (const core::Primitive& prim_i : shell_i.primitives) {
        for (const core::Primitive& prim_j : shell_j.primitives) {
          const double p_exp = prim_i.exponent + prim_j.exponent;
          const double mu = prim_i.exponent * prim_j.exponent / p_exp;
          if (mu * rab2 > kPrimitiveOverlapCutoff) continue;
          const double px = (prim_i.exponent * pos_a[0] + prim_j.exponent * pos_b[0]) / p_exp;
          const double py = (prim_i.exponent * pos_a[1] + prim_j.exponent * pos_b[1]) / p_exp;
          const double pz = (prim_i.exponent * pos_a[2] + prim_j.exponent * pos_b[2]) / p_exp;
          fill_hermite_scalar(la, lb, px, pos_a[0], pos_b[0], prim_i.exponent, prim_j.exponent,
                              h_ab[0]);
          fill_hermite_scalar(la, lb, py, pos_a[1], pos_b[1], prim_i.exponent, prim_j.exponent,
                              h_ab[1]);
          fill_hermite_scalar(la, lb, pz, pos_a[2], pos_b[2], prim_i.exponent, prim_j.exponent,
                              h_ab[2]);

          // Pre-contract D_cart into Hermite density D_H(t,u,v) ONCE outside sp loop.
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

          // Skip dead primitive pairs whose contracted Hermite density vanishes.
          bool any_dh = false;
          for (std::size_t k = 0; k < ab_cube; ++k) {
            if (d_h[k] != 0.0) {
              any_dh = true;
              break;
            }
          }
          if (!any_dh) continue;

          for (std::size_t sp = 0; sp < aux_layout.size(); ++sp) {
            const auto& aux_entry = aux_layout[sp];
            if (q_ab * aux_entry.bound * pair_l1 < tol) continue;
            const auto& pos_c = state.orbital_system.atoms[aux_entry.atom_index].position;
            const double dx = px - pos_c[0];
            const double dy = py - pos_c[1];
            const double dz = pz - pos_c[2];
            const unsigned lc = aux_entry.lc;
            const unsigned dim_c = lc + 1;
            const unsigned dim_r = lab + lc + 1;
            const unsigned lc_parity = lc & 1U;

            for (const auto& ap : aux_entry.prims) {
              const double q_exp = ap.q_exp;
              const double rho = p_exp * q_exp / (p_exp + q_exp);
              const double prefactor =
                  kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
              fill_coulomb_scalar(lab + lc, rho, dx, dy, dz, 0.0, r_cur, r_prev);

              double* aux_dst = local_aux.data() + ap.offset;
              if (lab == 0) {
                const double scale = prefactor * d_h[0];
                for (unsigned tau = 0; tau <= lc; ++tau) {
                  const std::size_t t_off = static_cast<std::size_t>(tau) * dim_r * dim_r;
                  for (unsigned nu = 0; nu + tau <= lc; ++nu) {
                    double* dst_row =
                        aux_dst + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
                    const double* r_row =
                        r_cur.data() + t_off + static_cast<std::size_t>(nu) * dim_r;
                    const unsigned max_phi = lc - tau - nu;
                    // Single-center auxiliary Hermite E(c,0,tau) vanishes unless
                    // (tau + nu + phi) has the same parity as lc.
                    const unsigned phi0 = ((tau + nu) & 1U) == lc_parity ? 0U : 1U;
                    for (unsigned phi = phi0; phi <= max_phi; phi += 2U) {
                      dst_row[phi] += scale * r_row[phi];
                    }
                  }
                }
              } else {
                for (unsigned tau = 0; tau <= lc; ++tau) {
                  for (unsigned nu = 0; nu + tau <= lc; ++nu) {
                    double* dst_row =
                        aux_dst + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
                    const unsigned max_phi = lc - tau - nu;
                    const unsigned phi0 = ((tau + nu) & 1U) == lc_parity ? 0U : 1U;
                    for (unsigned phi = phi0; phi <= max_phi; phi += 2U) {
                      double acc = 0.0;
                      for (unsigned t = 0; t <= lab; ++t) {
                        const std::size_t t_off = static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                        for (unsigned u = 0; u + t <= lab; ++u) {
                          const double* d_row =
                              d_h.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                          const double* r_row =
                              r_cur.data() + t_off + static_cast<std::size_t>(u + nu) * dim_r + phi;
                          const unsigned max_v = lab - t - u;
                          for (unsigned v = 0; v <= max_v; ++v) acc += d_row[v] * r_row[v];
                        }
                      }
                      dst_row[phi] += prefactor * acc;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  });

  // Deterministic reduction across threads, then transform Hermite -> Cartesian -> public.
  std::vector<double> aux_h(total_aux_h, 0.0);
  for (unsigned tid = 0; tid < nthreads; ++tid) {
    const auto& local = partials[tid];
    for (std::size_t k = 0; k < total_aux_h; ++k) aux_h[k] += local[k];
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

  // Precompute auxiliary Hermite coefficients C_H[sp][pp] and shell weight bounds ONCE.
  struct AuxPrimCoeff {
    double q_exp{};
    std::vector<double> coeff;
  };
  struct AuxShellCoeff {
    std::size_t atom_index{};
    unsigned lc{};
    double weight_bound{};
    std::vector<AuxPrimCoeff> prims;
  };
  std::vector<AuxShellCoeff> aux_coeffs(aux_spans.size());
  double max_aux_weight = 0.0;
  for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
    const auto& span_p = aux_spans[sp];
    const core::Shell& shell_p = state.auxiliary_system.shells[sp];
    auto& entry = aux_coeffs[sp];
    entry.atom_index = shell_p.atom_index;
    entry.lc = span_p.angular_momentum;
    double shell_l1 = 0.0;
    for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
      shell_l1 += std::abs(cart_coeffs[span_p.ao_begin + lp]);
    }
    entry.weight_bound = state.auxiliary_shell_bounds[sp] * shell_l1;
    max_aux_weight = std::max(max_aux_weight, entry.weight_bound);
    if (entry.weight_bound == 0.0) continue;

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
            double* dst = pc.coeff.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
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

  std::vector<double> j_cart(checked_product(state.cartesian_nbf, state.cartesian_nbf), 0.0);
  if (max_aux_weight == 0.0) {
    return std::vector<double>(checked_product(state.nbf, state.nbf), 0.0);
  }

  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
  for (std::size_t si = 0; si < orb_spans.size(); ++si) {
    for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
  }

  const double tol = state.screening_tolerance * std::min(1.0, screening_scale);
  // Disjoint (si, sj) blocks write directly into j_cart with zero locks or thread-local nbf^2
  // buffers.
  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    std::vector<double> j_h, r_cur, r_prev;
    std::array<ScalarHermite, 3> h_ab;
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const double q_ab = state.orbital_pair_bounds[idx];
      if (q_ab == 0.0 || q_ab * max_aux_weight < tol) continue;

      const auto [si, sj] = shell_pairs[idx];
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
      const unsigned dim_ab = lab + 1;
      const std::size_t ab_cube = static_cast<std::size_t>(dim_ab) * dim_ab * dim_ab;
      if (j_h.size() < ab_cube) j_h.resize(ab_cube);
      const bool same_shell = (si == sj);

      for (const core::Primitive& prim_i : shell_i.primitives) {
        for (const core::Primitive& prim_j : shell_j.primitives) {
          const double p_exp = prim_i.exponent + prim_j.exponent;
          const double mu = prim_i.exponent * prim_j.exponent / p_exp;
          if (mu * rab2 > kPrimitiveOverlapCutoff) continue;

          const double px = (prim_i.exponent * pos_a[0] + prim_j.exponent * pos_b[0]) / p_exp;
          const double py = (prim_i.exponent * pos_a[1] + prim_j.exponent * pos_b[1]) / p_exp;
          const double pz = (prim_i.exponent * pos_a[2] + prim_j.exponent * pos_b[2]) / p_exp;
          std::fill_n(j_h.data(), ab_cube, 0.0);

          for (std::size_t sp = 0; sp < aux_coeffs.size(); ++sp) {
            const auto& aux_entry = aux_coeffs[sp];
            if (q_ab * aux_entry.weight_bound < tol) continue;
            const auto& pos_c = state.orbital_system.atoms[aux_entry.atom_index].position;
            const double dx = px - pos_c[0];
            const double dy = py - pos_c[1];
            const double dz = pz - pos_c[2];
            const unsigned lc = aux_entry.lc;
            const unsigned dim_c = lc + 1;
            const unsigned dim_r = lab + lc + 1;

            for (const auto& pc : aux_entry.prims) {
              const double q_exp = pc.q_exp;
              const double rho = p_exp * q_exp / (p_exp + q_exp);
              const double prefactor =
                  kTwoPiFiveHalves / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
              fill_coulomb_scalar(lab + lc, rho, dx, dy, dz, 0.0, r_cur, r_prev);
              const unsigned lc_parity = lc & 1U;

              if (lab == 0) {
                double acc = 0.0;
                for (unsigned tau = 0; tau <= lc; ++tau) {
                  const std::size_t t_off = static_cast<std::size_t>(tau) * dim_r * dim_r;
                  for (unsigned nu = 0; nu + tau <= lc; ++nu) {
                    const double* c_row =
                        pc.coeff.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
                    const double* r_row =
                        r_cur.data() + t_off + static_cast<std::size_t>(nu) * dim_r;
                    const unsigned max_phi = lc - tau - nu;
                    const unsigned phi0 = ((tau + nu) & 1U) == lc_parity ? 0U : 1U;
                    for (unsigned phi = phi0; phi <= max_phi; phi += 2U) {
                      acc += c_row[phi] * r_row[phi];
                    }
                  }
                }
                j_h[0] += prefactor * acc;
              } else {
                for (unsigned tau = 0; tau <= lc; ++tau) {
                  for (unsigned nu = 0; nu + tau <= lc; ++nu) {
                    const double* c_row =
                        pc.coeff.data() + (static_cast<std::size_t>(tau) * dim_c + nu) * dim_c;
                    const unsigned max_phi = lc - tau - nu;
                    const unsigned phi0 = ((tau + nu) & 1U) == lc_parity ? 0U : 1U;
                    for (unsigned phi = phi0; phi <= max_phi; phi += 2U) {
                      const double cw = prefactor * c_row[phi];
                      if (cw == 0.0) continue;
                      for (unsigned t = 0; t <= lab; ++t) {
                        const std::size_t t_off = static_cast<std::size_t>(t + tau) * dim_r * dim_r;
                        for (unsigned u = 0; u + t <= lab; ++u) {
                          double* dst =
                              j_h.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                          const double* r_row =
                              r_cur.data() + t_off + static_cast<std::size_t>(u + nu) * dim_r + phi;
                          const unsigned max_v = lab - t - u;
                          for (unsigned v = 0; v <= max_v; ++v) dst[v] += cw * r_row[v];
                        }
                      }
                    }
                  }
                }
              }
            }
          }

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
            orbital_aos, auxiliary_aos, span_i, span_j, aux_spans[sp], center_i, center_j, center_p,
            shell_i, shell_j, shell_p, cartesian.nbf, cartesian.naux, jet_ncoord,
            [&](unsigned max_ang, double rho, const Vec3& prod_p, const Vec3& cen_p) {
              return fill_f12_geminal(max_ang, rho, prod_p, cen_p, op, left, right);
            },
            cartesian.three_center, cartesian.three_center_derivative);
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

  const std::size_t ncoord = checked_product(orbital_system.atoms.size(), std::size_t{3});
  std::vector<double> result(ncoord, 0.0);
  if (metric_weights.empty() && three_center_weights.empty()) {
    return result;
  }

  const std::vector<GlobalAoExpansion> public_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
  const std::size_t cartesian_nbf = orbital_aos.size();
  const std::size_t cartesian_naux = auxiliary_aos.size();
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

  if (!metric_weights.empty()) {
    const std::vector<double> cartesian_metric_weights =
        pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);
    for (std::size_t p = 0; p < cartesian_naux; ++p) {
      const AoView& first_aux = auxiliary_aos[p];
      const std::size_t atom_a = first_aux.shell->atom_index;
      for (std::size_t q = p; q < cartesian_naux; ++q) {
        const AoView& second_aux = auxiliary_aos[q];
        const std::size_t atom_b = second_aux.shell->atom_index;
        // Translation invariance: two-center integral on a single atom has zero nuclear gradient.
        if (atom_a == atom_b) continue;
        const double external =
            (p == q) ? cartesian_metric_weights[matrix_index(p, q, cartesian_naux)]
                     : (cartesian_metric_weights[matrix_index(p, q, cartesian_naux)] +
                        cartesian_metric_weights[matrix_index(q, p, cartesian_naux)]);
        if (external == 0.0) continue;

        const Vec3 first_center = make_local_center(atom_a, 6, 0);
        const Vec3 second_center = make_local_center(atom_b, 6, 3);
        Jet value(0.0, 6);
        const double component_factor =
            first_aux.component_normalization * second_aux.component_normalization;
        for (const core::Primitive& first_primitive : first_aux.shell->primitives) {
          for (const core::Primitive& second_primitive : second_aux.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            value = value + weight * primitive_f12_eri_cartesian(
                                         first_primitive.exponent, first_center, first_aux.angular,
                                         0.0, first_center, zero_angular, second_primitive.exponent,
                                         second_center, second_aux.angular, 0.0, second_center,
                                         zero_angular, op, left, right);
          }
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
          result[3 * atom_a + axis] += external * value.derivative[axis];
          result[3 * atom_b + axis] += external * value.derivative[3 + axis];
        }
      }
    }
  }

  if (!three_center_weights.empty()) {
    const std::vector<double> cartesian_three_center_weights = pullback_three_center_weights(
        three_center_weights, cartesian_nbf, cartesian_naux, public_aos, public_auxiliary_aos);
    const auto orb_spans = group_cartesian_shells(orbital_system);
    const auto aux_spans = group_cartesian_shells(auxiliary_system);
    std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
    shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
    }
    // Allocate per-worker coordinate buffers up front so workers touch disjoint slices.
    const unsigned nthreads = df_host_worker_count(shell_pairs.size());
    std::vector<std::vector<double>> partials(nthreads, std::vector<double>(ncoord, 0.0));
    run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      std::vector<Jet> g_jet;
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
        if (g_jet.size() < g_stride) g_jet.resize(g_stride, Jet(0.0, 9));

        const Vec3 first_center = make_local_center(atom_a, 9, 0);
        const Vec3 second_center = make_local_center(atom_b, 9, 3);
        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const auto& span_p = aux_spans[sp];
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const std::size_t atom_c = shell_p.atom_index;
          if (atom_a == atom_b && atom_b == atom_c) continue;
          // Skip shell triple completely if all contracted weights vanish.
          bool any_nonzero = false;
          for (std::size_t li = 0; li < span_i.ao_count && !any_nonzero; ++li) {
            const std::size_t i = span_i.ao_begin + li;
            for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count && !any_nonzero; ++lj) {
              const std::size_t j = span_j.ao_begin + lj;
              for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                const std::size_t p = span_p.ao_begin + lp;
                const double ext = (i == j) ? cartesian_three_center_weights[three_center_index(
                                                  i, j, p, cartesian_nbf, cartesian_naux)]
                                            : (cartesian_three_center_weights[three_center_index(
                                                   i, j, p, cartesian_nbf, cartesian_naux)] +
                                               cartesian_three_center_weights[three_center_index(
                                                   j, i, p, cartesian_nbf, cartesian_naux)]);
                if (ext != 0.0) {
                  any_nonzero = true;
                  break;
                }
              }
            }
          }
          if (!any_nonzero) continue;

          const unsigned lc = span_p.angular_momentum;
          const Vec3 auxiliary_center = make_local_center(atom_c, 9, 6);
          Jet triple_acc(0.0, 9);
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
                    fill_f12_geminal(lab + lc, rho, prod_p, auxiliary_center, op, left, right);

                for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                  const std::size_t p = span_p.ao_begin + lp;
                  const AoView& aux_ao = auxiliary_aos[p];
                  const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1],
                                 cz = aux_ao.angular[2];
                  const double w_p = prim_weight * aux_ao.component_normalization;
                  // Build G_p(t,u,v) once for this auxiliary component.
                  for (unsigned t = 0; t <= lab; ++t) {
                    for (unsigned u = 0; u + t <= lab; ++u) {
                      for (unsigned v = 0; v + u + t <= lab; ++v) {
                        Jet acc(0.0, 9);
                        for (unsigned tau = 0; tau <= cx; ++tau) {
                          const Jet& ex = h_c[0].at(cx, 0, tau);
                          if (ex.value == 0.0) continue;
                          for (unsigned nu = 0; nu <= cy; ++nu) {
                            const Jet& ey = h_c[1].at(cy, 0, nu);
                            if (ey.value == 0.0) continue;
                            const Jet exy = ex * ey;
                            for (unsigned phi = 0; phi <= cz; ++phi) {
                              const Jet& ez = h_c[2].at(cz, 0, phi);
                              if (ez.value == 0.0) continue;
                              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                              acc = acc + sign * exy * ez * aux.at(0, t + tau, u + nu, v + phi);
                            }
                          }
                        }
                        g_jet[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] =
                            std::move(acc);
                      }
                    }
                  }
                  for (std::size_t li = 0; li < span_i.ao_count; ++li) {
                    const std::size_t i = span_i.ao_begin + li;
                    const AoView& ao_i = orbital_aos[i];
                    const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
                    const double w_ip = w_p * ao_i.component_normalization;
                    for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                      const std::size_t j = span_j.ao_begin + lj;
                      const double ext = (i == j)
                                             ? cartesian_three_center_weights[three_center_index(
                                                   i, j, p, cartesian_nbf, cartesian_naux)]
                                             : (cartesian_three_center_weights[three_center_index(
                                                    i, j, p, cartesian_nbf, cartesian_naux)] +
                                                cartesian_three_center_weights[three_center_index(
                                                    j, i, p, cartesian_nbf, cartesian_naux)]);
                      if (ext == 0.0) continue;
                      const AoView& ao_j = orbital_aos[j];
                      const unsigned bx = ao_j.angular[0], by = ao_j.angular[1],
                                     bz = ao_j.angular[2];
                      Jet sum(0.0, 9);
                      for (unsigned t = 0; t <= ax + bx; ++t) {
                        const Jet& ex = h_ab[0].at(ax, bx, t);
                        for (unsigned u = 0; u <= ay + by; ++u) {
                          const Jet exy = ex * h_ab[1].at(ay, by, u);
                          const Jet* g_row =
                              g_jet.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                          for (unsigned v = 0; v <= az + bz; ++v) {
                            sum = sum + exy * h_ab[2].at(az, bz, v) * g_row[v];
                          }
                        }
                      }
                      triple_acc = triple_acc + (ext * w_ip * ao_j.component_normalization) * sum;
                    }
                  }
                }
              }
            }
          }
          for (std::size_t axis = 0; axis < 3; ++axis) {
            local[3 * atom_a + axis] += triple_acc.derivative[axis];
            local[3 * atom_b + axis] += triple_acc.derivative[3 + axis];
            local[3 * atom_c + axis] += triple_acc.derivative[6 + axis];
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

}  // namespace generativeqc::integrals
