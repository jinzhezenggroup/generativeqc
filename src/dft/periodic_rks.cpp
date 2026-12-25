#include "dft/periodic_rks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/periodic_cell.hpp"
#include "dft/grid.hpp"
#include "dft/hse06_point.hpp"
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "dft/xc_point_response.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "molecule/basis.hpp"
#include "runtime/web_threads.hpp"
#include "scf/reference/linalg.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/diis.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::dft {
namespace {

constexpr double kZeroDistEps = 1.0e-12;
constexpr double kBeckeClusterRadiusBohr = 15.0;
constexpr double kBeckeWeightFloor = 1.0e-15;
constexpr std::size_t kXcTilePoints = 256u;
constexpr std::size_t kMaxPrecomputedAoGridBytes = 128ull * 1024ull * 1024ull;

/** Compute exp(i * 2*pi * k_frac . (n0 + tr_shift)) with modulo-1 coordinate
 * reduction and FMA TwoProd so large reciprocal/lattice values stay finite and exact. */
inline std::complex<double> bloch_phase_cpu(const std::array<double, 3>& kf,
                                            const std::array<int, 3>& n0,
                                            const std::array<std::int32_t, 3>& tr_shift) noexcept {
  constexpr double kTwoPiPhase = 6.283185307179586476925286766559;
  double cycles = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double kr = kf[d] - std::round(kf[d]);
    const double t = static_cast<double>(n0[d]) + static_cast<double>(tr_shift[d]);
    const double hi = kr * t;
    const double lo = std::fma(kr, t, -hi);
    cycles += (hi - std::round(hi)) + (lo - std::round(lo));
  }
  cycles -= std::round(cycles);
  const double theta = kTwoPiPhase * cycles;
  return {std::cos(theta), std::sin(theta)};
}

using detail::BeckeClusterImage;
using detail::build_periodic_becke_cluster;
using detail::PeriodicBeckeCluster;
using detail::PeriodicGridShell;
using detail::PeriodicUnitCellGrid;

inline std::array<double, 3> min_image_displacement(const core::PeriodicCell& cell,
                                                    const std::array<double, 3>& first,
                                                    const std::array<double, 3>& second) noexcept {
  return cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(first, second));
}

inline std::array<double, 3> wrap_into_centered_cell(const core::PeriodicCell& cell,
                                                     const std::array<double, 3>& pos) noexcept {
  const auto f = cell.cartesian_to_fractional(pos);
  return cell.fractional_to_cartesian(
      {f[0] - std::round(f[0]), f[1] - std::round(f[1]), f[2] - std::round(f[2])});
}

inline double becke_step(double mu, unsigned iterations) noexcept {
  double x = std::clamp(mu, -1.0, 1.0);
  for (unsigned it = 0; it < iterations; ++it) {
    x = 0.5 * x * (3.0 - x * x);
  }
  return 0.5 * (1.0 - x);
}

inline void becke_step_and_deriv(double mu, unsigned iterations, double& s_out,
                                 double& ds_dmu_out) noexcept {
  if (mu <= -1.0) {
    s_out = 1.0;
    ds_dmu_out = 0.0;
    return;
  }
  if (mu >= 1.0) {
    s_out = 0.0;
    ds_dmu_out = 0.0;
    return;
  }
  double x = mu;
  double dx = 1.0;
  for (unsigned it = 0; it < iterations; ++it) {
    dx *= 1.5 * (1.0 - x * x);
    x = 0.5 * x * (3.0 - x * x);
  }
  s_out = 0.5 * (1.0 - x);
  ds_dmu_out = -0.5 * dx;
}

inline void becke_step_deriv12(double mu, unsigned iterations, double& s_out, double& ds_dmu_out,
                               double& d2s_dmu2_out) noexcept {
  if (mu <= -1.0) {
    s_out = 1.0;
    ds_dmu_out = 0.0;
    d2s_dmu2_out = 0.0;
    return;
  }
  if (mu >= 1.0) {
    s_out = 0.0;
    ds_dmu_out = 0.0;
    d2s_dmu2_out = 0.0;
    return;
  }
  double x = mu;
  double dx = 1.0;
  double d2x = 0.0;
  for (unsigned it = 0; it < iterations; ++it) {
    const double p1 = 1.5 * (1.0 - x * x);
    const double p2 = -3.0 * x;
    d2x = p1 * d2x + p2 * dx * dx;
    dx = p1 * dx;
    x = 0.5 * x * (3.0 - x * x);
  }
  s_out = 0.5 * (1.0 - x);
  ds_dmu_out = -0.5 * dx;
  d2s_dmu2_out = -0.5 * d2x;
}

/** Evaluate normalized Becke cell weights cell_w[0..m-1] for one periodic grid point.
 *
 * Uses a monotone linear-space pivot screen (every Becke factor s_ab lies in [0, 1], so
 * an image whose partial product drops below 1e-30 cannot recover above 1e-30) with an
 * automatic exact log-space fallback whenever max_a P_a < 1e-12. This preserves full
 * double-precision parity (< 1e-15) against the full O(m^2) log-space product while
 * reducing pair work from O(m^2) to O(k * m) with k << m in dense periodic cells.
 */
inline bool evaluate_periodic_becke_weights(const PeriodicBeckeCluster& cluster,
                                            const std::vector<double>& dists, bool extra_owner,
                                            std::size_t owner,
                                            const std::array<double, 3>& owner_shifted,
                                            unsigned iters, std::vector<double>& cell_w,
                                            std::vector<double>& scratch_log) {
  const std::size_t m_base = cluster.images.size();
  const std::size_t m = extra_owner ? (m_base + 1u) : m_base;
  if (m == 0u) return false;
  if (m == 1u) {
    cell_w[0] = 1.0;
    return true;
  }
  const std::size_t nat = cluster.nat;
  constexpr double kDeadThreshold = 1.0e-30;

  auto pair_s_ab = [&](std::size_t a, std::size_t b) noexcept -> double {
    if (a < m_base && b < m_base) {
      const double inv_rab = cluster.inv_rab[a * m_base + b];
      if (inv_rab == 0.0) return 1.0;
      const double mu = std::clamp((dists[a] - dists[b]) * inv_rab, -1.0, 1.0);
      if (mu <= -1.0) return 1.0;
      if (mu >= 1.0) return 0.0;
      const double aij = cluster.pair_a_adj[a * m_base + b];
      const double nu = mu + aij * (1.0 - mu * mu);
      return std::clamp(becke_step(nu, iters), 0.0, 1.0);
    }
    const bool a_is_extra = (a == m_base);
    const std::size_t idx_b = a_is_extra ? b : a;
    const auto& imb = cluster.images[idx_b];
    const double dx = owner_shifted[0] - imb.pos[0];
    const double dy = owner_shifted[1] - imb.pos[1];
    const double dz = owner_shifted[2] - imb.pos[2];
    const double rab = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (rab < kZeroDistEps) return 1.0;
    const double ra = a_is_extra ? dists[m_base] : dists[idx_b];
    const double rb = a_is_extra ? dists[idx_b] : dists[m_base];
    const double mu = std::clamp((ra - rb) / rab, -1.0, 1.0);
    if (mu <= -1.0) return 1.0;
    if (mu >= 1.0) return 0.0;
    const double aij = a_is_extra ? cluster.a_adj_atom[owner * nat + imb.atom]
                                  : cluster.a_adj_atom[imb.atom * nat + owner];
    const double nu = mu + aij * (1.0 - mu * mu);
    return std::clamp(becke_step(nu, iters), 0.0, 1.0);
  };

  // Stage 1: select up to 4 nearest images as screening pivots in O(m).
  constexpr std::size_t kMaxPivots = 4u;
  std::size_t pivots[kMaxPivots]{};
  double pivot_d[kMaxPivots]{};
  std::size_t n_pivots = 0u;
  const std::size_t target_pivots = std::min<std::size_t>(kMaxPivots, m);
  for (std::size_t a = 0; a < m; ++a) {
    const double da = dists[a];
    if (n_pivots < target_pivots) {
      std::size_t pos = n_pivots++;
      while (pos > 0u && da < pivot_d[pos - 1u]) {
        pivots[pos] = pivots[pos - 1u];
        pivot_d[pos] = pivot_d[pos - 1u];
        --pos;
      }
      pivots[pos] = a;
      pivot_d[pos] = da;
    } else if (da < pivot_d[target_pivots - 1u]) {
      std::size_t pos = target_pivots - 1u;
      while (pos > 0u && da < pivot_d[pos - 1u]) {
        pivots[pos] = pivots[pos - 1u];
        pivot_d[pos] = pivot_d[pos - 1u];
        --pos;
      }
      pivots[pos] = a;
      pivot_d[pos] = da;
    }
  }

  std::fill(cell_w.begin(), cell_w.begin() + static_cast<std::ptrdiff_t>(m), 1.0);
  for (std::size_t pi = 0; pi < n_pivots; ++pi) {
    const std::size_t p = pivots[pi];
    for (std::size_t a = 0; a < m; ++a) {
      if (a == p || cell_w[a] <= kDeadThreshold) continue;
      cell_w[a] *= pair_s_ab(a, p);
    }
  }

  // Stage 2: finish exact products over non-pivot images only for surviving images.
  double max_p = 0.0;
  for (std::size_t a = 0; a < m; ++a) {
    double pa = cell_w[a];
    if (pa <= kDeadThreshold) {
      cell_w[a] = 0.0;
      continue;
    }
    if (a < m_base) {
      const double ra = dists[a];
      const double* inv_row = cluster.inv_rab.data() + a * m_base;
      const double* adj_row = cluster.pair_a_adj.data() + a * m_base;
      for (std::size_t b = 0; b < m_base; ++b) {
        if (b == a) continue;
        bool is_piv = false;
        for (std::size_t pi = 0; pi < n_pivots; ++pi) {
          if (b == pivots[pi]) {
            is_piv = true;
            break;
          }
        }
        if (is_piv) continue;
        const double inv_rab = inv_row[b];
        if (inv_rab == 0.0) continue;
        const double mu = (ra - dists[b]) * inv_rab;
        if (mu <= -1.0) continue;
        if (mu >= 1.0) {
          pa = 0.0;
          break;
        }
        const double nu = mu + adj_row[b] * (1.0 - mu * mu);
        pa *= std::clamp(becke_step(nu, iters), 0.0, 1.0);
        if (pa <= kDeadThreshold) {
          pa = 0.0;
          break;
        }
      }
      if (extra_owner && pa > kDeadThreshold) {
        bool extra_is_piv = false;
        for (std::size_t pi = 0; pi < n_pivots; ++pi) {
          if (pivots[pi] == m_base) {
            extra_is_piv = true;
            break;
          }
        }
        if (!extra_is_piv) {
          pa *= pair_s_ab(a, m_base);
          if (pa <= kDeadThreshold) pa = 0.0;
        }
      }
    } else {
      for (std::size_t b = 0; b < m_base; ++b) {
        bool is_piv = false;
        for (std::size_t pi = 0; pi < n_pivots; ++pi) {
          if (b == pivots[pi]) {
            is_piv = true;
            break;
          }
        }
        if (is_piv) continue;
        pa *= pair_s_ab(m_base, b);
        if (pa <= kDeadThreshold) {
          pa = 0.0;
          break;
        }
      }
    }
    cell_w[a] = pa;
    if (pa > max_p) max_p = pa;
  }

  // Require max_p >= 1e-12 so kDeadThreshold / max_p <= 1e-18 (strictly below FP64 epsilon).
  if (max_p >= 1.0e-12 && std::isfinite(max_p)) {
    double p_sum = 0.0;
    for (std::size_t a = 0; a < m; ++a) p_sum += cell_w[a];
    if (!(p_sum > 0.0) || !std::isfinite(p_sum)) return false;
    const double inv_p_sum = 1.0 / p_sum;
    for (std::size_t a = 0; a < m; ++a) cell_w[a] *= inv_p_sum;
    return true;
  }

  // Exact log-space fallback for extreme near-degenerate geometries where max_p < 1e-12.
  std::fill(scratch_log.begin(), scratch_log.begin() + static_cast<std::ptrdiff_t>(m), 0.0);
  for (std::size_t a = 0; a < m_base; ++a) {
    const double ra = dists[a];
    const double* inv_row = cluster.inv_rab.data() + a * m_base;
    const double* adj_row = cluster.pair_a_adj.data() + a * m_base;
    for (std::size_t b = 0; b < a; ++b) {
      const double inv_rab = inv_row[b];
      if (inv_rab == 0.0) continue;
      const double mu = std::clamp((ra - dists[b]) * inv_rab, -1.0, 1.0);
      const double nu = mu + adj_row[b] * (1.0 - mu * mu);
      const double s_ab = std::clamp(becke_step(nu, iters), 0.0, 1.0);
      scratch_log[a] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
      scratch_log[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
    }
  }
  if (extra_owner) {
    for (std::size_t b = 0; b < m_base; ++b) {
      const double s_ab = pair_s_ab(m_base, b);
      scratch_log[m_base] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
      scratch_log[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
    }
  }
  double max_logp = -std::numeric_limits<double>::infinity();
  for (std::size_t a = 0; a < m; ++a) max_logp = std::max(max_logp, scratch_log[a]);
  if (!std::isfinite(max_logp) || max_logp < -1.0e200) return false;
  double p_sum = 0.0;
  for (std::size_t a = 0; a < m; ++a) {
    const double shift = scratch_log[a] - max_logp;
    cell_w[a] = (shift > -700.0) ? std::exp(shift) : 0.0;
    p_sum += cell_w[a];
  }
  if (!(p_sum > 0.0) || !std::isfinite(p_sum)) return false;
  const double inv_p_sum = 1.0 / p_sum;
  for (std::size_t a = 0; a < m; ++a) cell_w[a] *= inv_p_sum;
  return true;
}

}  // namespace

namespace detail {

bool build_periodic_becke_cluster(const core::PeriodicCell& cell, const core::System& system,
                                  const GridSpec& spec, PeriodicBeckeCluster& cluster,
                                  std::string& error) {
  const std::size_t nat = system.atoms.size();
  cluster = {};
  cluster.nat = nat;
  cluster.wrapped_atoms.resize(nat);
  for (std::size_t i = 0; i < nat; ++i) {
    cluster.wrapped_atoms[i] = wrap_into_centered_cell(cell, system.atoms[i].position);
  }
  cluster.a_adj_atom.assign(nat * nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    const unsigned zi = static_cast<unsigned>(system.atoms[i].atomic_number);
    for (std::size_t j = 0; j < nat; ++j) {
      if (i == j) continue;
      const unsigned zj = static_cast<unsigned>(system.atoms[j].atomic_number);
      cluster.a_adj_atom[i * nat + j] = grid_radius_adjustment(spec, zi, zj);
    }
  }

  std::array<std::int32_t, 3> bounds{};
  if (!cell.direct_search_bounds(kBeckeClusterRadiusBohr, 0.5, bounds, error)) {
    return false;
  }
  const int bx = std::max<int>(1, bounds[0]);
  const int by = std::max<int>(1, bounds[1]);
  const int bz = std::max<int>(1, bounds[2]);
  const double r_cut_sq = kBeckeClusterRadiusBohr * kBeckeClusterRadiusBohr;

  for (int nx = -bx; nx <= bx; ++nx) {
    for (int ny = -by; ny <= by; ++ny) {
      for (int nz = -bz; nz <= bz; ++nz) {
        const auto t = cell.fractional_to_cartesian(
            {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
        const double t2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        const bool in_nearest = (std::abs(nx) <= 1 && std::abs(ny) <= 1 && std::abs(nz) <= 1);
        if (!in_nearest && t2 > r_cut_sq) continue;
        for (std::size_t j = 0; j < nat; ++j) {
          cluster.images.push_back(
              {j,
               {cluster.wrapped_atoms[j][0] + t[0], cluster.wrapped_atoms[j][1] + t[1],
                cluster.wrapped_atoms[j][2] + t[2]}});
        }
      }
    }
  }

  const std::size_t m = cluster.images.size();
  cluster.rab.assign(m * m, 0.0);
  cluster.inv_rab.assign(m * m, 0.0);
  cluster.inv_rab2.assign(m * m, 0.0);
  cluster.rab_vec.assign(3u * m * m, 0.0);
  cluster.pair_a_adj.assign(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    const auto& pa = cluster.images[a].pos;
    const std::size_t ata = cluster.images[a].atom;
    for (std::size_t b = 0; b < m; ++b) {
      if (a == b) continue;
      const auto& pb = cluster.images[b].pos;
      const double dx = pa[0] - pb[0];
      const double dy = pa[1] - pb[1];
      const double dz = pa[2] - pb[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      const double d = std::sqrt(d2);
      const std::size_t idx = a * m + b;
      cluster.rab[idx] = d;
      if (d > kZeroDistEps) {
        cluster.inv_rab[idx] = 1.0 / d;
        cluster.inv_rab2[idx] = 1.0 / d2;
      }
      cluster.rab_vec[3u * idx] = dx;
      cluster.rab_vec[3u * idx + 1u] = dy;
      cluster.rab_vec[3u * idx + 2u] = dz;
      cluster.pair_a_adj[idx] = cluster.a_adj_atom[ata * nat + cluster.images[b].atom];
    }
  }
  return true;
}

/** Compute Cartesian monomial powers dx^k, dy^k, dz^k for k = 0..l without
 * fixed-size stack overflow for high angular momentum (l >= 6). Uses inline
 * storage for l < kInlineCapacity and falls back to heap storage beyond that.
 */
struct CartesianPowers {
  static constexpr unsigned kInlineCapacity = 16u;
  double inline_buf[3u * kInlineCapacity];
  std::vector<double> heap_buf;
  double* px{nullptr};
  double* py{nullptr};
  double* pz{nullptr};

  void compute(unsigned l, double dx, double dy, double dz) {
    const std::size_t stride = static_cast<std::size_t>(l) + 1u;
    if (stride <= kInlineCapacity) {
      px = inline_buf;
      py = inline_buf + kInlineCapacity;
      pz = inline_buf + 2u * kInlineCapacity;
    } else {
      if (heap_buf.size() < 3u * stride) heap_buf.resize(3u * stride);
      px = heap_buf.data();
      py = heap_buf.data() + stride;
      pz = heap_buf.data() + 2u * stride;
    }
    px[0] = 1.0;
    py[0] = 1.0;
    pz[0] = 1.0;
    for (unsigned k = 1u; k <= l; ++k) {
      px[k] = px[k - 1u] * dx;
      py[k] = py[k - 1u] * dy;
      pz[k] = pz[k - 1u] * dz;
    }
  }
};

std::vector<PeriodicGridShell> prepare_periodic_grid_shells(const core::System& system,
                                                            double screening,
                                                            std::size_t& total_ao) {
  std::vector<PeriodicGridShell> out;
  out.reserve(system.shells.size());
  total_ao = 0;
  const double log_tol = std::max(1.0, -std::log(std::max(screening, 1.0e-16)) + 4.0);
  for (const core::Shell& shell : system.shells) {
    PeriodicGridShell info;
    info.atom_index = shell.atom_index;
    info.l = shell.angular_momentum;
    info.center = system.atoms[shell.atom_index].position;
    info.primitives = shell.primitives;
    info.min_exponent = std::numeric_limits<double>::infinity();
    for (const auto& pr : shell.primitives) {
      if (pr.exponent < info.min_exponent) info.min_exponent = pr.exponent;
    }
    info.cutoff_radius_sq = log_tol / std::max(info.min_exponent, 1.0e-6);
    info.cart_components = molecule::cartesian_components(info.l);
    const std::size_t ncart = info.cart_components.size();
    const auto expansions = molecule::ao_expansions(info.l, system.basis_representation);
    info.ao_begin = total_ao;
    info.ao_count = expansions.size();
    total_ao += info.ao_count;
    info.cart_to_ao.assign(info.ao_count * ncart, 0.0);
    for (std::size_t a = 0; a < info.ao_count; ++a) {
      for (const auto& term : expansions[a]) {
        const double norm = molecule::cartesian_component_normalization(term.component);
        for (std::size_t c = 0; c < ncart; ++c) {
          if (info.cart_components[c] == term.component) {
            info.cart_to_ao[a * ncart + c] += term.coefficient * norm;
            break;
          }
        }
      }
    }
    out.push_back(std::move(info));
  }
  return out;
}

/** Build a periodic Becke unit-cell quadrature grid by partitioning atomic
 * Treutler-Ahlrichs/Lebedev quadrature rules across periodic atom images. */
bool build_periodic_becke_grid(const core::PeriodicCell& cell, const core::System& system,
                               const GridSpec& spec, unsigned level, PeriodicUnitCellGrid& grid,
                               std::string& error) {
  const std::size_t nat = system.atoms.size();
  if (nat == 0u) {
    error = "periodic Becke grid requires at least one atom";
    return false;
  }

  PeriodicBeckeCluster cluster;
  if (!build_periodic_becke_cluster(cell, system, spec, cluster, error)) {
    return false;
  }
  const std::size_t m_base = cluster.images.size();

  // Precompute atomic quadrature rules per unique atomic number.
  std::vector<std::vector<std::array<double, 4>>> atom_rules(nat);
  std::size_t est_points = 0;
  for (std::size_t i = 0; i < nat; ++i) {
    atom_rules[i] =
        treutler_atomic_rule(static_cast<unsigned>(system.atoms[i].atomic_number), level);
    est_points += atom_rules[i].size();
  }

  // Flatten (owner, pt) descriptors for deterministic parallel Becke partitioning.
  struct RawGridPoint {
    std::size_t owner{};
    std::array<double, 4> pt{};
  };
  std::vector<RawGridPoint> raw_points;
  raw_points.reserve(est_points);
  for (std::size_t owner = 0; owner < nat; ++owner) {
    for (const auto& pt : atom_rules[owner]) {
      raw_points.push_back({owner, pt});
    }
  }

  const unsigned iters = spec.partition_iterations == 0u ? 3u : spec.partition_iterations;
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads = static_cast<unsigned>(std::min<std::size_t>(
      std::min(hw, 32u), std::max<std::size_t>(1u, raw_points.size() / 256u)));

  std::vector<std::vector<double>> tls_points(nthreads);
  std::vector<std::vector<double>> tls_weights(nthreads);
  std::vector<std::vector<std::uint32_t>> tls_owners(nthreads);
  std::vector<std::vector<double>> tls_owner_shifted(nthreads);

  auto worker = [&](unsigned tid) {
    const std::size_t n = raw_points.size();
    const std::size_t begin = (n * tid) / nthreads;
    const std::size_t end = (n * (tid + 1u)) / nthreads;
    auto& out_pts = tls_points[tid];
    auto& out_wts = tls_weights[tid];
    auto& out_own = tls_owners[tid];
    auto& out_osh = tls_owner_shifted[tid];
    out_pts.reserve(3u * (end - begin));
    out_wts.reserve(end - begin);
    out_own.reserve(end - begin);
    out_osh.reserve(3u * (end - begin));

    std::vector<double> dists(m_base + 1u, 0.0);
    std::vector<double> cell_w(m_base + 1u, 0.0);
    std::vector<double> cell_p(m_base + 1u, 0.0);

    for (std::size_t idx = begin; idx < end; ++idx) {
      const std::size_t owner = raw_points[idx].owner;
      const auto& pt = raw_points[idx].pt;
      const auto& owner_pos = cluster.wrapped_atoms[owner];
      const double rx = owner_pos[0] + pt[0];
      const double ry = owner_pos[1] + pt[1];
      const double rz = owner_pos[2] + pt[2];
      const double r_owner = std::sqrt(pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]);

      // Shift r into the centered unit cell [-0.5, 0.5)^3 by integer lattice
      // translation T_shift; the owner image shifts by the exact same -T_shift.
      const auto frac = cell.cartesian_to_fractional({rx, ry, rz});
      const double sx = std::round(frac[0]);
      const double sy = std::round(frac[1]);
      const double sz = std::round(frac[2]);
      const auto shift_cart = cell.fractional_to_cartesian({sx, sy, sz});
      const std::array<double, 3> r_wrapped{rx - shift_cart[0], ry - shift_cart[1],
                                            rz - shift_cart[2]};
      const std::array<double, 3> owner_shifted{
          owner_pos[0] - shift_cart[0], owner_pos[1] - shift_cart[1], owner_pos[2] - shift_cart[2]};

      std::size_t owner_local_idx = std::numeric_limits<std::size_t>::max();
      for (std::size_t a = 0; a < m_base; ++a) {
        const auto& im = cluster.images[a];
        const double dx = r_wrapped[0] - im.pos[0];
        const double dy = r_wrapped[1] - im.pos[1];
        const double dz = r_wrapped[2] - im.pos[2];
        dists[a] = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (owner_local_idx == std::numeric_limits<std::size_t>::max() && im.atom == owner) {
          const double odx = im.pos[0] - owner_shifted[0];
          const double ody = im.pos[1] - owner_shifted[1];
          const double odz = im.pos[2] - owner_shifted[2];
          if (odx * odx + ody * ody + odz * odz < 1.0e-18) {
            owner_local_idx = a;
          }
        }
      }
      const bool extra_owner = (owner_local_idx == std::numeric_limits<std::size_t>::max());
      if (extra_owner) {
        owner_local_idx = m_base;
        dists[m_base] = r_owner;
      }

      if (!evaluate_periodic_becke_weights(cluster, dists, extra_owner, owner, owner_shifted, iters,
                                           cell_w, cell_p)) {
        continue;
      }
      const double w_becke = cell_w[owner_local_idx];
      const double w_tot = pt[3] * w_becke;
      // Preserve negative weights present in high-order Lebedev angular rules.
      if (std::abs(w_tot) <= kBeckeWeightFloor) continue;

      out_pts.push_back(r_wrapped[0]);
      out_pts.push_back(r_wrapped[1]);
      out_pts.push_back(r_wrapped[2]);
      out_wts.push_back(w_tot);
      out_own.push_back(static_cast<std::uint32_t>(owner));
      out_osh.push_back(owner_shifted[0]);
      out_osh.push_back(owner_shifted[1]);
      out_osh.push_back(owner_shifted[2]);
    }
  };

  if (nthreads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    std::exception_ptr first_exc;
    std::mutex exc_mutex;
    struct ThreadJoinGuard {
      std::vector<std::thread>& ts;
      ~ThreadJoinGuard() {
        for (auto& th : ts) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{threads};
    try {
      for (unsigned tid = 0; tid < nthreads; ++tid) {
        threads.emplace_back([&, tid]() {
          try {
            worker(tid);
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
          }
        });
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
  }

  grid.points.clear();
  grid.weights.clear();
  grid.owner_atom.clear();
  grid.owner_shifted.clear();
  std::size_t total_kept = 0;
  for (const auto& wv : tls_weights) total_kept += wv.size();
  grid.points.reserve(3u * total_kept);
  grid.weights.reserve(total_kept);
  grid.owner_atom.reserve(total_kept);
  grid.owner_shifted.reserve(3u * total_kept);
  for (unsigned tid = 0; tid < nthreads; ++tid) {
    grid.points.insert(grid.points.end(), tls_points[tid].begin(), tls_points[tid].end());
    grid.weights.insert(grid.weights.end(), tls_weights[tid].begin(), tls_weights[tid].end());
    grid.owner_atom.insert(grid.owner_atom.end(), tls_owners[tid].begin(), tls_owners[tid].end());
    grid.owner_shifted.insert(grid.owner_shifted.end(), tls_owner_shifted[tid].begin(),
                              tls_owner_shifted[tid].end());
  }

  if (grid.size() == 0u) {
    error = "periodic Becke grid generated zero quadrature points";
    return false;
  }
  return true;
}

bool build_periodic_canonical_orthogonalizer(const std::vector<double>& overlap, std::size_t nbf,
                                             double lindep_threshold, std::vector<double>& x_mat,
                                             std::size_t& nmo, std::string& error) {
  const auto eig = scf::reference::symmetric_eigen(overlap, nbf);
  std::vector<std::size_t> kept;
  kept.reserve(nbf);
  for (std::size_t k = 0; k < nbf; ++k) {
    if (eig.values[k] > lindep_threshold) kept.push_back(k);
  }
  if (kept.empty()) {
    error = "periodic overlap matrix has no eigenvalues above canonical orthogonalization cutoff";
    return false;
  }
  nmo = kept.size();
  x_mat.assign(nbf * nmo, 0.0);
  for (std::size_t col = 0; col < nmo; ++col) {
    const std::size_t k = kept[col];
    const double inv_sqrt = 1.0 / std::sqrt(eig.values[k]);
    for (std::size_t row = 0; row < nbf; ++row) {
      x_mat[row * nmo + col] = eig.vectors[row * nbf + k] * inv_sqrt;
    }
  }
  return true;
}

bool solve_periodic_smeared_occupations(core::PeriodicOccupationScheme scheme,
                                        double smearing_width_eh, double nelec,
                                        const std::vector<std::vector<double>>& eps_k,
                                        const std::vector<double>& weights_k,
                                        PeriodicSmearedOccupationResult& out, std::string& error) {
  out = {};
  if (scheme == core::PeriodicOccupationScheme::Fixed) {
    error = "solve_periodic_smeared_occupations requires a smeared occupation scheme";
    return false;
  }
  if (!std::isfinite(smearing_width_eh) || !(smearing_width_eh > 0.0)) {
    error = "periodic smearing width must be finite and strictly positive";
    return false;
  }
  if (eps_k.empty() || eps_k.size() != weights_k.size()) {
    error = "periodic smeared occupation solver received mismatched k-point arrays";
    return false;
  }

  double weight_sum = 0.0;
  for (double w : weights_k) {
    if (!std::isfinite(w) || !(w > 0.0)) {
      error =
          "periodic smeared occupation solver requires finite strictly positive k-point weights";
      return false;
    }
    weight_sum += w;
  }
  if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
    error = "periodic smeared occupation solver requires positive k-point weight sum";
    return false;
  }
  std::vector<double> norm_weights(weights_k.size(), 0.0);
  for (std::size_t m = 0; m < weights_k.size(); ++m) {
    norm_weights[m] = weights_k[m] / weight_sum;
  }

  double max_electrons = 0.0;
  double min_eps = std::numeric_limits<double>::infinity();
  double max_eps = -std::numeric_limits<double>::infinity();
  for (std::size_t m = 0; m < eps_k.size(); ++m) {
    max_electrons += 2.0 * norm_weights[m] * static_cast<double>(eps_k[m].size());
    for (double e : eps_k[m]) {
      min_eps = std::min(min_eps, e);
      max_eps = std::max(max_eps, e);
    }
  }
  if (!(nelec > 0.0) || nelec > max_electrons + 1.0e-12) {
    error =
        "periodic basis has fewer linearly independent orbitals than required for target electron "
        "count";
    return false;
  }

  out.occupations_k.resize(eps_k.size());
  if (nelec >= max_electrons - 1.0e-12) {
    for (std::size_t m = 0; m < eps_k.size(); ++m) {
      out.occupations_k[m].assign(eps_k[m].size(), 2.0);
    }
    out.fermi_level = max_eps + 10.0 * smearing_width_eh;
    out.entropy_energy = 0.0;
    return true;
  }

  constexpr double kInvSqrtPi = 0.564189583547756286948079451560772585844;
  auto f_spin = [&](double x) noexcept -> double {
    switch (scheme) {
      case core::PeriodicOccupationScheme::FermiDirac:
        if (x > 40.0) return 0.0;
        if (x < -40.0) return 1.0;
        return 1.0 / (1.0 + std::exp(x));
      case core::PeriodicOccupationScheme::Gaussian:
        return 0.5 * std::erfc(x);
      case core::PeriodicOccupationScheme::MethfesselPaxton: {
        // Order-1 Methfessel-Paxton: f(x) = 0.5*erfc(x) - (1/(2*sqrt(pi)))*x*exp(-x^2).
        const double ex2 = (std::abs(x) > 30.0) ? 0.0 : std::exp(-x * x);
        return 0.5 * std::erfc(x) - 0.5 * kInvSqrtPi * x * ex2;
      }
      case core::PeriodicOccupationScheme::Fixed:
      default:
        return 0.0;
    }
  };
  auto entropy_spatial = [&](double x) noexcept -> double {
    switch (scheme) {
      case core::PeriodicOccupationScheme::FermiDirac: {
        const double f = f_spin(x);
        if (f <= 1.0e-15 || f >= 1.0 - 1.0e-15) return 0.0;
        return 2.0 * smearing_width_eh * (f * std::log(f) + (1.0 - f) * std::log(1.0 - f));
      }
      case core::PeriodicOccupationScheme::Gaussian: {
        const double ex2 = (std::abs(x) > 30.0) ? 0.0 : std::exp(-x * x);
        return -smearing_width_eh * kInvSqrtPi * ex2;
      }
      case core::PeriodicOccupationScheme::MethfesselPaxton: {
        // Variational entropy paired with order-1 MP occupation so d(E_int + E_ent)/dn = mu.
        const double ex2 = (std::abs(x) > 30.0) ? 0.0 : std::exp(-x * x);
        return smearing_width_eh * kInvSqrtPi * (x * x - 0.5) * ex2;
      }
      case core::PeriodicOccupationScheme::Fixed:
      default:
        return 0.0;
    }
  };

  const double inv_sigma = 1.0 / smearing_width_eh;
  auto count_electrons = [&](double mu) noexcept -> double {
    double total = 0.0;
    for (std::size_t m = 0; m < eps_k.size(); ++m) {
      const double w2 = 2.0 * norm_weights[m];
      for (double e : eps_k[m]) {
        total += w2 * f_spin((e - mu) * inv_sigma);
      }
    }
    return total;
  };

  double lo = min_eps - 10.0 * smearing_width_eh;
  double hi = max_eps + 10.0 * smearing_width_eh;
  for (int expand = 0; expand < 64 && count_electrons(lo) > nelec; ++expand) {
    lo -= 20.0 * smearing_width_eh;
  }
  for (int expand = 0; expand < 64 && count_electrons(hi) < nelec; ++expand) {
    hi += 20.0 * smearing_width_eh;
  }
  if (count_electrons(lo) > nelec || count_electrons(hi) < nelec) {
    error = "failed to bracket chemical potential for periodic smeared occupations";
    return false;
  }

  // Require dN/dmu >= 0 when terminating early on |N(mu) - N_target| <= tol.
  // First-order Methfessel-Paxton is non-monotonic in gaps wider than
  // ~2*sqrt(3/2)*sigma and can possess an unstable negative-slope root
  // (dN/dmu < 0) right at the initial bracket midpoint; full bisection repels
  // from negative-slope roots and converges to a thermodynamically stable root.
  auto dcount_dmu = [&](double mu) noexcept -> double {
    double deriv = 0.0;
    for (std::size_t m = 0; m < eps_k.size(); ++m) {
      const double w2 = 2.0 * norm_weights[m] * inv_sigma;
      for (double e : eps_k[m]) {
        const double x = (e - mu) * inv_sigma;
        switch (scheme) {
          case core::PeriodicOccupationScheme::FermiDirac: {
            const double f = f_spin(x);
            deriv += w2 * f * (1.0 - f);
            break;
          }
          case core::PeriodicOccupationScheme::Gaussian: {
            const double ex2 = (std::abs(x) > 30.0) ? 0.0 : std::exp(-x * x);
            deriv += w2 * kInvSqrtPi * ex2;
            break;
          }
          case core::PeriodicOccupationScheme::MethfesselPaxton: {
            // -df_1/dx = (1.5 - x^2) * exp(-x^2) / sqrt(pi).
            const double ex2 = (std::abs(x) > 30.0) ? 0.0 : std::exp(-x * x);
            deriv += w2 * kInvSqrtPi * (1.5 - x * x) * ex2;
            break;
          }
          case core::PeriodicOccupationScheme::Fixed:
          default:
            break;
        }
      }
    }
    return deriv;
  };

  const double nelec_tol = 1.0e-12 * std::max(1.0, nelec);
  double mu = 0.5 * (lo + hi);
  bool root_converged = false;
  for (int it = 0; it < 200; ++it) {
    mu = 0.5 * (lo + hi);
    const double n_mid = count_electrons(mu);
    if (std::abs(n_mid - nelec) <= nelec_tol && dcount_dmu(mu) >= 0.0) {
      root_converged = true;
      break;
    }
    if (n_mid < nelec) {
      lo = mu;
    } else {
      hi = mu;
    }
    if (std::abs(hi - lo) <=
        4.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(mu))) {
      break;
    }
  }
  if (!root_converged) {
    mu = 0.5 * (lo + hi);
  }
  const double n_final = count_electrons(mu);
  if (std::abs(n_final - nelec) > 1.0e-10 * std::max(1.0, nelec)) {
    error = "periodic smeared occupation root-finder did not achieve electron conservation";
    return false;
  }

  double entropy = 0.0;
  for (std::size_t m = 0; m < eps_k.size(); ++m) {
    out.occupations_k[m].resize(eps_k[m].size());
    const double wk = norm_weights[m];
    for (std::size_t i = 0; i < eps_k[m].size(); ++i) {
      const double x = (eps_k[m][i] - mu) * inv_sigma;
      out.occupations_k[m][i] = 2.0 * f_spin(x);
      entropy += wk * entropy_spatial(x);
    }
  }
  out.fermi_level = mu;
  out.entropy_energy = entropy;
  return true;
}

bool solve_periodic_smeared_spin_occupations(core::PeriodicOccupationScheme scheme,
                                             double smearing_width_eh, double n_spin,
                                             const std::vector<std::vector<double>>& eps_k,
                                             const std::vector<double>& weights_k,
                                             PeriodicSmearedOccupationResult& out,
                                             std::string& error) {
  out = {};
  if (eps_k.empty() || eps_k.size() != weights_k.size()) {
    error = "periodic smeared spin occupation solver requires matching k-point eigenvalues";
    return false;
  }
  if (!std::isfinite(n_spin) || n_spin < -1.0e-12) {
    error = "periodic smeared spin occupation solver requires nonnegative spin electrons";
    return false;
  }
  if (n_spin <= 1.0e-14) {
    out.occupations_k.resize(eps_k.size());
    double min_eps = std::numeric_limits<double>::infinity();
    for (std::size_t m = 0; m < eps_k.size(); ++m) {
      out.occupations_k[m].assign(eps_k[m].size(), 0.0);
      for (double e : eps_k[m]) min_eps = std::min(min_eps, e);
    }
    out.fermi_level = std::isfinite(min_eps) ? (min_eps - 10.0 * smearing_width_eh) : 0.0;
    out.entropy_energy = 0.0;
    return true;
  }
  if (!solve_periodic_smeared_occupations(scheme, smearing_width_eh, 2.0 * n_spin, eps_k, weights_k,
                                          out, error)) {
    return false;
  }
  for (auto& occ_m : out.occupations_k) {
    for (double& f : occ_m) f *= 0.5;
  }
  out.entropy_energy *= 0.5;
  return true;
}

}  // namespace detail

namespace {

/** Evaluate periodic Bloch-sum AO values and Cartesian gradients on a tile of
 * wrapped points. Outputs are [point x nbf] for val, gx, gy, gz. */
void evaluate_periodic_ao_tile(const core::PeriodicCell& cell,
                               const std::vector<PeriodicGridShell>& shells,
                               const std::vector<core::LatticeTranslation>& trans,
                               const double* pts, std::size_t npt, std::size_t nbf,
                               std::vector<double>& val, std::vector<double>& gx,
                               std::vector<double>& gy, std::vector<double>& gz) {
  val.assign(npt * nbf, 0.0);
  gx.assign(npt * nbf, 0.0);
  gy.assign(npt * nbf, 0.0);
  gz.assign(npt * nbf, 0.0);
  if (npt == 0u || shells.empty()) return;

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads = static_cast<unsigned>(
      std::min<std::size_t>(std::min(hw, 32u), std::max<std::size_t>(1u, npt / 256u)));

  auto worker = [&](unsigned tid) {
    const std::size_t begin = (npt * tid) / nthreads;
    const std::size_t end = (npt * (tid + 1u)) / nthreads;
    std::vector<double> c_val;
    std::vector<double> c_gx;
    std::vector<double> c_gy;
    std::vector<double> c_gz;

    for (const auto& sh : shells) {
      const std::size_t ncart = sh.cart_components.size();
      c_val.resize(ncart);
      c_gx.resize(ncart);
      c_gy.resize(ncart);
      c_gz.resize(ncart);
      const double tr_break_sq = (std::sqrt(sh.cutoff_radius_sq) + half_diag) *
                                 (std::sqrt(sh.cutoff_radius_sq) + half_diag);

      for (std::size_t ip = begin; ip < end; ++ip) {
        const std::array<double, 3> r{pts[3u * ip], pts[3u * ip + 1u], pts[3u * ip + 2u]};
        const auto base_d = min_image_displacement(cell, r, sh.center);
        std::fill(c_val.begin(), c_val.end(), 0.0);
        std::fill(c_gx.begin(), c_gx.end(), 0.0);
        std::fill(c_gy.begin(), c_gy.end(), 0.0);
        std::fill(c_gz.begin(), c_gz.end(), 0.0);
        bool any_hit = false;

        for (const auto& tr : trans) {
          if (tr.norm_squared > tr_break_sq) break;
          const double dx = base_d[0] - tr.vector[0];
          const double dy = base_d[1] - tr.vector[1];
          const double dz = base_d[2] - tr.vector[2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > sh.cutoff_radius_sq) continue;

          double rad = 0.0;
          double drad_factor = 0.0;
          for (const auto& pr : sh.primitives) {
            const double e = pr.coefficient * std::exp(-pr.exponent * r2);
            rad += e;
            drad_factor += (-2.0 * pr.exponent) * e;
          }
          if (rad == 0.0 && drad_factor == 0.0) continue;
          any_hit = true;

          detail::CartesianPowers powers;
          powers.compute(sh.l, dx, dy, dz);
          const double* px = powers.px;
          const double* py = powers.py;
          const double* pz = powers.pz;

          for (std::size_t c = 0; c < ncart; ++c) {
            const auto& lc = sh.cart_components[c];
            const unsigned lx = lc[0];
            const unsigned ly = lc[1];
            const unsigned lz = lc[2];
            const double poly = px[lx] * py[ly] * pz[lz];
            c_val[c] += poly * rad;

            const double dpx =
                (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
            const double dpy =
                (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
            const double dpz =
                (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;

            c_gx[c] += dpx * rad + poly * dx * drad_factor;
            c_gy[c] += dpy * rad + poly * dy * drad_factor;
            c_gz[c] += dpz * rad + poly * dz * drad_factor;
          }
        }

        if (!any_hit) continue;
        double* v_dst = val.data() + ip * nbf + sh.ao_begin;
        double* x_dst = gx.data() + ip * nbf + sh.ao_begin;
        double* y_dst = gy.data() + ip * nbf + sh.ao_begin;
        double* z_dst = gz.data() + ip * nbf + sh.ao_begin;
        for (std::size_t a = 0; a < sh.ao_count; ++a) {
          double vv = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
          for (std::size_t c = 0; c < ncart; ++c) {
            const double w = sh.cart_to_ao[a * ncart + c];
            if (w == 0.0) continue;
            vv += w * c_val[c];
            vx += w * c_gx[c];
            vy += w * c_gy[c];
            vz += w * c_gz[c];
          }
          v_dst[a] = vv;
          x_dst[a] = vx;
          y_dst[a] = vy;
          z_dst[a] = vz;
        }
      }
    }
  };

  if (nthreads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    std::exception_ptr first_exc;
    std::mutex exc_mutex;
    struct ThreadJoinGuard {
      std::vector<std::thread>& ts;
      ~ThreadJoinGuard() {
        for (auto& th : ts) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{threads};
    try {
      for (unsigned tid = 0; tid < nthreads; ++tid) {
        threads.emplace_back([&, tid]() {
          try {
            worker(tid);
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
          }
        });
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
  }
}

/** Optional bounded cache of precomputed periodic AO values/gradients across
 * the full unit-cell grid to avoid recomputing Bloch sums every SCF iteration. */
struct PeriodicAoGridCache {
  bool populated{false};
  std::vector<double> val;
  std::vector<double> gx;
  std::vector<double> gy;
  std::vector<double> gz;
};

/** Integrate periodic semilocal XC (PBE or r2SCAN) energy and matrix V_xc over
 * periodic AO values/gradients using shared compiler-owned point evaluators. */
bool integrate_periodic_pbe_rks(const core::PeriodicCell& cell,
                                const std::vector<PeriodicGridShell>& shells,
                                const std::vector<core::LatticeTranslation>& ao_trans,
                                const PeriodicUnitCellGrid& grid, std::size_t nbf,
                                const PeriodicAoGridCache& ao_cache,
                                const std::vector<double>& density, PeriodicXcFunctional functional,
                                double& exc_out, double& electrons_out,
                                std::vector<double>& vxc_out, std::string& error) {
  exc_out = 0.0;
  electrons_out = 0.0;
  vxc_out.assign(nbf * nbf, 0.0);

  const bool is_r2scan = (functional == PeriodicXcFunctional::R2scan);
  std::vector<double> phi, dphix, dphiy, dphiz;
  std::vector<double> d_phi(kXcTilePoints * nbf, 0.0);
  std::vector<double> d_gx(is_r2scan ? kXcTilePoints * nbf : 0u, 0.0);
  std::vector<double> d_gy(is_r2scan ? kXcTilePoints * nbf : 0u, 0.0);
  std::vector<double> d_gz(is_r2scan ? kXcTilePoints * nbf : 0u, 0.0);

  const std::size_t npts = grid.size();
  for (std::size_t offset = 0; offset < npts; offset += kXcTilePoints) {
    const std::size_t count = std::min(kXcTilePoints, npts - offset);
    const double* tile_phi = nullptr;
    const double* tile_gx = nullptr;
    const double* tile_gy = nullptr;
    const double* tile_gz = nullptr;
    if (ao_cache.populated) {
      const std::size_t base = offset * nbf;
      tile_phi = ao_cache.val.data() + base;
      tile_gx = ao_cache.gx.data() + base;
      tile_gy = ao_cache.gy.data() + base;
      tile_gz = ao_cache.gz.data() + base;
    } else {
      evaluate_periodic_ao_tile(cell, shells, ao_trans, grid.points.data() + 3u * offset, count,
                                nbf, phi, dphix, dphiy, dphiz);
      tile_phi = phi.data();
      tile_gx = dphix.data();
      tile_gy = dphiy.data();
      tile_gz = dphiz.data();
    }

    // Contract X[g, mu] = sum_nu D[mu, nu] * phi[g, nu] (and D * grad(phi) for meta-GGA).
    for (std::size_t g = 0; g < count; ++g) {
      const double* pg = tile_phi + g * nbf;
      double* xg = d_phi.data() + g * nbf;
      if (is_r2scan) {
        const double* gxg = tile_gx + g * nbf;
        const double* gyg = tile_gy + g * nbf;
        const double* gzg = tile_gz + g * nbf;
        double* yxg = d_gx.data() + g * nbf;
        double* yyg = d_gy.data() + g * nbf;
        double* yzg = d_gz.data() + g * nbf;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double* drow = density.data() + mu * nbf;
          double acc = 0.0, ax = 0.0, ay = 0.0, az = 0.0;
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            const double d = drow[nu];
            acc += d * pg[nu];
            ax += d * gxg[nu];
            ay += d * gyg[nu];
            az += d * gzg[nu];
          }
          xg[mu] = acc;
          yxg[mu] = ax;
          yyg[mu] = ay;
          yzg[mu] = az;
        }
      } else {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double* drow = density.data() + mu * nbf;
          double acc = 0.0;
          for (std::size_t nu = 0; nu < nbf; ++nu) acc += drow[nu] * pg[nu];
          xg[mu] = acc;
        }
      }
    }

    for (std::size_t g = 0; g < count; ++g) {
      const double wg = grid.weights[offset + g];
      const double* pg = tile_phi + g * nbf;
      const double* gx = tile_gx + g * nbf;
      const double* gy = tile_gy + g * nbf;
      const double* gz = tile_gz + g * nbf;
      const double* xg = d_phi.data() + g * nbf;

      double rho = 0.0;
      double grx = 0.0, gry = 0.0, grz = 0.0;
      double tau_tot = 0.0;
      if (is_r2scan) {
        const double* yxg = d_gx.data() + g * nbf;
        const double* yyg = d_gy.data() + g * nbf;
        const double* yzg = d_gz.data() + g * nbf;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double xm = xg[mu];
          rho += xm * pg[mu];
          grx += xm * gx[mu];
          gry += xm * gy[mu];
          grz += xm * gz[mu];
          tau_tot += yxg[mu] * gx[mu] + yyg[mu] * gy[mu] + yzg[mu] * gz[mu];
        }
        tau_tot *= 0.5;
      } else {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double xm = xg[mu];
          rho += xm * pg[mu];
          grx += xm * gx[mu];
          gry += xm * gy[mu];
          grz += xm * gz[mu];
        }
      }
      grx *= 2.0;
      gry *= 2.0;
      grz *= 2.0;

      // Guard tiny numerical negative density/tau residue from finite precision.
      if (rho < 0.0 && rho > -1.0e-12) {
        rho = 0.0;
        grx = gry = grz = 0.0;
        tau_tot = 0.0;
      }
      if (rho < 0.0 || !std::isfinite(rho)) {
        error = "periodic RKS quadrature encountered negative or non-finite density";
        return false;
      }
      if (is_r2scan) {
        if (tau_tot < 0.0 && tau_tot > -1.0e-12) tau_tot = 0.0;
        if (tau_tot < 0.0 || !std::isfinite(tau_tot)) {
          error = "periodic r2SCAN quadrature encountered negative or non-finite kinetic density";
          return false;
        }
      }
      electrons_out += wg * rho;
      if (rho == 0.0) continue;

      const double rho_spin[2]{0.5 * rho, 0.5 * rho};
      const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                   {0.5 * grx, 0.5 * gry, 0.5 * grz}};
      double exc_pt = 0.0;
      double v_r = 0.0, v_gx = 0.0, v_gy = 0.0, v_gz = 0.0, v_t = 0.0;
      if (is_r2scan) {
        const double tau_spin[2]{0.5 * tau_tot, 0.5 * tau_tot};
        try {
          const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          v_r = wg * val.rho[0];
          v_gx = wg * val.gradient[0][0];
          v_gy = wg * val.gradient[0][1];
          v_gz = wg * val.gradient[0][2];
          v_t = wg * val.kinetic[0];
        } catch (const std::exception& exc) {
          error = std::string("shared r2SCAN XC evaluator failed: ") + exc.what();
          return false;
        }
      } else {
        // Shared compiler-owned PBE/PBE0 XC evaluator (zero functional duplication).
        const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
        const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
        if (!val.valid) {
          error = "shared PBE XC point evaluator rejected periodic density feature";
          return false;
        }
        exc_pt = val.energy;
        v_r = wg * val.rho[0];
        v_gx = wg * val.gradient[0][0];
        v_gy = wg * val.gradient[0][1];
        v_gz = wg * val.gradient[0][2];
      }
      exc_out += wg * exc_pt;

      // Symmetric Vxc accumulation: v_r * phi_mu * phi_nu + v_g . (phi_mu grad_nu + grad_mu
      // phi_nu) + v_t * (grad_mu . grad_nu).
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double pm = pg[mu];
        const double gxm = gx[mu], gym = gy[mu], gzm = gz[mu];
        const double gm = v_gx * gxm + v_gy * gym + v_gz * gzm;
        const double c_phi = v_r * pm + gm;
        double* vrow = vxc_out.data() + mu * nbf;
        if (is_r2scan && v_t != 0.0) {
          for (std::size_t nu = 0; nu <= mu; ++nu) {
            const double gn = v_gx * gx[nu] + v_gy * gy[nu] + v_gz * gz[nu];
            vrow[nu] +=
                c_phi * pg[nu] + pm * gn + v_t * (gxm * gx[nu] + gym * gy[nu] + gzm * gz[nu]);
          }
        } else {
          for (std::size_t nu = 0; nu <= mu; ++nu) {
            const double gn = v_gx * gx[nu] + v_gy * gy[nu] + v_gz * gz[nu];
            vrow[nu] += c_phi * pg[nu] + pm * gn;
          }
        }
      }
    }
  }

  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu < mu; ++nu) {
      vxc_out[nu * nbf + mu] = vxc_out[mu * nbf + nu];
    }
  }
  return true;
}

/** Solve F C = S C e in canonical orthogonalized subspace X [nbf x nmo]. */
void solve_canonical_roothaan(const std::vector<double>& fock, const std::vector<double>& x_mat,
                              std::size_t nbf, std::size_t nmo,
                              std::vector<double>& orbital_energies,
                              std::vector<double>& coefficients) {
  // T = F * X  [nbf x nmo]
  std::vector<double> fx(nbf * nmo, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    const double* frow = fock.data() + i * nbf;
    double* trow = fx.data() + i * nmo;
    for (std::size_t k = 0; k < nbf; ++k) {
      const double fik = frow[k];
      if (fik == 0.0) continue;
      const double* xrow = x_mat.data() + k * nmo;
      for (std::size_t j = 0; j < nmo; ++j) trow[j] += fik * xrow[j];
    }
  }
  // F' = X^T * (F * X)  [nmo x nmo]
  scf::reference::Matrix f_prime(nmo * nmo, 0.0);
  for (std::size_t i = 0; i < nmo; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf; ++k) acc += x_mat[k * nmo + i] * fx[k * nmo + j];
      f_prime[i * nmo + j] = acc;
      f_prime[j * nmo + i] = acc;
    }
  }
  const auto eig = scf::reference::symmetric_eigen(std::move(f_prime), nmo);
  orbital_energies = eig.values;

  // C = X * C'  [nbf x nmo]
  coefficients.assign(nbf * nmo, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    const double* xrow = x_mat.data() + i * nmo;
    double* crow = coefficients.data() + i * nmo;
    for (std::size_t k = 0; k < nmo; ++k) {
      const double xik = xrow[k];
      if (xik == 0.0) continue;
      const double* vrow = eig.vectors.data() + k * nmo;
      for (std::size_t j = 0; j < nmo; ++j) crow[j] += xik * vrow[j];
    }
  }
}

std::vector<double> density_from_canonical_orbitals(const std::vector<double>& c_mat,
                                                    std::size_t nbf, std::size_t nmo,
                                                    std::size_t nocc) {
  std::vector<double> d(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    const double* ci = c_mat.data() + i * nmo;
    for (std::size_t j = 0; j <= i; ++j) {
      const double* cj = c_mat.data() + j * nmo;
      double acc = 0.0;
      for (std::size_t k = 0; k < nocc; ++k) acc += ci[k] * cj[k];
      d[i * nbf + j] = 2.0 * acc;
      d[j * nbf + i] = 2.0 * acc;
    }
  }
  return d;
}

std::vector<double> energy_weighted_density_from_orbitals(const std::vector<double>& c_mat,
                                                          const std::vector<double>& eps,
                                                          std::size_t nbf, std::size_t nmo,
                                                          std::size_t nocc) {
  std::vector<double> w(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    const double* ci = c_mat.data() + i * nmo;
    for (std::size_t j = 0; j <= i; ++j) {
      const double* cj = c_mat.data() + j * nmo;
      double acc = 0.0;
      for (std::size_t k = 0; k < nocc; ++k) acc += eps[k] * ci[k] * cj[k];
      w[i * nbf + j] = 2.0 * acc;
      w[j * nbf + i] = 2.0 * acc;
    }
  }
  return w;
}

std::vector<double> density_from_occupations(const std::vector<double>& c_mat,
                                             const std::vector<double>& occ, std::size_t nbf,
                                             std::size_t nmo) {
  std::vector<double> d(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    const double* ci = c_mat.data() + i * nmo;
    for (std::size_t j = 0; j <= i; ++j) {
      const double* cj = c_mat.data() + j * nmo;
      double acc = 0.0;
      for (std::size_t k = 0; k < nmo; ++k) acc += occ[k] * ci[k] * cj[k];
      d[i * nbf + j] = acc;
      d[j * nbf + i] = acc;
    }
  }
  return d;
}

std::vector<double> energy_weighted_density_from_occupations(const std::vector<double>& c_mat,
                                                             const std::vector<double>& eps,
                                                             const std::vector<double>& occ,
                                                             std::size_t nbf, std::size_t nmo) {
  std::vector<double> w(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    const double* ci = c_mat.data() + i * nmo;
    for (std::size_t j = 0; j <= i; ++j) {
      const double* cj = c_mat.data() + j * nmo;
      double acc = 0.0;
      for (std::size_t k = 0; k < nmo; ++k) acc += occ[k] * eps[k] * ci[k] * cj[k];
      w[i * nbf + j] = acc;
      w[j * nbf + i] = acc;
    }
  }
  return w;
}

/** Evaluate exact analytic periodic Becke XC nuclear gradient dE_xc/dR_I [3 * nat]
 * and/or homogeneous strain derivative dE_xc/d(eps_{a,b}) [9, row-major],
 * including: (a) AO basis-center 1st and 2nd spatial derivatives, (b) grid-point
 * rigid translation with its owner atom, and (c) exact periodic Becke partition
 * weight derivatives dW_owner/dR_K and dW_owner/d(eps) in log-space. */
bool evaluate_periodic_pbe_xc_derivatives(
    const core::PeriodicCell& cell, const core::System& system,
    const std::vector<PeriodicGridShell>& shells,
    const std::vector<core::LatticeTranslation>& ao_trans, const PeriodicUnitCellGrid& grid,
    const GridSpec& spec, std::size_t nbf, const std::vector<double>& density,
    PeriodicXcFunctional functional, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error) {
  const bool is_r2scan = (functional == PeriodicXcFunctional::R2scan);
  const std::size_t nat = system.atoms.size();
  const std::size_t npts = grid.size();
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if (grad_out == nullptr && strain_grad_out == nullptr) return true;
  if (npts == 0u || nat == 0u || nbf == 0u) return true;

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_grad_out != nullptr);

  std::vector<std::size_t> ao_atom(nbf, 0u);
  for (const auto& sh : shells) {
    for (std::size_t a = 0; a < sh.ao_count; ++a) ao_atom[sh.ao_begin + a] = sh.atom_index;
  }

  PeriodicBeckeCluster cluster;
  if (!build_periodic_becke_cluster(cell, system, spec, cluster, error)) {
    return false;
  }
  const std::size_t m_base = cluster.images.size();

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const unsigned iters = spec.partition_iterations == 0u ? 3u : spec.partition_iterations;
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads = static_cast<unsigned>(
      std::min<std::size_t>(std::min(hw, 32u), std::max<std::size_t>(1u, npts / 256u)));

  std::vector<std::vector<double>> tls_grad;
  if (need_grad) tls_grad.assign(nthreads, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_strain(nthreads, std::array<double, 9>{});
  std::vector<std::string> tls_err(nthreads);

  auto worker = [&](unsigned tid) {
    const std::size_t begin = (npts * tid) / nthreads;
    const std::size_t end = (npts * (tid + 1u)) / nthreads;
    double* lg = need_grad ? tls_grad[tid].data() : nullptr;
    auto& ls = tls_strain[tid];

    std::vector<double> phi(nbf, 0.0), gx(nbf, 0.0), gy(nbf, 0.0), gz(nbf, 0.0);
    std::vector<double> hxx(nbf, 0.0), hxy(nbf, 0.0), hxz(nbf, 0.0);
    std::vector<double> hyy(nbf, 0.0), hyz(nbf, 0.0), hzz(nbf, 0.0);
    // Per-AO strain accumulators: eps_g[mu*9 + a*3 + b], eps_h[mu*18 + sym6*3 + b].
    std::vector<double> eps_g(need_strain ? 9u * nbf : 0u, 0.0);
    std::vector<double> eps_h(need_strain ? 18u * nbf : 0u, 0.0);
    std::vector<double> xm(nbf, 0.0), yx(nbf, 0.0), yy(nbf, 0.0), yz(nbf, 0.0);
    std::vector<double> c_val, c_gx, c_gy, c_gz, c_xx, c_xy, c_xz, c_yy, c_yz, c_zz;
    std::vector<double> c_eg, c_eh;
    std::vector<double> dists(m_base + 1u, 0.0);
    std::vector<double> cell_p(m_base + 1u, 0.0);
    std::vector<double> cell_w(m_base + 1u, 0.0);

    for (std::size_t g = begin; g < end; ++g) {
      const double wg = grid.weights[g];
      const std::size_t owner = grid.owner_atom[g];
      const std::array<double, 3> r{grid.points[3u * g], grid.points[3u * g + 1u],
                                    grid.points[3u * g + 2u]};
      const std::array<double, 3> owner_shifted{grid.owner_shifted[3u * g],
                                                grid.owner_shifted[3u * g + 1u],
                                                grid.owner_shifted[3u * g + 2u]};
      const double pt_off[3]{r[0] - owner_shifted[0], r[1] - owner_shifted[1],
                             r[2] - owner_shifted[2]};

      std::fill(phi.begin(), phi.end(), 0.0);
      std::fill(gx.begin(), gx.end(), 0.0);
      std::fill(gy.begin(), gy.end(), 0.0);
      std::fill(gz.begin(), gz.end(), 0.0);
      std::fill(hxx.begin(), hxx.end(), 0.0);
      std::fill(hxy.begin(), hxy.end(), 0.0);
      std::fill(hxz.begin(), hxz.end(), 0.0);
      std::fill(hyy.begin(), hyy.end(), 0.0);
      std::fill(hyz.begin(), hyz.end(), 0.0);
      std::fill(hzz.begin(), hzz.end(), 0.0);
      if (need_strain) {
        std::fill(eps_g.begin(), eps_g.end(), 0.0);
        std::fill(eps_h.begin(), eps_h.end(), 0.0);
      }

      for (const auto& sh : shells) {
        const std::size_t ncart = sh.cart_components.size();
        c_val.assign(ncart, 0.0);
        c_gx.assign(ncart, 0.0);
        c_gy.assign(ncart, 0.0);
        c_gz.assign(ncart, 0.0);
        c_xx.assign(ncart, 0.0);
        c_xy.assign(ncart, 0.0);
        c_xz.assign(ncart, 0.0);
        c_yy.assign(ncart, 0.0);
        c_yz.assign(ncart, 0.0);
        c_zz.assign(ncart, 0.0);
        if (need_strain) {
          c_eg.assign(9u * ncart, 0.0);
          c_eh.assign(18u * ncart, 0.0);
        }

        const auto base_d = min_image_displacement(cell, r, sh.center);
        const double tr_break_sq = (std::sqrt(sh.cutoff_radius_sq) + half_diag) *
                                   (std::sqrt(sh.cutoff_radius_sq) + half_diag);
        bool any_hit = false;

        for (const auto& tr : ao_trans) {
          if (tr.norm_squared > tr_break_sq) break;
          const double dx = base_d[0] - tr.vector[0];
          const double dy = base_d[1] - tr.vector[1];
          const double dz = base_d[2] - tr.vector[2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > sh.cutoff_radius_sq) continue;

          double r0 = 0.0, r1 = 0.0, r2d = 0.0;
          for (const auto& pr : sh.primitives) {
            const double e = pr.coefficient * std::exp(-pr.exponent * r2);
            const double m2a = -2.0 * pr.exponent;
            r0 += e;
            r1 += m2a * e;
            r2d += m2a * m2a * e;
          }
          if (r0 == 0.0 && r1 == 0.0 && r2d == 0.0) continue;
          any_hit = true;

          detail::CartesianPowers powers;
          powers.compute(sh.l, dx, dy, dz);
          const double* px = powers.px;
          const double* py = powers.py;
          const double* pz = powers.pz;

          for (std::size_t c = 0; c < ncart; ++c) {
            const auto& lc = sh.cart_components[c];
            const unsigned lx = lc[0], ly = lc[1], lz = lc[2];
            const double p = px[lx] * py[ly] * pz[lz];
            const double p_x =
                (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
            const double p_y =
                (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
            const double p_z =
                (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;
            const double p_xx =
                (lx > 1u) ? static_cast<double>(lx * (lx - 1u)) * px[lx - 2u] * py[ly] * pz[lz]
                          : 0.0;
            const double p_yy =
                (ly > 1u) ? static_cast<double>(ly * (ly - 1u)) * px[lx] * py[ly - 2u] * pz[lz]
                          : 0.0;
            const double p_zz =
                (lz > 1u) ? static_cast<double>(lz * (lz - 1u)) * px[lx] * py[ly] * pz[lz - 2u]
                          : 0.0;
            const double p_xy = (lx > 0u && ly > 0u) ? static_cast<double>(lx * ly) * px[lx - 1u] *
                                                           py[ly - 1u] * pz[lz]
                                                     : 0.0;
            const double p_xz = (lx > 0u && lz > 0u) ? static_cast<double>(lx * lz) * px[lx - 1u] *
                                                           py[ly] * pz[lz - 1u]
                                                     : 0.0;
            const double p_yz = (ly > 0u && lz > 0u) ? static_cast<double>(ly * lz) * px[lx] *
                                                           py[ly - 1u] * pz[lz - 1u]
                                                     : 0.0;

            const double v_gx = p_x * r0 + p * dx * r1;
            const double v_gy = p_y * r0 + p * dy * r1;
            const double v_gz = p_z * r0 + p * dz * r1;
            const double v_xx = p_xx * r0 + (2.0 * dx * p_x + p) * r1 + p * dx * dx * r2d;
            const double v_yy = p_yy * r0 + (2.0 * dy * p_y + p) * r1 + p * dy * dy * r2d;
            const double v_zz = p_zz * r0 + (2.0 * dz * p_z + p) * r1 + p * dz * dz * r2d;
            const double v_xy = p_xy * r0 + (dy * p_x + dx * p_y) * r1 + p * dx * dy * r2d;
            const double v_xz = p_xz * r0 + (dz * p_x + dx * p_z) * r1 + p * dx * dz * r2d;
            const double v_yz = p_yz * r0 + (dz * p_y + dy * p_z) * r1 + p * dy * dz * r2d;

            c_val[c] += p * r0;
            c_gx[c] += v_gx;
            c_gy[c] += v_gy;
            c_gz[c] += v_gz;

            c_xx[c] += v_xx;
            c_yy[c] += v_yy;
            c_zz[c] += v_zz;
            c_xy[c] += v_xy;
            c_xz[c] += v_xz;
            c_yz[c] += v_yz;

            if (need_strain) {
              // Vector from shifted owner atom to this shell image: R_rel = pt_off - d.
              const double r_rel[3]{pt_off[0] - dx, pt_off[1] - dy, pt_off[2] - dz};
              double* eg = c_eg.data() + 9u * c;
              double* eh = c_eh.data() + 18u * c;
              for (int b = 0; b < 3; ++b) {
                const double rb = r_rel[b];
                eg[0 * 3 + b] += v_gx * rb;
                eg[1 * 3 + b] += v_gy * rb;
                eg[2 * 3 + b] += v_gz * rb;
                eh[0 * 3 + b] += v_xx * rb;
                eh[1 * 3 + b] += v_xy * rb;
                eh[2 * 3 + b] += v_xz * rb;
                eh[3 * 3 + b] += v_yy * rb;
                eh[4 * 3 + b] += v_yz * rb;
                eh[5 * 3 + b] += v_zz * rb;
              }
            }
          }
        }
        if (!any_hit) continue;

        for (std::size_t a = 0; a < sh.ao_count; ++a) {
          const std::size_t mu = sh.ao_begin + a;
          for (std::size_t c = 0; c < ncart; ++c) {
            const double w = sh.cart_to_ao[a * ncart + c];
            if (w == 0.0) continue;
            phi[mu] += w * c_val[c];
            gx[mu] += w * c_gx[c];
            gy[mu] += w * c_gy[c];
            gz[mu] += w * c_gz[c];
            hxx[mu] += w * c_xx[c];
            hxy[mu] += w * c_xy[c];
            hxz[mu] += w * c_xz[c];
            hyy[mu] += w * c_yy[c];
            hyz[mu] += w * c_yz[c];
            hzz[mu] += w * c_zz[c];
            if (need_strain) {
              double* eg_dst = eps_g.data() + 9u * mu;
              const double* eg_src = c_eg.data() + 9u * c;
              for (std::size_t k = 0; k < 9u; ++k) eg_dst[k] += w * eg_src[k];
              double* eh_dst = eps_h.data() + 18u * mu;
              const double* eh_src = c_eh.data() + 18u * c;
              for (std::size_t k = 0; k < 18u; ++k) eh_dst[k] += w * eh_src[k];
            }
          }
        }
      }

      double rho = 0.0, grx = 0.0, gry = 0.0, grz = 0.0, tau_tot = 0.0;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double* drow = density.data() + mu * nbf;
        double sx = 0.0, syx = 0.0, syy = 0.0, syz = 0.0;
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double d = drow[nu];
          sx += d * phi[nu];
          syx += d * gx[nu];
          syy += d * gy[nu];
          syz += d * gz[nu];
        }
        xm[mu] = sx;
        yx[mu] = syx;
        yy[mu] = syy;
        yz[mu] = syz;
        rho += sx * phi[mu];
        grx += sx * gx[mu];
        gry += sx * gy[mu];
        grz += sx * gz[mu];
        if (is_r2scan) {
          tau_tot += syx * gx[mu] + syy * gy[mu] + syz * gz[mu];
        }
      }
      grx *= 2.0;
      gry *= 2.0;
      grz *= 2.0;
      tau_tot *= 0.5;

      if (rho < 0.0 && rho > -1.0e-12) {
        rho = 0.0;
        grx = gry = grz = 0.0;
        tau_tot = 0.0;
      }
      if (rho < 0.0 || !std::isfinite(rho)) {
        if (tls_err[tid].empty()) {
          tls_err[tid] = "periodic RKS XC gradient encountered negative or non-finite density";
        }
        return;
      }
      if (is_r2scan) {
        if (tau_tot < 0.0 && tau_tot > -1.0e-12) tau_tot = 0.0;
        if (tau_tot < 0.0 || !std::isfinite(tau_tot)) {
          if (tls_err[tid].empty()) {
            tls_err[tid] =
                "periodic r2SCAN XC gradient encountered negative or non-finite kinetic density";
          }
          return;
        }
      }
      if (rho == 0.0) continue;

      const double rho_spin[2]{0.5 * rho, 0.5 * rho};
      const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                   {0.5 * grx, 0.5 * gry, 0.5 * grz}};
      double exc_pt = 0.0;
      double vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vt = 0.0;
      if (is_r2scan) {
        const double tau_spin[2]{0.5 * tau_tot, 0.5 * tau_tot};
        try {
          const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          vr = wg * val.rho[0];
          vgx = wg * val.gradient[0][0];
          vgy = wg * val.gradient[0][1];
          vgz = wg * val.gradient[0][2];
          vt = wg * val.kinetic[0];
        } catch (const std::exception& exc) {
          if (tls_err[tid].empty()) {
            tls_err[tid] = std::string("shared r2SCAN XC evaluator failed: ") + exc.what();
          }
          return;
        }
      } else {
        const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
        const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
        if (!val.valid) {
          if (tls_err[tid].empty()) {
            tls_err[tid] = "shared PBE XC evaluator rejected density during force evaluation";
          }
          return;
        }
        exc_pt = val.energy;
        vr = wg * val.rho[0];
        vgx = wg * val.gradient[0][0];
        vgy = wg * val.gradient[0][1];
        vgz = wg * val.gradient[0][2];
      }

      if (need_grad) {
        double sum_ao[3]{0.0, 0.0, 0.0};
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const std::size_t at = ao_atom[mu];
          const double xmu = xm[mu];
          const double c1 = -2.0 * (vr * xmu + vgx * yx[mu] + vgy * yy[mu] + vgz * yz[mu]);
          const double hx_c = -2.0 * (xmu * vgx + vt * yx[mu]);
          const double hy_c = -2.0 * (xmu * vgy + vt * yy[mu]);
          const double hz_c = -2.0 * (xmu * vgz + vt * yz[mu]);
          const double d_x = c1 * gx[mu] + hx_c * hxx[mu] + hy_c * hxy[mu] + hz_c * hxz[mu];
          const double d_y = c1 * gy[mu] + hx_c * hxy[mu] + hy_c * hyy[mu] + hz_c * hyz[mu];
          const double d_z = c1 * gz[mu] + hx_c * hxz[mu] + hy_c * hyz[mu] + hz_c * hzz[mu];
          lg[3u * at] += d_x;
          lg[3u * at + 1u] += d_y;
          lg[3u * at + 2u] += d_z;
          sum_ao[0] += d_x;
          sum_ao[1] += d_y;
          sum_ao[2] += d_z;
        }
        lg[3u * owner] -= sum_ao[0];
        lg[3u * owner + 1u] -= sum_ao[1];
        lg[3u * owner + 2u] -= sum_ao[2];
      }
      if (need_strain) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double xmu = xm[mu];
          const double c1 = -2.0 * (vr * xmu + vgx * yx[mu] + vgy * yy[mu] + vgz * yz[mu]);
          const double hx_c = -2.0 * (xmu * vgx + vt * yx[mu]);
          const double hy_c = -2.0 * (xmu * vgy + vt * yy[mu]);
          const double hz_c = -2.0 * (xmu * vgz + vt * yz[mu]);
          const double* eg = eps_g.data() + 9u * mu;
          const double* eh = eps_h.data() + 18u * mu;
          for (int b = 0; b < 3; ++b) {
            ls[static_cast<std::size_t>(0 * 3 + b)] += c1 * eg[0 * 3 + b] + hx_c * eh[0 * 3 + b] +
                                                       hy_c * eh[1 * 3 + b] + hz_c * eh[2 * 3 + b];
            ls[static_cast<std::size_t>(1 * 3 + b)] += c1 * eg[1 * 3 + b] + hx_c * eh[1 * 3 + b] +
                                                       hy_c * eh[3 * 3 + b] + hz_c * eh[4 * 3 + b];
            ls[static_cast<std::size_t>(2 * 3 + b)] += c1 * eg[2 * 3 + b] + hx_c * eh[2 * 3 + b] +
                                                       hy_c * eh[4 * 3 + b] + hz_c * eh[5 * 3 + b];
          }
        }
      }

      const double eps_w = wg * exc_pt;
      if (eps_w == 0.0) continue;
      const double r_owner =
          std::sqrt(pt_off[0] * pt_off[0] + pt_off[1] * pt_off[1] + pt_off[2] * pt_off[2]);

      std::size_t owner_local_idx = std::numeric_limits<std::size_t>::max();
      for (std::size_t a = 0; a < m_base; ++a) {
        const auto& im = cluster.images[a];
        const double dx = r[0] - im.pos[0];
        const double dy = r[1] - im.pos[1];
        const double dz = r[2] - im.pos[2];
        dists[a] = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (owner_local_idx == std::numeric_limits<std::size_t>::max() && im.atom == owner) {
          const double odx = im.pos[0] - owner_shifted[0];
          const double ody = im.pos[1] - owner_shifted[1];
          const double odz = im.pos[2] - owner_shifted[2];
          if (odx * odx + ody * ody + odz * odz < 1.0e-18) owner_local_idx = a;
        }
      }
      const bool extra_owner = (owner_local_idx == std::numeric_limits<std::size_t>::max());
      const std::size_t m = extra_owner ? (m_base + 1u) : m_base;
      if (extra_owner) {
        owner_local_idx = m_base;
        dists[m_base] = r_owner;
      }
      if (m <= 1u) continue;
      if (!evaluate_periodic_becke_weights(cluster, dists, extra_owner, owner, owner_shifted, iters,
                                           cell_w, cell_p)) {
        continue;
      }

      auto accumulate_pair = [&](std::size_t a, std::size_t b, std::size_t atom_a,
                                 std::size_t atom_b, const std::array<double, 3>& pos_a,
                                 const std::array<double, 3>& pos_b, double rab_x, double rab_y,
                                 double rab_z, double inv_rab, double inv_rab2, double aij) {
        const bool same_owner_atoms = (atom_a == atom_b && atom_a == owner);
        if (!need_strain && same_owner_atoms) return;
        const bool active_a = (a == owner_local_idx || cell_w[a] > 1.0e-18);
        const bool active_b = (b == owner_local_idx || cell_w[b] > 1.0e-18);
        if (!active_a && !active_b) return;
        if (inv_rab == 0.0) return;

        const double ra = dists[a];
        const double rb = dists[b];
        const double mu = std::clamp((ra - rb) * inv_rab, -1.0, 1.0);
        const double nu = mu + aij * (1.0 - mu * mu);
        const double dnu_dmu = 1.0 - 2.0 * aij * mu;
        double s_ab = 0.0, ds_dnu = 0.0;
        becke_step_and_deriv(nu, iters, s_ab, ds_dnu);
        const double ds_dmu = ds_dnu * dnu_dmu;
        if (ds_dmu == 0.0) return;

        double gamma = 0.0;
        if (active_a && s_ab > 1.0e-15) {
          gamma += ((a == owner_local_idx ? 1.0 : 0.0) - cell_w[a]) * (ds_dmu / s_ab);
        }
        if (active_b && 1.0 - s_ab > 1.0e-15) {
          gamma -= ((b == owner_local_idx ? 1.0 : 0.0) - cell_w[b]) * (ds_dmu / (1.0 - s_ab));
        }
        if (gamma == 0.0) return;

        const double scale = eps_w * gamma;
        double gra_x = -mu * rab_x * inv_rab2;
        double gra_y = -mu * rab_y * inv_rab2;
        double gra_z = -mu * rab_z * inv_rab2;
        if (ra > kZeroDistEps) {
          const double inv_ra_rab = inv_rab / ra;
          gra_x -= (r[0] - pos_a[0]) * inv_ra_rab;
          gra_y -= (r[1] - pos_a[1]) * inv_ra_rab;
          gra_z -= (r[2] - pos_a[2]) * inv_ra_rab;
        }
        double grb_x = mu * rab_x * inv_rab2;
        double grb_y = mu * rab_y * inv_rab2;
        double grb_z = mu * rab_z * inv_rab2;
        if (rb > kZeroDistEps) {
          const double inv_rb_rab = inv_rab / rb;
          grb_x += (r[0] - pos_b[0]) * inv_rb_rab;
          grb_y += (r[1] - pos_b[1]) * inv_rb_rab;
          grb_z += (r[2] - pos_b[2]) * inv_rb_rab;
        }

        if (need_grad && !same_owner_atoms) {
          lg[3u * atom_a] += scale * gra_x;
          lg[3u * atom_a + 1u] += scale * gra_y;
          lg[3u * atom_a + 2u] += scale * gra_z;
          lg[3u * atom_b] += scale * grb_x;
          lg[3u * atom_b + 1u] += scale * grb_y;
          lg[3u * atom_b + 2u] += scale * grb_z;
          lg[3u * owner] -= scale * (gra_x + grb_x);
          lg[3u * owner + 1u] -= scale * (gra_y + grb_y);
          lg[3u * owner + 2u] -= scale * (gra_z + grb_z);
        }
        if (need_strain) {
          const double rel_a[3]{pos_a[0] - owner_shifted[0], pos_a[1] - owner_shifted[1],
                                pos_a[2] - owner_shifted[2]};
          const double rel_b[3]{pos_b[0] - owner_shifted[0], pos_b[1] - owner_shifted[1],
                                pos_b[2] - owner_shifted[2]};
          const double gra[3]{gra_x, gra_y, gra_z};
          const double grb[3]{grb_x, grb_y, grb_z};
          for (int ax = 0; ax < 3; ++ax) {
            for (int bx = 0; bx < 3; ++bx) {
              ls[static_cast<std::size_t>(3 * ax + bx)] +=
                  scale * (gra[ax] * rel_a[bx] + grb[ax] * rel_b[bx]);
            }
          }
        }
      };

      // Visit only pairs where at least one endpoint is active (owner or cell_w > 1e-18).
      for (std::size_t a = 0; a < m_base; ++a) {
        if (a != owner_local_idx && cell_w[a] <= 1.0e-18) continue;
        const auto& ima = cluster.images[a];
        const double* inv_row = cluster.inv_rab.data() + a * m_base;
        const double* inv2_row = cluster.inv_rab2.data() + a * m_base;
        const double* adj_row = cluster.pair_a_adj.data() + a * m_base;
        const double* vec_row = cluster.rab_vec.data() + 3u * a * m_base;
        for (std::size_t b = 0; b < m_base; ++b) {
          if (b == a) continue;
          const bool b_active = (b == owner_local_idx || cell_w[b] > 1.0e-18);
          if (b_active && b > a) continue;
          const auto& imb = cluster.images[b];
          accumulate_pair(a, b, ima.atom, imb.atom, ima.pos, imb.pos, vec_row[3u * b],
                          vec_row[3u * b + 1u], vec_row[3u * b + 2u], inv_row[b], inv2_row[b],
                          adj_row[b]);
        }
      }
      if (extra_owner) {
        for (std::size_t b = 0; b < m_base; ++b) {
          const auto& imb = cluster.images[b];
          const double dx = owner_shifted[0] - imb.pos[0];
          const double dy = owner_shifted[1] - imb.pos[1];
          const double dz = owner_shifted[2] - imb.pos[2];
          const double d2 = dx * dx + dy * dy + dz * dz;
          const double d = std::sqrt(d2);
          if (d < kZeroDistEps) continue;
          accumulate_pair(m_base, b, owner, imb.atom, owner_shifted, imb.pos, dx, dy, dz, 1.0 / d,
                          1.0 / d2, cluster.a_adj_atom[owner * nat + imb.atom]);
        }
      }
    }
  };

  if (nthreads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    std::exception_ptr first_exc;
    std::mutex exc_mutex;
    struct ThreadJoinGuard {
      std::vector<std::thread>& ts;
      ~ThreadJoinGuard() {
        for (auto& th : ts) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{threads};
    try {
      for (unsigned tid = 0; tid < nthreads; ++tid) {
        threads.emplace_back([&, tid]() {
          try {
            worker(tid);
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
          }
        });
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
  }

  for (unsigned tid = 0; tid < nthreads; ++tid) {
    if (!tls_err[tid].empty()) {
      error = tls_err[tid];
      return false;
    }
    if (need_grad) {
      for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_grad[tid][k];
    }
    if (need_strain) {
      for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_strain[tid][k];
    }
  }
  return true;
}

double trace_product(const std::vector<double>& a, const std::vector<double>& b) noexcept {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

constexpr double kTwoPi = 6.283185307179586476925286766559005768;

struct ComplexEigenResult {
  std::vector<double> values;
  std::vector<std::complex<double>> vectors;  // row-major [n x n], eigenvectors in columns
};

/** Deterministic cyclic Jacobi eigensolver for Hermitian n x n matrices.
 * Satisfies A * V = V * diag(values) with eigenvalues sorted ascending. */
ComplexEigenResult hermitian_eigen(std::vector<std::complex<double>> a, std::size_t n) {
  ComplexEigenResult out;
  out.values.assign(n, 0.0);
  out.vectors.assign(n * n, {0.0, 0.0});
  if (n == 0u) return out;
  for (std::size_t i = 0; i < n; ++i) out.vectors[i * n + i] = {1.0, 0.0};

  // Enforce exact Hermiticity before sweeps.
  for (std::size_t i = 0; i < n; ++i) {
    a[i * n + i] = {a[i * n + i].real(), 0.0};
    for (std::size_t j = i + 1u; j < n; ++j) {
      const auto avg = 0.5 * (a[i * n + j] + std::conj(a[j * n + i]));
      a[i * n + j] = avg;
      a[j * n + i] = std::conj(avg);
    }
  }

  constexpr unsigned kMaxSweeps = 100u;
  constexpr double kTol = 1.0e-14;
  for (unsigned sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double max_off = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1u; q < n; ++q) {
        max_off = std::max(max_off, std::abs(a[p * n + q]));
      }
    }
    if (max_off <= kTol) break;

    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1u; q < n; ++q) {
        const auto z = a[p * n + q];
        const double r = std::abs(z);
        if (r <= 1.0e-16) continue;
        const std::complex<double> phase = z / r;  // exp(+i phi)
        const std::complex<double> phase_conj = std::conj(phase);
        const double dp = a[p * n + p].real();
        const double dq = a[q * n + q].real();
        const double tau = (dq - dp) / (2.0 * r);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                      : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;

        a[p * n + p] = {dp - t * r, 0.0};
        a[q * n + q] = {dq + t * r, 0.0};
        a[p * n + q] = {0.0, 0.0};
        a[q * n + p] = {0.0, 0.0};

        for (std::size_t k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          const auto akp = a[k * n + p];
          const auto akq = a[k * n + q];
          const auto np = c * akp - s * phase_conj * akq;
          const auto nq = s * phase * akp + c * akq;
          a[k * n + p] = np;
          a[p * n + k] = std::conj(np);
          a[k * n + q] = nq;
          a[q * n + k] = std::conj(nq);
        }
        for (std::size_t k = 0; k < n; ++k) {
          const auto vkp = out.vectors[k * n + p];
          const auto vkq = out.vectors[k * n + q];
          out.vectors[k * n + p] = c * vkp - s * phase_conj * vkq;
          out.vectors[k * n + q] = s * phase * vkp + c * vkq;
        }
      }
    }
  }

  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    return a[i * n + i].real() < a[j * n + j].real();
  });

  std::vector<std::complex<double>> sorted_vecs(n * n, {0.0, 0.0});
  for (std::size_t col = 0; col < n; ++col) {
    const std::size_t src = order[col];
    out.values[col] = a[src * n + src].real();
    for (std::size_t row = 0; row < n; ++row) {
      sorted_vecs[row * n + col] = out.vectors[row * n + src];
    }
  }
  out.vectors = std::move(sorted_vecs);
  return out;
}

bool build_periodic_canonical_orthogonalizer_complex(
    const std::vector<std::complex<double>>& overlap, std::size_t nbf, double lindep_threshold,
    std::vector<std::complex<double>>& x_mat, std::size_t& nmo, std::string& error) {
  const auto eig = hermitian_eigen(overlap, nbf);
  const double cutoff = std::max(lindep_threshold, 1.0e-12);
  std::vector<std::size_t> kept;
  kept.reserve(nbf);
  for (std::size_t i = 0; i < nbf; ++i) {
    if (!std::isfinite(eig.values[i])) {
      error = "non-finite eigenvalue in periodic Bloch overlap matrix";
      return false;
    }
    if (eig.values[i] > cutoff) kept.push_back(i);
  }
  nmo = kept.size();
  if (nmo == 0u) {
    error = "periodic Bloch overlap matrix has no linearly independent orbitals above cutoff";
    return false;
  }
  x_mat.assign(nbf * nmo, {0.0, 0.0});
  for (std::size_t j = 0; j < nmo; ++j) {
    const std::size_t src = kept[j];
    const double inv_sqrt = 1.0 / std::sqrt(eig.values[src]);
    for (std::size_t i = 0; i < nbf; ++i) {
      x_mat[i * nmo + j] = eig.vectors[i * nbf + src] * inv_sqrt;
    }
  }
  return true;
}

void solve_canonical_roothaan_complex(const std::vector<std::complex<double>>& fock,
                                      const std::vector<std::complex<double>>& x_mat,
                                      std::size_t nbf, std::size_t nmo,
                                      std::vector<double>& orbital_energies,
                                      std::vector<std::complex<double>>& coefficients) {
  // FX = F * X  [nbf x nmo]
  std::vector<std::complex<double>> fx(nbf * nmo, {0.0, 0.0});
  for (std::size_t i = 0; i < nbf; ++i) {
    const auto* frow = fock.data() + i * nbf;
    auto* trow = fx.data() + i * nmo;
    for (std::size_t k = 0; k < nbf; ++k) {
      const auto fik = frow[k];
      if (fik.real() == 0.0 && fik.imag() == 0.0) continue;
      const auto* xrow = x_mat.data() + k * nmo;
      for (std::size_t j = 0; j < nmo; ++j) trow[j] += fik * xrow[j];
    }
  }
  // F' = X^dagger * FX  [nmo x nmo]
  std::vector<std::complex<double>> fprime(nmo * nmo, {0.0, 0.0});
  for (std::size_t i = 0; i < nmo; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t k = 0; k < nbf; ++k) {
        acc += std::conj(x_mat[k * nmo + i]) * fx[k * nmo + j];
      }
      if (i == j) {
        fprime[i * nmo + i] = {acc.real(), 0.0};
      } else {
        fprime[i * nmo + j] = acc;
        fprime[j * nmo + i] = std::conj(acc);
      }
    }
  }
  const auto eig = hermitian_eigen(std::move(fprime), nmo);
  orbital_energies = eig.values;
  // C = X * V  [nbf x nmo]
  coefficients.assign(nbf * nmo, {0.0, 0.0});
  for (std::size_t i = 0; i < nbf; ++i) {
    const auto* xrow = x_mat.data() + i * nmo;
    auto* crow = coefficients.data() + i * nmo;
    for (std::size_t k = 0; k < nmo; ++k) {
      const auto xik = xrow[k];
      if (xik.real() == 0.0 && xik.imag() == 0.0) continue;
      const auto* vrow = eig.vectors.data() + k * nmo;
      for (std::size_t j = 0; j < nmo; ++j) crow[j] += xik * vrow[j];
    }
  }
}

std::vector<std::complex<double>> density_from_canonical_orbitals_complex(
    const std::vector<std::complex<double>>& coeff, std::size_t nbf, std::size_t nmo,
    std::size_t nocc) {
  std::vector<std::complex<double>> d(nbf * nbf, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto* cmu = coeff.data() + mu * nmo;
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const auto* cnu = coeff.data() + nu * nmo;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t o = 0; o < nocc; ++o) acc += cmu[o] * std::conj(cnu[o]);
      const auto val = 2.0 * acc;
      if (mu == nu) {
        d[mu * nbf + mu] = {val.real(), 0.0};
      } else {
        d[mu * nbf + nu] = val;
        d[nu * nbf + mu] = std::conj(val);
      }
    }
  }
  return d;
}

std::vector<std::complex<double>> energy_weighted_density_complex(
    const std::vector<std::complex<double>>& coeff, const std::vector<double>& eps, std::size_t nbf,
    std::size_t nmo, std::size_t nocc) {
  std::vector<std::complex<double>> w(nbf * nbf, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto* cmu = coeff.data() + mu * nmo;
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const auto* cnu = coeff.data() + nu * nmo;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t o = 0; o < nocc; ++o) acc += eps[o] * cmu[o] * std::conj(cnu[o]);
      const auto val = 2.0 * acc;
      if (mu == nu) {
        w[mu * nbf + mu] = {val.real(), 0.0};
      } else {
        w[mu * nbf + nu] = val;
        w[nu * nbf + mu] = std::conj(val);
      }
    }
  }
  return w;
}

std::vector<std::complex<double>> density_from_occupations_complex(
    const std::vector<std::complex<double>>& coeff, const std::vector<double>& occ, std::size_t nbf,
    std::size_t nmo) {
  std::vector<std::complex<double>> d(nbf * nbf, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto* cmu = coeff.data() + mu * nmo;
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const auto* cnu = coeff.data() + nu * nmo;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t o = 0; o < nmo; ++o) acc += occ[o] * cmu[o] * std::conj(cnu[o]);
      if (mu == nu) {
        d[mu * nbf + mu] = {acc.real(), 0.0};
      } else {
        d[mu * nbf + nu] = acc;
        d[nu * nbf + mu] = std::conj(acc);
      }
    }
  }
  return d;
}

std::vector<std::complex<double>> energy_weighted_density_occupations_complex(
    const std::vector<std::complex<double>>& coeff, const std::vector<double>& eps,
    const std::vector<double>& occ, std::size_t nbf, std::size_t nmo) {
  std::vector<std::complex<double>> w(nbf * nbf, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto* cmu = coeff.data() + mu * nmo;
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const auto* cnu = coeff.data() + nu * nmo;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t o = 0; o < nmo; ++o) acc += (occ[o] * eps[o]) * cmu[o] * std::conj(cnu[o]);
      if (mu == nu) {
        w[mu * nbf + mu] = {acc.real(), 0.0};
      } else {
        w[mu * nbf + nu] = acc;
        w[nu * nbf + mu] = std::conj(acc);
      }
    }
  }
  return w;
}

std::vector<std::complex<double>> density_from_canonical_orbitals_spin_complex(
    const std::vector<std::complex<double>>& coeff, std::size_t nbf, std::size_t nmo,
    std::size_t nocc) {
  std::vector<std::complex<double>> d(nbf * nbf, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto* cmu = coeff.data() + mu * nmo;
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const auto* cnu = coeff.data() + nu * nmo;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t o = 0; o < nocc; ++o) acc += cmu[o] * std::conj(cnu[o]);
      if (mu == nu) {
        d[mu * nbf + mu] = {acc.real(), 0.0};
      } else {
        d[mu * nbf + nu] = acc;
        d[nu * nbf + mu] = std::conj(acc);
      }
    }
  }
  return d;
}

std::vector<std::complex<double>> energy_weighted_density_spin_complex(
    const std::vector<std::complex<double>>& coeff, const std::vector<double>& eps, std::size_t nbf,
    std::size_t nmo, std::size_t nocc) {
  std::vector<std::complex<double>> w(nbf * nbf, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto* cmu = coeff.data() + mu * nmo;
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const auto* cnu = coeff.data() + nu * nmo;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t o = 0; o < nocc; ++o) acc += eps[o] * cmu[o] * std::conj(cnu[o]);
      if (mu == nu) {
        w[mu * nbf + mu] = {acc.real(), 0.0};
      } else {
        w[mu * nbf + nu] = acc;
        w[nu * nbf + mu] = std::conj(acc);
      }
    }
  }
  return w;
}

/** Real trace Re(Tr[A * B]) = sum_{mu, nu} Re(A_{nu, mu} * B_{mu, nu}) = sum Re(A*_{mu,nu}
 * B_{mu,nu}) for Hermitian matrices A, B. */
double trace_product_hermitian(const std::vector<std::complex<double>>& a,
                               const std::vector<std::complex<double>>& b) noexcept {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sum += a[i].real() * b[i].real() + a[i].imag() * b[i].imag();
  }
  return sum;
}

/** Complex commutator residual R = F * D * S - S * D * F for Hermitian F, D, S. */
std::vector<std::complex<double>> commutator_residual_complex(
    const std::vector<std::complex<double>>& f, const std::vector<std::complex<double>>& d,
    const std::vector<std::complex<double>>& s, std::size_t n) {
  std::vector<std::complex<double>> fd(n * n, {0.0, 0.0});
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < n; ++k) {
      const auto fik = f[i * n + k];
      if (fik.real() == 0.0 && fik.imag() == 0.0) continue;
      for (std::size_t j = 0; j < n; ++j) fd[i * n + j] += fik * d[k * n + j];
    }
  }
  std::vector<std::complex<double>> fds(n * n, {0.0, 0.0});
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < n; ++k) {
      const auto fdik = fd[i * n + k];
      if (fdik.real() == 0.0 && fdik.imag() == 0.0) continue;
      for (std::size_t j = 0; j < n; ++j) fds[i * n + j] += fdik * s[k * n + j];
    }
  }
  // Since F, D, S are Hermitian, (S D F) = (F D S)^dagger!
  std::vector<std::complex<double>> res(n * n, {0.0, 0.0});
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      res[i * n + j] = fds[i * n + j] - std::conj(fds[j * n + i]);
    }
  }
  return res;
}

/** Evaluate complex Bloch AO values phi_mu^k(r) and gradients grad phi_mu^k(r)
 * for all k-points on a tile of grid points. Exact Bloch phase uses the true
 * integer lattice shift n_true = n_0 + tr.shift where n_0 = round(frac(r - R_mu)). */
void evaluate_periodic_ao_tile_kpoints(const core::PeriodicCell& cell,
                                       const std::vector<PeriodicGridShell>& shells,
                                       const std::vector<core::LatticeTranslation>& ao_trans,
                                       const std::vector<core::PeriodicKPoint>& kpoints,
                                       const double* points, std::size_t count, std::size_t nbf,
                                       std::vector<std::vector<std::complex<double>>>& val_k,
                                       std::vector<std::vector<std::complex<double>>>& gx_k,
                                       std::vector<std::vector<std::complex<double>>>& gy_k,
                                       std::vector<std::vector<std::complex<double>>>& gz_k) {
  const std::size_t nk = kpoints.size();
  val_k.resize(nk);
  gx_k.resize(nk);
  gy_k.resize(nk);
  gz_k.resize(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    val_k[m].assign(count * nbf, {0.0, 0.0});
    gx_k[m].assign(count * nbf, {0.0, 0.0});
    gy_k[m].assign(count * nbf, {0.0, 0.0});
    gz_k[m].assign(count * nbf, {0.0, 0.0});
  }
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<double> c_val, c_gx, c_gy, c_gz;
  std::vector<std::complex<double>> phases(nk);

  for (std::size_t g = 0; g < count; ++g) {
    const std::array<double, 3> r{points[3u * g], points[3u * g + 1u], points[3u * g + 2u]};
    for (const auto& sh : shells) {
      const std::size_t ncart = sh.cart_components.size();
      const std::array<double, 3> diff{r[0] - sh.center[0], r[1] - sh.center[1],
                                       r[2] - sh.center[2]};
      const auto f_raw = cell.cartesian_to_fractional(diff);
      const std::array<std::int32_t, 3> n0{
          static_cast<std::int32_t>(std::round(f_raw[0])),
          static_cast<std::int32_t>(std::round(f_raw[1])),
          static_cast<std::int32_t>(std::round(f_raw[2])),
      };
      const std::array<double, 3> base_vec = cell.fractional_to_cartesian(
          {f_raw[0] - static_cast<double>(n0[0]), f_raw[1] - static_cast<double>(n0[1]),
           f_raw[2] - static_cast<double>(n0[2])});
      const double tr_break_sq = (std::sqrt(sh.cutoff_radius_sq) + half_diag) *
                                 (std::sqrt(sh.cutoff_radius_sq) + half_diag);

      for (const auto& tr : ao_trans) {
        if (tr.norm_squared > tr_break_sq) break;
        const double dx = base_vec[0] - tr.vector[0];
        const double dy = base_vec[1] - tr.vector[1];
        const double dz = base_vec[2] - tr.vector[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.cutoff_radius_sq) continue;

        double rad = 0.0;
        double drad_dr2 = 0.0;
        for (const auto& prim : sh.primitives) {
          const double e = prim.coefficient * std::exp(-prim.exponent * r2);
          rad += e;
          drad_dr2 -= 2.0 * prim.exponent * e;
        }
        if (rad == 0.0 && drad_dr2 == 0.0) continue;

        detail::CartesianPowers powers;
        powers.compute(sh.l, dx, dy, dz);
        const double* px = powers.px;
        const double* py = powers.py;
        const double* pz = powers.pz;

        c_val.resize(ncart);
        c_gx.resize(ncart);
        c_gy.resize(ncart);
        c_gz.resize(ncart);
        for (std::size_t c = 0; c < ncart; ++c) {
          const auto& lc = sh.cart_components[c];
          const double p = px[lc[0]] * py[lc[1]] * pz[lc[2]];
          c_val[c] = p * rad;
          const double dpx =
              (lc[0] > 0u) ? static_cast<double>(lc[0]) * px[lc[0] - 1u] * py[lc[1]] * pz[lc[2]]
                           : 0.0;
          const double dpy =
              (lc[1] > 0u) ? static_cast<double>(lc[1]) * px[lc[0]] * py[lc[1] - 1u] * pz[lc[2]]
                           : 0.0;
          const double dpz =
              (lc[2] > 0u) ? static_cast<double>(lc[2]) * px[lc[0]] * py[lc[1]] * pz[lc[2] - 1u]
                           : 0.0;
          c_gx[c] = dpx * rad + p * dx * drad_dr2;
          c_gy[c] = dpy * rad + p * dy * drad_dr2;
          c_gz[c] = dpz * rad + p * dz * drad_dr2;
        }

        for (std::size_t m = 0; m < nk; ++m) {
          phases[m] = bloch_phase_cpu(kpoints[m].fractional, n0, tr.shift);
        }

        for (std::size_t a = 0; a < sh.ao_count; ++a) {
          double v = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
          const double* wrow = sh.cart_to_ao.data() + a * ncart;
          for (std::size_t c = 0; c < ncart; ++c) {
            const double w = wrow[c];
            if (w == 0.0) continue;
            v += w * c_val[c];
            vx += w * c_gx[c];
            vy += w * c_gy[c];
            vz += w * c_gz[c];
          }
          const std::size_t ao_idx = g * nbf + sh.ao_begin + a;
          for (std::size_t m = 0; m < nk; ++m) {
            const auto ph = phases[m];
            val_k[m][ao_idx] += v * ph;
            gx_k[m][ao_idx] += vx * ph;
            gy_k[m][ao_idx] += vy * ph;
            gz_k[m][ao_idx] += vz * ph;
          }
        }
      }
    }
  }
}

struct PeriodicAoGridCacheKPoints {
  bool populated{false};
  std::vector<std::vector<std::complex<double>>> val_k;
  std::vector<std::vector<std::complex<double>>> gx_k;
  std::vector<std::vector<std::complex<double>>> gy_k;
  std::vector<std::vector<std::complex<double>>> gz_k;
};

/** Reusable workspace for BLAS3 (OpenBLAS DGEMM) k-point periodic XC density
 * and potential contractions over a grid tile of up to kXcTilePoints points.
 * Deinterleaves complex AO/density matrices into contiguous real/imag panels
 * so density evaluation and Hermitian V_xc accumulation run via tensor::cpu_gemm
 * instead of scalar O(npts * nk * nbf^2) nested complex loops. */
struct KPointXcBlasWorkspace {
  std::size_t max_count{0};
  std::size_t nbf{0};
  bool ao_is_real{false};
  std::vector<double> phi_r, phi_i;
  std::vector<double> gx_r, gx_i, gy_r, gy_i, gz_r, gz_i;
  std::vector<double> tmp_r, tmp_i;
  std::vector<double> h_r, h_i;

  void ensure(std::size_t count, std::size_t n) {
    if (count > max_count || n != nbf) {
      max_count = std::max(max_count, count);
      nbf = n;
      const std::size_t cn = max_count * nbf;
      const std::size_t nn = nbf * nbf;
      phi_r.resize(cn);
      phi_i.resize(cn);
      gx_r.resize(cn);
      gx_i.resize(cn);
      gy_r.resize(cn);
      gy_i.resize(cn);
      gz_r.resize(cn);
      gz_i.resize(cn);
      tmp_r.resize(cn);
      tmp_i.resize(cn);
      h_r.resize(nn);
      h_i.resize(nn);
    }
  }

  void load_ao_tile(const std::complex<double>* phi, const std::complex<double>* gx,
                    const std::complex<double>* gy, const std::complex<double>* gz,
                    std::size_t count, std::size_t n) {
    if (count == 0u || n == 0u) {
      ao_is_real = true;
      return;
    }
    ensure(count, n);
    const std::size_t cn = count * n;
    bool any_imag = false;
    for (std::size_t idx = 0; idx < cn; ++idx) {
      const double pi = phi[idx].imag();
      const double xi = gx[idx].imag();
      const double yi = gy[idx].imag();
      const double zi = gz[idx].imag();
      phi_r[idx] = phi[idx].real();
      phi_i[idx] = pi;
      gx_r[idx] = gx[idx].real();
      gx_i[idx] = xi;
      gy_r[idx] = gy[idx].real();
      gy_i[idx] = yi;
      gz_r[idx] = gz[idx].real();
      gz_i[idx] = zi;
      if (pi != 0.0 || xi != 0.0 || yi != 0.0 || zi != 0.0) any_imag = true;
    }
    // Time-reversal-invariant k-points (2*k in Z^3, e.g. Gamma and zone faces)
    // have purely real Bloch orbitals, so imaginary GEMM panels are skipped.
    ao_is_real = !any_imag;
  }

  void accumulate_density(const double* d_r, const double* d_i, std::size_t count, std::size_t n,
                          double wk, bool needs_tau, double* rho, double* grx, double* gry,
                          double* grz, double* tau) {
    if (count == 0u || n == 0u) return;
    if (ao_is_real) {
      tensor::cpu_gemm('N', 'T', count, n, n, phi_r.data(), d_r, tmp_r.data(), 1.0, 0.0);
      for (std::size_t g = 0; g < count; ++g) {
        const std::size_t off = g * n;
        double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0;
        for (std::size_t mu = 0; mu < n; ++mu) {
          const double sr = tmp_r[off + mu];
          rk += phi_r[off + mu] * sr;
          gxk += gx_r[off + mu] * sr;
          gyk += gy_r[off + mu] * sr;
          gzk += gz_r[off + mu] * sr;
        }
        rho[g] += wk * rk;
        grx[g] += 2.0 * wk * gxk;
        gry[g] += 2.0 * wk * gyk;
        grz[g] += 2.0 * wk * gzk;
      }
      if (needs_tau) {
        const double* gr_ptrs[3]{gx_r.data(), gy_r.data(), gz_r.data()};
        for (int dir = 0; dir < 3; ++dir) {
          tensor::cpu_gemm('N', 'T', count, n, n, gr_ptrs[dir], d_r, tmp_r.data(), 1.0, 0.0);
          for (std::size_t g = 0; g < count; ++g) {
            const std::size_t off = g * n;
            double tk = 0.0;
            for (std::size_t mu = 0; mu < n; ++mu) {
              tk += gr_ptrs[dir][off + mu] * tmp_r[off + mu];
            }
            tau[g] += 0.5 * wk * tk;
          }
        }
      }
      return;
    }
    // sz[g, mu] = sum_nu D[mu, nu] * conj(Phi[g, nu]):
    //   sz_r = phi_r * D_r^T + phi_i * D_i^T
    //   sz_i = phi_r * D_i^T - phi_i * D_r^T
    tensor::cpu_gemm('N', 'T', count, n, n, phi_r.data(), d_r, tmp_r.data(), 1.0, 0.0);
    tensor::cpu_gemm('N', 'T', count, n, n, phi_i.data(), d_i, tmp_r.data(), 1.0, 1.0);
    tensor::cpu_gemm('N', 'T', count, n, n, phi_r.data(), d_i, tmp_i.data(), 1.0, 0.0);
    tensor::cpu_gemm('N', 'T', count, n, n, phi_i.data(), d_r, tmp_i.data(), -1.0, 1.0);
    for (std::size_t g = 0; g < count; ++g) {
      const std::size_t off = g * n;
      double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0;
      for (std::size_t mu = 0; mu < n; ++mu) {
        const double sr = tmp_r[off + mu];
        const double si = tmp_i[off + mu];
        rk += phi_r[off + mu] * sr - phi_i[off + mu] * si;
        gxk += gx_r[off + mu] * sr - gx_i[off + mu] * si;
        gyk += gy_r[off + mu] * sr - gy_i[off + mu] * si;
        gzk += gz_r[off + mu] * sr - gz_i[off + mu] * si;
      }
      rho[g] += wk * rk;
      grx[g] += 2.0 * wk * gxk;
      gry[g] += 2.0 * wk * gyk;
      grz[g] += 2.0 * wk * gzk;
    }
    if (needs_tau) {
      const double* gr_ptrs[3]{gx_r.data(), gy_r.data(), gz_r.data()};
      const double* gi_ptrs[3]{gx_i.data(), gy_i.data(), gz_i.data()};
      for (int dir = 0; dir < 3; ++dir) {
        tensor::cpu_gemm('N', 'T', count, n, n, gr_ptrs[dir], d_r, tmp_r.data(), 1.0, 0.0);
        tensor::cpu_gemm('N', 'T', count, n, n, gi_ptrs[dir], d_i, tmp_r.data(), 1.0, 1.0);
        tensor::cpu_gemm('N', 'T', count, n, n, gr_ptrs[dir], d_i, tmp_i.data(), 1.0, 0.0);
        tensor::cpu_gemm('N', 'T', count, n, n, gi_ptrs[dir], d_r, tmp_i.data(), -1.0, 1.0);
        for (std::size_t g = 0; g < count; ++g) {
          const std::size_t off = g * n;
          double tk = 0.0;
          for (std::size_t mu = 0; mu < n; ++mu) {
            tk +=
                gr_ptrs[dir][off + mu] * tmp_r[off + mu] - gi_ptrs[dir][off + mu] * tmp_i[off + mu];
          }
          tau[g] += 0.5 * wk * tk;
        }
      }
    }
  }

  void accumulate_vxc(std::size_t count, std::size_t n, const double* vr, const double* vgx,
                      const double* vgy, const double* vgz, const double* vt, bool needs_tau,
                      double* vxc_r, double* vxc_i) {
    if (count == 0u || n == 0u) return;
    bool any_nonzero_vt = false;
    if (ao_is_real) {
      for (std::size_t g = 0; g < count; ++g) {
        const double r05 = 0.5 * vr[g];
        const double gx_w = vgx[g];
        const double gy_w = vgy[g];
        const double gz_w = vgz[g];
        if (needs_tau && vt[g] != 0.0) any_nonzero_vt = true;
        const std::size_t off = g * n;
        for (std::size_t mu = 0; mu < n; ++mu) {
          tmp_r[off + mu] = r05 * phi_r[off + mu] + gx_w * gx_r[off + mu] + gy_w * gy_r[off + mu] +
                            gz_w * gz_r[off + mu];
        }
      }
      tensor::cpu_gemm('T', 'N', n, n, count, tmp_r.data(), phi_r.data(), h_r.data(), 1.0, 0.0);
      for (std::size_t mu = 0; mu < n; ++mu) {
        for (std::size_t nu = 0; nu < n; ++nu) {
          vxc_r[mu * n + nu] += h_r[mu * n + nu] + h_r[nu * n + mu];
        }
      }
      if (any_nonzero_vt) {
        const double* gr_ptrs[3]{gx_r.data(), gy_r.data(), gz_r.data()};
        for (int dir = 0; dir < 3; ++dir) {
          for (std::size_t g = 0; g < count; ++g) {
            const double w = vt[g];
            const std::size_t off = g * n;
            for (std::size_t mu = 0; mu < n; ++mu) {
              tmp_r[off + mu] = w * gr_ptrs[dir][off + mu];
            }
          }
          tensor::cpu_gemm('T', 'N', n, n, count, tmp_r.data(), gr_ptrs[dir], vxc_r, 1.0, 1.0);
        }
      }
      return;
    }
    for (std::size_t g = 0; g < count; ++g) {
      const double r05 = 0.5 * vr[g];
      const double gx_w = vgx[g];
      const double gy_w = vgy[g];
      const double gz_w = vgz[g];
      if (needs_tau && vt[g] != 0.0) any_nonzero_vt = true;
      const std::size_t off = g * n;
      for (std::size_t mu = 0; mu < n; ++mu) {
        tmp_r[off + mu] = r05 * phi_r[off + mu] + gx_w * gx_r[off + mu] + gy_w * gy_r[off + mu] +
                          gz_w * gz_r[off + mu];
        tmp_i[off + mu] = r05 * phi_i[off + mu] + gx_w * gx_i[off + mu] + gy_w * gy_i[off + mu] +
                          gz_w * gz_i[off + mu];
      }
    }
    // H = W^H * Phi; V_xc_lda_gga += H + H^H.
    tensor::cpu_gemm('T', 'N', n, n, count, tmp_r.data(), phi_r.data(), h_r.data(), 1.0, 0.0);
    tensor::cpu_gemm('T', 'N', n, n, count, tmp_i.data(), phi_i.data(), h_r.data(), 1.0, 1.0);
    tensor::cpu_gemm('T', 'N', n, n, count, tmp_r.data(), phi_i.data(), h_i.data(), 1.0, 0.0);
    tensor::cpu_gemm('T', 'N', n, n, count, tmp_i.data(), phi_r.data(), h_i.data(), -1.0, 1.0);
    for (std::size_t mu = 0; mu < n; ++mu) {
      for (std::size_t nu = 0; nu < n; ++nu) {
        vxc_r[mu * n + nu] += h_r[mu * n + nu] + h_r[nu * n + mu];
        vxc_i[mu * n + nu] += h_i[mu * n + nu] - h_i[nu * n + mu];
      }
    }
    if (any_nonzero_vt) {
      const double* gr_ptrs[3]{gx_r.data(), gy_r.data(), gz_r.data()};
      const double* gi_ptrs[3]{gx_i.data(), gy_i.data(), gz_i.data()};
      for (int dir = 0; dir < 3; ++dir) {
        for (std::size_t g = 0; g < count; ++g) {
          const double w = vt[g];
          const std::size_t off = g * n;
          for (std::size_t mu = 0; mu < n; ++mu) {
            tmp_r[off + mu] = w * gr_ptrs[dir][off + mu];
            tmp_i[off + mu] = w * gi_ptrs[dir][off + mu];
          }
        }
        tensor::cpu_gemm('T', 'N', n, n, count, tmp_r.data(), gr_ptrs[dir], vxc_r, 1.0, 1.0);
        tensor::cpu_gemm('T', 'N', n, n, count, tmp_i.data(), gi_ptrs[dir], vxc_r, 1.0, 1.0);
        tensor::cpu_gemm('T', 'N', n, n, count, tmp_r.data(), gi_ptrs[dir], vxc_i, 1.0, 1.0);
        tensor::cpu_gemm('T', 'N', n, n, count, tmp_i.data(), gr_ptrs[dir], vxc_i, -1.0, 1.0);
      }
    }
  }
};

void deinterleave_complex_matrices(const std::vector<std::vector<std::complex<double>>>& src,
                                   std::vector<std::vector<double>>& re,
                                   std::vector<std::vector<double>>& im) {
  re.resize(src.size());
  im.resize(src.size());
  for (std::size_t m = 0; m < src.size(); ++m) {
    const std::size_t len = src[m].size();
    re[m].resize(len);
    im[m].resize(len);
    for (std::size_t i = 0; i < len; ++i) {
      re[m][i] = src[m][i].real();
      im[m][i] = src[m][i].imag();
    }
  }
}

void finalize_hermitian_vxc(std::size_t nbf, const std::vector<std::vector<double>>& vxc_r,
                            const std::vector<std::vector<double>>& vxc_i,
                            std::vector<std::vector<std::complex<double>>>& out) {
  const std::size_t nk = vxc_r.size();
  out.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    auto& vm = out[m];
    const auto& vr = vxc_r[m];
    const auto& vi = vxc_i[m];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      vm[mu * nbf + mu] = {vr[mu * nbf + mu], 0.0};
      for (std::size_t nu = 0; nu < mu; ++nu) {
        const double sr = 0.5 * (vr[mu * nbf + nu] + vr[nu * nbf + mu]);
        const double si = 0.5 * (vi[mu * nbf + nu] - vi[nu * nbf + mu]);
        vm[mu * nbf + nu] = {sr, si};
        vm[nu * nbf + mu] = {sr, -si};
      }
    }
  }
}

/** Integrate periodic k-point semilocal XC (PBE or r2SCAN) energy and complex
 * Hermitian matrices V_xc(k_m) over periodic Bloch AO grids. */
bool integrate_periodic_kpoints_rks(
    const core::PeriodicCell& cell, const std::vector<PeriodicGridShell>& shells,
    const std::vector<core::LatticeTranslation>& ao_trans, const PeriodicUnitCellGrid& grid,
    const std::vector<core::PeriodicKPoint>& kpoints, std::size_t nbf,
    const PeriodicAoGridCacheKPoints& ao_cache,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    PeriodicXcFunctional functional, double exchange_sr_omega,
    const SemilocalPointProgram* semilocal_program, double& exc_out, double& electrons_out,
    std::vector<std::vector<std::complex<double>>>& vxc_k_out, std::string& error) {
  const std::size_t nk = kpoints.size();
  const bool is_r2scan = (functional == PeriodicXcFunctional::R2scan);
  const bool is_hse06 = (functional == PeriodicXcFunctional::Hse06);
  const bool is_program = (functional == PeriodicXcFunctional::Program);
  if (is_program && (semilocal_program == nullptr || semilocal_program->evaluate == nullptr)) {
    error = "periodic k-point Program XC functional requires a valid SemilocalPointProgram";
    return false;
  }
  const bool needs_tau =
      is_r2scan || (is_program && (semilocal_program->ingredient_mask & 8u) != 0u);
  exc_out = 0.0;
  electrons_out = 0.0;
  std::vector<std::vector<double>> d_re, d_im;
  deinterleave_complex_matrices(densities_k, d_re, d_im);
  std::vector<std::vector<double>> vxc_r(nk, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_i(nk, std::vector<double>(nbf * nbf, 0.0));

  std::vector<std::vector<std::complex<double>>> phi_tile, gx_tile, gy_tile, gz_tile;
  KPointXcBlasWorkspace ws;
  std::vector<double> rho_t(kXcTilePoints), grx_t(kXcTilePoints), gry_t(kXcTilePoints),
      grz_t(kXcTilePoints), tau_t(kXcTilePoints);
  std::vector<double> vr_t(kXcTilePoints), vgx_t(kXcTilePoints), vgy_t(kXcTilePoints),
      vgz_t(kXcTilePoints), vt_t(kXcTilePoints);

  const std::size_t npts = grid.size();
  for (std::size_t offset = 0; offset < npts; offset += kXcTilePoints) {
    const std::size_t count = std::min(kXcTilePoints, npts - offset);
    const auto* src_val = &phi_tile;
    const auto* src_gx = &gx_tile;
    const auto* src_gy = &gy_tile;
    const auto* src_gz = &gz_tile;
    std::size_t base_offset = 0u;
    if (ao_cache.populated) {
      src_val = &ao_cache.val_k;
      src_gx = &ao_cache.gx_k;
      src_gy = &ao_cache.gy_k;
      src_gz = &ao_cache.gz_k;
      base_offset = offset;
    } else {
      evaluate_periodic_ao_tile_kpoints(cell, shells, ao_trans, kpoints,
                                        grid.points.data() + 3u * offset, count, nbf, phi_tile,
                                        gx_tile, gy_tile, gz_tile);
    }

    std::fill_n(rho_t.begin(), count, 0.0);
    std::fill_n(grx_t.begin(), count, 0.0);
    std::fill_n(gry_t.begin(), count, 0.0);
    std::fill_n(grz_t.begin(), count, 0.0);
    std::fill_n(tau_t.begin(), count, 0.0);
    const std::size_t tile_off = base_offset * nbf;
    for (std::size_t m = 0; m < nk; ++m) {
      ws.load_ao_tile((*src_val)[m].data() + tile_off, (*src_gx)[m].data() + tile_off,
                      (*src_gy)[m].data() + tile_off, (*src_gz)[m].data() + tile_off, count, nbf);
      ws.accumulate_density(d_re[m].data(), d_im[m].data(), count, nbf, kpoints[m].weight,
                            needs_tau, rho_t.data(), grx_t.data(), gry_t.data(), grz_t.data(),
                            tau_t.data());
    }

    bool any_active = false;
    for (std::size_t g = 0; g < count; ++g) {
      const double wg = grid.weights[offset + g];
      double rho = rho_t[g];
      double grx = grx_t[g], gry = gry_t[g], grz = grz_t[g];
      double tau_tot = tau_t[g];
      vr_t[g] = vgx_t[g] = vgy_t[g] = vgz_t[g] = vt_t[g] = 0.0;

      if (rho < 0.0 && rho > -1.0e-12) {
        rho = 0.0;
        grx = gry = grz = 0.0;
        tau_tot = 0.0;
      }
      if (rho < 0.0 || !std::isfinite(rho)) {
        error = "periodic k-point RKS quadrature encountered negative or non-finite density";
        return false;
      }
      if (needs_tau) {
        if (tau_tot < 0.0 && tau_tot > -1.0e-12) tau_tot = 0.0;
        if (tau_tot < 0.0 || !std::isfinite(tau_tot)) {
          error =
              "periodic k-point r2SCAN quadrature encountered negative or non-finite kinetic "
              "density";
          return false;
        }
      }
      electrons_out += wg * rho;
      if (rho == 0.0) continue;

      const double rho_spin[2]{0.5 * rho, 0.5 * rho};
      const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                   {0.5 * grx, 0.5 * gry, 0.5 * grz}};
      double exc_pt = 0.0;
      if (is_r2scan) {
        const double tau_spin[2]{0.5 * tau_tot, 0.5 * tau_tot};
        try {
          const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          vr_t[g] = wg * val.rho[0];
          vgx_t[g] = wg * val.gradient[0][0];
          vgy_t[g] = wg * val.gradient[0][1];
          vgz_t[g] = wg * val.gradient[0][2];
          vt_t[g] = wg * val.kinetic[0];
        } catch (const std::exception& exc) {
          error = std::string("shared r2SCAN XC evaluator failed: ") + exc.what();
          return false;
        }
      } else if (is_program) {
        const double tau_spin[2]{0.5 * tau_tot, 0.5 * tau_tot};
        try {
          const auto val = semilocal_program->evaluate(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          vr_t[g] = wg * val.rho[0];
          vgx_t[g] = wg * val.gradient[0][0];
          vgy_t[g] = wg * val.gradient[0][1];
          vgz_t[g] = wg * val.gradient[0][2];
          vt_t[g] = wg * val.kinetic[0];
        } catch (const std::exception& exc) {
          error = std::string("periodic SemilocalPointProgram XC evaluator failed: ") + exc.what();
          return false;
        }
      } else if (is_hse06) {
        const auto val = point::evaluate_hse06(rho_spin, grad_spin, exchange_sr_omega, 0.25);
        if (!val.valid) {
          error = "shared HSE06 XC point evaluator rejected periodic k-point density feature";
          return false;
        }
        exc_pt = val.energy;
        vr_t[g] = wg * val.rho[0];
        vgx_t[g] = wg * val.gradient[0][0];
        vgy_t[g] = wg * val.gradient[0][1];
        vgz_t[g] = wg * val.gradient[0][2];
      } else {
        const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
        const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
        if (!val.valid) {
          error = "shared PBE XC point evaluator rejected periodic k-point density feature";
          return false;
        }
        exc_pt = val.energy;
        vr_t[g] = wg * val.rho[0];
        vgx_t[g] = wg * val.gradient[0][0];
        vgy_t[g] = wg * val.gradient[0][1];
        vgz_t[g] = wg * val.gradient[0][2];
      }
      exc_out += wg * exc_pt;
      any_active = true;
    }

    if (any_active) {
      for (std::size_t m = 0; m < nk; ++m) {
        if (nk > 1u) {
          ws.load_ao_tile((*src_val)[m].data() + tile_off, (*src_gx)[m].data() + tile_off,
                          (*src_gy)[m].data() + tile_off, (*src_gz)[m].data() + tile_off, count,
                          nbf);
        }
        ws.accumulate_vxc(count, nbf, vr_t.data(), vgx_t.data(), vgy_t.data(), vgz_t.data(),
                          vt_t.data(), needs_tau, vxc_r[m].data(), vxc_i[m].data());
      }
    }
  }

  finalize_hermitian_vxc(nbf, vxc_r, vxc_i, vxc_k_out);
  return true;
}

/** Integrate spin-polarized periodic k-point semilocal XC (PBE, r2SCAN, or PBE0)
 * energy and Hermitian spin potentials V_xc^alpha(k_m), V_xc^beta(k_m). */
bool integrate_periodic_kpoints_uks(
    const core::PeriodicCell& cell, const std::vector<PeriodicGridShell>& shells,
    const std::vector<core::LatticeTranslation>& ao_trans, const PeriodicUnitCellGrid& grid,
    const std::vector<core::PeriodicKPoint>& kpoints, std::size_t nbf,
    const PeriodicAoGridCacheKPoints& ao_cache,
    const std::vector<std::vector<std::complex<double>>>& densities_alpha_k,
    const std::vector<std::vector<std::complex<double>>>& densities_beta_k,
    PeriodicXcFunctional functional, double exchange_sr_omega,
    const SemilocalPointProgram* semilocal_program, double& exc_out, double& electrons_out,
    std::vector<std::vector<std::complex<double>>>& vxc_alpha_k_out,
    std::vector<std::vector<std::complex<double>>>& vxc_beta_k_out, std::string& error) {
  const std::size_t nk = kpoints.size();
  const bool is_r2scan = (functional == PeriodicXcFunctional::R2scan);
  const bool is_hse06 = (functional == PeriodicXcFunctional::Hse06);
  const bool is_program = (functional == PeriodicXcFunctional::Program);
  if (is_program && (semilocal_program == nullptr || semilocal_program->evaluate == nullptr)) {
    error = "periodic k-point UKS Program XC functional requires a valid SemilocalPointProgram";
    return false;
  }
  const bool needs_tau =
      is_r2scan || (is_program && (semilocal_program->ingredient_mask & 8u) != 0u);
  exc_out = 0.0;
  electrons_out = 0.0;
  vxc_alpha_k_out.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  std::vector<std::vector<double>> da_re, da_im, db_re, db_im;
  deinterleave_complex_matrices(densities_alpha_k, da_re, da_im);
  deinterleave_complex_matrices(densities_beta_k, db_re, db_im);
  std::vector<std::vector<double>> vxc_a_r(nk, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_a_i(nk, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_b_r(nk, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_b_i(nk, std::vector<double>(nbf * nbf, 0.0));

  std::vector<std::vector<std::complex<double>>> phi_tile, gx_tile, gy_tile, gz_tile;
  KPointXcBlasWorkspace ws;
  std::vector<double> rho_a(kXcTilePoints), rho_b(kXcTilePoints);
  std::vector<double> grx_a(kXcTilePoints), gry_a(kXcTilePoints), grz_a(kXcTilePoints);
  std::vector<double> grx_b(kXcTilePoints), gry_b(kXcTilePoints), grz_b(kXcTilePoints);
  std::vector<double> tau_a(kXcTilePoints), tau_b(kXcTilePoints);
  std::vector<double> vr_a(kXcTilePoints), vgx_a(kXcTilePoints), vgy_a(kXcTilePoints),
      vgz_a(kXcTilePoints), vt_a(kXcTilePoints);
  std::vector<double> vr_b(kXcTilePoints), vgx_b(kXcTilePoints), vgy_b(kXcTilePoints),
      vgz_b(kXcTilePoints), vt_b(kXcTilePoints);

  const std::size_t npts = grid.size();
  for (std::size_t offset = 0; offset < npts; offset += kXcTilePoints) {
    const std::size_t count = std::min(kXcTilePoints, npts - offset);
    const auto* src_val = &phi_tile;
    const auto* src_gx = &gx_tile;
    const auto* src_gy = &gy_tile;
    const auto* src_gz = &gz_tile;
    std::size_t base_offset = 0u;
    if (ao_cache.populated) {
      src_val = &ao_cache.val_k;
      src_gx = &ao_cache.gx_k;
      src_gy = &ao_cache.gy_k;
      src_gz = &ao_cache.gz_k;
      base_offset = offset;
    } else {
      evaluate_periodic_ao_tile_kpoints(cell, shells, ao_trans, kpoints,
                                        grid.points.data() + 3u * offset, count, nbf, phi_tile,
                                        gx_tile, gy_tile, gz_tile);
    }

    std::fill_n(rho_a.begin(), count, 0.0);
    std::fill_n(rho_b.begin(), count, 0.0);
    std::fill_n(grx_a.begin(), count, 0.0);
    std::fill_n(gry_a.begin(), count, 0.0);
    std::fill_n(grz_a.begin(), count, 0.0);
    std::fill_n(grx_b.begin(), count, 0.0);
    std::fill_n(gry_b.begin(), count, 0.0);
    std::fill_n(grz_b.begin(), count, 0.0);
    std::fill_n(tau_a.begin(), count, 0.0);
    std::fill_n(tau_b.begin(), count, 0.0);
    const std::size_t tile_off = base_offset * nbf;
    for (std::size_t m = 0; m < nk; ++m) {
      ws.load_ao_tile((*src_val)[m].data() + tile_off, (*src_gx)[m].data() + tile_off,
                      (*src_gy)[m].data() + tile_off, (*src_gz)[m].data() + tile_off, count, nbf);
      ws.accumulate_density(da_re[m].data(), da_im[m].data(), count, nbf, kpoints[m].weight,
                            needs_tau, rho_a.data(), grx_a.data(), gry_a.data(), grz_a.data(),
                            tau_a.data());
      ws.accumulate_density(db_re[m].data(), db_im[m].data(), count, nbf, kpoints[m].weight,
                            needs_tau, rho_b.data(), grx_b.data(), gry_b.data(), grz_b.data(),
                            tau_b.data());
    }

    bool any_active = false;
    for (std::size_t g = 0; g < count; ++g) {
      const double wg = grid.weights[offset + g];
      double rho_spin[2]{rho_a[g], rho_b[g]};
      double grad_spin[2][3]{{grx_a[g], gry_a[g], grz_a[g]}, {grx_b[g], gry_b[g], grz_b[g]}};
      double tau_spin[2]{tau_a[g], tau_b[g]};
      vr_a[g] = vgx_a[g] = vgy_a[g] = vgz_a[g] = vt_a[g] = 0.0;
      vr_b[g] = vgx_b[g] = vgy_b[g] = vgz_b[g] = vt_b[g] = 0.0;

      for (int s = 0; s < 2; ++s) {
        if (rho_spin[s] < 0.0 && rho_spin[s] > -1.0e-12) {
          rho_spin[s] = 0.0;
          grad_spin[s][0] = grad_spin[s][1] = grad_spin[s][2] = 0.0;
          tau_spin[s] = 0.0;
        }
        if (rho_spin[s] < 0.0 || !std::isfinite(rho_spin[s])) {
          error = "periodic k-point UKS quadrature encountered negative or non-finite spin density";
          return false;
        }
        if (needs_tau) {
          if (tau_spin[s] < 0.0 && tau_spin[s] > -1.0e-12) tau_spin[s] = 0.0;
          if (tau_spin[s] < 0.0 || !std::isfinite(tau_spin[s])) {
            error = "periodic k-point UKS r2SCAN quadrature encountered negative or non-finite tau";
            return false;
          }
        }
      }
      const double rho_tot = rho_spin[0] + rho_spin[1];
      electrons_out += wg * rho_tot;
      if (rho_tot == 0.0) continue;

      double exc_pt = 0.0;
      if (is_r2scan) {
        try {
          const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          vr_a[g] = wg * val.rho[0];
          vgx_a[g] = wg * val.gradient[0][0];
          vgy_a[g] = wg * val.gradient[0][1];
          vgz_a[g] = wg * val.gradient[0][2];
          vt_a[g] = wg * val.kinetic[0];
          vr_b[g] = wg * val.rho[1];
          vgx_b[g] = wg * val.gradient[1][0];
          vgy_b[g] = wg * val.gradient[1][1];
          vgz_b[g] = wg * val.gradient[1][2];
          vt_b[g] = wg * val.kinetic[1];
        } catch (const std::exception& exc) {
          error = std::string("shared r2SCAN UKS XC evaluator failed: ") + exc.what();
          return false;
        }
      } else if (is_program) {
        try {
          const auto val = semilocal_program->evaluate(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          vr_a[g] = wg * val.rho[0];
          vgx_a[g] = wg * val.gradient[0][0];
          vgy_a[g] = wg * val.gradient[0][1];
          vgz_a[g] = wg * val.gradient[0][2];
          vt_a[g] = wg * val.kinetic[0];
          vr_b[g] = wg * val.rho[1];
          vgx_b[g] = wg * val.gradient[1][0];
          vgy_b[g] = wg * val.gradient[1][1];
          vgz_b[g] = wg * val.gradient[1][2];
          vt_b[g] = wg * val.kinetic[1];
        } catch (const std::exception& exc) {
          error =
              std::string("periodic SemilocalPointProgram UKS XC evaluator failed: ") + exc.what();
          return false;
        }
      } else if (is_hse06) {
        const auto val = point::evaluate_hse06(rho_spin, grad_spin, exchange_sr_omega, 0.25);
        if (!val.valid) {
          error = "shared HSE06 UKS XC point evaluator rejected periodic k-point density feature";
          return false;
        }
        exc_pt = val.energy;
        vr_a[g] = wg * val.rho[0];
        vgx_a[g] = wg * val.gradient[0][0];
        vgy_a[g] = wg * val.gradient[0][1];
        vgz_a[g] = wg * val.gradient[0][2];
        vr_b[g] = wg * val.rho[1];
        vgx_b[g] = wg * val.gradient[1][0];
        vgy_b[g] = wg * val.gradient[1][1];
        vgz_b[g] = wg * val.gradient[1][2];
      } else {
        const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
        const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
        if (!val.valid) {
          error = "shared PBE UKS XC point evaluator rejected periodic k-point density feature";
          return false;
        }
        exc_pt = val.energy;
        vr_a[g] = wg * val.rho[0];
        vgx_a[g] = wg * val.gradient[0][0];
        vgy_a[g] = wg * val.gradient[0][1];
        vgz_a[g] = wg * val.gradient[0][2];
        vr_b[g] = wg * val.rho[1];
        vgx_b[g] = wg * val.gradient[1][0];
        vgy_b[g] = wg * val.gradient[1][1];
        vgz_b[g] = wg * val.gradient[1][2];
      }
      exc_out += wg * exc_pt;
      any_active = true;
    }

    if (any_active) {
      for (std::size_t m = 0; m < nk; ++m) {
        if (nk > 1u) {
          ws.load_ao_tile((*src_val)[m].data() + tile_off, (*src_gx)[m].data() + tile_off,
                          (*src_gy)[m].data() + tile_off, (*src_gz)[m].data() + tile_off, count,
                          nbf);
        }
        ws.accumulate_vxc(count, nbf, vr_a.data(), vgx_a.data(), vgy_a.data(), vgz_a.data(),
                          vt_a.data(), needs_tau, vxc_a_r[m].data(), vxc_a_i[m].data());
        ws.accumulate_vxc(count, nbf, vr_b.data(), vgx_b.data(), vgy_b.data(), vgz_b.data(),
                          vt_b.data(), needs_tau, vxc_b_r[m].data(), vxc_b_i[m].data());
      }
    }
  }

  finalize_hermitian_vxc(nbf, vxc_a_r, vxc_a_i, vxc_alpha_k_out);
  finalize_hermitian_vxc(nbf, vxc_b_r, vxc_b_i, vxc_beta_k_out);
  return true;
}

/** Exact analytic periodic k-point XC nuclear gradient and homogeneous strain
 * derivative (PBE and r2SCAN), including complex Bloch AO 1st/2nd derivatives,
 * rigid grid-point shifts, and real periodic Becke weight derivatives. */
bool evaluate_periodic_kpoints_xc_derivatives(
    const core::PeriodicCell& cell, const core::System& system,
    const std::vector<PeriodicGridShell>& shells,
    const std::vector<core::LatticeTranslation>& ao_trans, const PeriodicUnitCellGrid& grid,
    const GridSpec& spec, const std::vector<core::PeriodicKPoint>& kpoints, std::size_t nbf,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    PeriodicXcFunctional functional, double exchange_sr_omega,
    const SemilocalPointProgram* semilocal_program, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error,
    const std::vector<std::vector<std::complex<double>>>* densities_beta_k = nullptr) {
  const bool is_uks = (densities_beta_k != nullptr);
  const bool is_r2scan = (functional == PeriodicXcFunctional::R2scan);
  const bool is_hse06 = (functional == PeriodicXcFunctional::Hse06);
  const bool is_program = (functional == PeriodicXcFunctional::Program);
  if (is_program && (semilocal_program == nullptr || semilocal_program->evaluate == nullptr)) {
    error =
        "periodic k-point XC derivatives Program functional requires a valid SemilocalPointProgram";
    return false;
  }
  const bool needs_tau =
      is_r2scan || (is_program && (semilocal_program->ingredient_mask & 8u) != 0u);
  const std::size_t nat = system.atoms.size();
  const std::size_t npts = grid.size();
  const std::size_t nk = kpoints.size();
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if (grad_out == nullptr && strain_grad_out == nullptr) return true;
  if (npts == 0u || nat == 0u || nbf == 0u || nk == 0u) return true;

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_grad_out != nullptr);

  std::vector<std::size_t> ao_atom(nbf, 0u);
  for (const auto& sh : shells) {
    for (std::size_t a = 0; a < sh.ao_count; ++a) ao_atom[sh.ao_begin + a] = sh.atom_index;
  }

  PeriodicBeckeCluster cluster;
  if (!build_periodic_becke_cluster(cell, system, spec, cluster, error)) return false;
  const std::size_t m_base = cluster.images.size();

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const unsigned iters = spec.partition_iterations == 0u ? 3u : spec.partition_iterations;
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads = static_cast<unsigned>(
      std::min<std::size_t>(std::min(hw, 32u), std::max<std::size_t>(1u, npts / 256u)));

  std::vector<std::vector<double>> tls_grad;
  if (need_grad) tls_grad.assign(nthreads, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_strain(nthreads, std::array<double, 9>{});
  std::vector<std::string> tls_err(nthreads);

  auto worker = [&](unsigned tid) {
    const std::size_t begin = (npts * tid) / nthreads;
    const std::size_t end = (npts * (tid + 1u)) / nthreads;
    double* lg = need_grad ? tls_grad[tid].data() : nullptr;
    auto& ls = tls_strain[tid];

    const std::size_t kn = nk * nbf;
    std::vector<std::complex<double>> phi(kn), gx(kn), gy(kn), gz(kn);
    std::vector<std::complex<double>> hxx(kn), hxy(kn), hxz(kn), hyy(kn), hyz(kn), hzz(kn);
    std::vector<std::complex<double>> eps_g(need_strain ? 9u * kn : 0u);
    std::vector<std::complex<double>> eps_h(need_strain ? 18u * kn : 0u);
    std::vector<std::complex<double>> zm(kn), yx(kn), yy(kn), yz(kn);
    std::vector<std::complex<double>> zm_b(is_uks ? kn : 0u), yx_b(is_uks ? kn : 0u),
        yy_b(is_uks ? kn : 0u), yz_b(is_uks ? kn : 0u);
    std::vector<std::complex<double>> phases(nk);

    std::vector<double> c_val, c_gx, c_gy, c_gz, c_xx, c_xy, c_xz, c_yy, c_yz, c_zz;
    std::vector<double> c_eg, c_eh;
    std::vector<double> dists(m_base + 1u, 0.0);
    std::vector<double> cell_p(m_base + 1u, 0.0);
    std::vector<double> cell_w(m_base + 1u, 0.0);

    for (std::size_t g = begin; g < end; ++g) {
      const double wg = grid.weights[g];
      if (wg == 0.0) continue;
      const std::size_t owner = grid.owner_atom[g];
      const std::array<double, 3> r{grid.points[3u * g], grid.points[3u * g + 1u],
                                    grid.points[3u * g + 2u]};
      const std::array<double, 3> owner_shifted{grid.owner_shifted[3u * g],
                                                grid.owner_shifted[3u * g + 1u],
                                                grid.owner_shifted[3u * g + 2u]};
      const std::array<double, 3> pt_off{r[0] - owner_shifted[0], r[1] - owner_shifted[1],
                                         r[2] - owner_shifted[2]};

      std::fill(phi.begin(), phi.end(), std::complex<double>{0.0, 0.0});
      std::fill(gx.begin(), gx.end(), std::complex<double>{0.0, 0.0});
      std::fill(gy.begin(), gy.end(), std::complex<double>{0.0, 0.0});
      std::fill(gz.begin(), gz.end(), std::complex<double>{0.0, 0.0});
      std::fill(hxx.begin(), hxx.end(), std::complex<double>{0.0, 0.0});
      std::fill(hxy.begin(), hxy.end(), std::complex<double>{0.0, 0.0});
      std::fill(hxz.begin(), hxz.end(), std::complex<double>{0.0, 0.0});
      std::fill(hyy.begin(), hyy.end(), std::complex<double>{0.0, 0.0});
      std::fill(hyz.begin(), hyz.end(), std::complex<double>{0.0, 0.0});
      std::fill(hzz.begin(), hzz.end(), std::complex<double>{0.0, 0.0});
      if (need_strain) {
        std::fill(eps_g.begin(), eps_g.end(), std::complex<double>{0.0, 0.0});
        std::fill(eps_h.begin(), eps_h.end(), std::complex<double>{0.0, 0.0});
      }

      for (const auto& sh : shells) {
        const std::size_t ncart = sh.cart_components.size();
        const std::array<double, 3> diff{r[0] - sh.center[0], r[1] - sh.center[1],
                                         r[2] - sh.center[2]};
        const auto f_raw = cell.cartesian_to_fractional(diff);
        const std::array<std::int32_t, 3> n0{
            static_cast<std::int32_t>(std::round(f_raw[0])),
            static_cast<std::int32_t>(std::round(f_raw[1])),
            static_cast<std::int32_t>(std::round(f_raw[2])),
        };
        const std::array<double, 3> base_vec = cell.fractional_to_cartesian(
            {f_raw[0] - static_cast<double>(n0[0]), f_raw[1] - static_cast<double>(n0[1]),
             f_raw[2] - static_cast<double>(n0[2])});
        const double tr_break_sq = (std::sqrt(sh.cutoff_radius_sq) + half_diag) *
                                   (std::sqrt(sh.cutoff_radius_sq) + half_diag);

        for (const auto& tr : ao_trans) {
          if (tr.norm_squared > tr_break_sq) break;
          const double dx = base_vec[0] - tr.vector[0];
          const double dy = base_vec[1] - tr.vector[1];
          const double dz = base_vec[2] - tr.vector[2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > sh.cutoff_radius_sq) continue;

          double r0 = 0.0, r1 = 0.0, r2d = 0.0;
          for (const auto& prim : sh.primitives) {
            const double e = prim.coefficient * std::exp(-prim.exponent * r2);
            const double m2a = -2.0 * prim.exponent;
            r0 += e;
            r1 += m2a * e;
            r2d += m2a * m2a * e;
          }
          if (r0 == 0.0 && r1 == 0.0 && r2d == 0.0) continue;

          detail::CartesianPowers powers;
          powers.compute(sh.l, dx, dy, dz);
          const double* px = powers.px;
          const double* py = powers.py;
          const double* pz = powers.pz;

          c_val.resize(ncart);
          c_gx.resize(ncart);
          c_gy.resize(ncart);
          c_gz.resize(ncart);
          c_xx.resize(ncart);
          c_xy.resize(ncart);
          c_xz.resize(ncart);
          c_yy.resize(ncart);
          c_yz.resize(ncart);
          c_zz.resize(ncart);
          const double r_rel[3]{pt_off[0] - dx, pt_off[1] - dy, pt_off[2] - dz};

          for (std::size_t c = 0; c < ncart; ++c) {
            const auto& lc = sh.cart_components[c];
            const unsigned lx = lc[0], ly = lc[1], lz = lc[2];
            const double p = px[lx] * py[ly] * pz[lz];
            const double p_x =
                (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
            const double p_y =
                (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
            const double p_z =
                (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;
            const double p_xx =
                (lx > 1u) ? static_cast<double>(lx * (lx - 1u)) * px[lx - 2u] * py[ly] * pz[lz]
                          : 0.0;
            const double p_yy =
                (ly > 1u) ? static_cast<double>(ly * (ly - 1u)) * px[lx] * py[ly - 2u] * pz[lz]
                          : 0.0;
            const double p_zz =
                (lz > 1u) ? static_cast<double>(lz * (lz - 1u)) * px[lx] * py[ly] * pz[lz - 2u]
                          : 0.0;
            const double p_xy = (lx > 0u && ly > 0u) ? static_cast<double>(lx * ly) * px[lx - 1u] *
                                                           py[ly - 1u] * pz[lz]
                                                     : 0.0;
            const double p_xz = (lx > 0u && lz > 0u) ? static_cast<double>(lx * lz) * px[lx - 1u] *
                                                           py[ly] * pz[lz - 1u]
                                                     : 0.0;
            const double p_yz = (ly > 0u && lz > 0u) ? static_cast<double>(ly * lz) * px[lx] *
                                                           py[ly - 1u] * pz[lz - 1u]
                                                     : 0.0;

            c_val[c] = p * r0;
            c_gx[c] = p_x * r0 + p * dx * r1;
            c_gy[c] = p_y * r0 + p * dy * r1;
            c_gz[c] = p_z * r0 + p * dz * r1;
            c_xx[c] = p_xx * r0 + (2.0 * dx * p_x + p) * r1 + p * dx * dx * r2d;
            c_yy[c] = p_yy * r0 + (2.0 * dy * p_y + p) * r1 + p * dy * dy * r2d;
            c_zz[c] = p_zz * r0 + (2.0 * dz * p_z + p) * r1 + p * dz * dz * r2d;
            c_xy[c] = p_xy * r0 + (dy * p_x + dx * p_y) * r1 + p * dx * dy * r2d;
            c_xz[c] = p_xz * r0 + (dz * p_x + dx * p_z) * r1 + p * dx * dz * r2d;
            c_yz[c] = p_yz * r0 + (dz * p_y + dy * p_z) * r1 + p * dy * dz * r2d;
          }

          for (std::size_t m = 0; m < nk; ++m) {
            phases[m] = bloch_phase_cpu(kpoints[m].fractional, n0, tr.shift);
          }

          for (std::size_t a = 0; a < sh.ao_count; ++a) {
            const std::size_t mu = sh.ao_begin + a;
            const double* wrow = sh.cart_to_ao.data() + a * ncart;
            double v0 = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
            double vxx = 0.0, vxy = 0.0, vxz = 0.0, vyy = 0.0, vyz = 0.0, vzz = 0.0;
            for (std::size_t c = 0; c < ncart; ++c) {
              const double w = wrow[c];
              if (w == 0.0) continue;
              v0 += w * c_val[c];
              vx += w * c_gx[c];
              vy += w * c_gy[c];
              vz += w * c_gz[c];
              vxx += w * c_xx[c];
              vxy += w * c_xy[c];
              vxz += w * c_xz[c];
              vyy += w * c_yy[c];
              vyz += w * c_yz[c];
              vzz += w * c_zz[c];
            }
            for (std::size_t m = 0; m < nk; ++m) {
              const auto ph = phases[m];
              const std::size_t km = m * nbf + mu;
              phi[km] += v0 * ph;
              gx[km] += vx * ph;
              gy[km] += vy * ph;
              gz[km] += vz * ph;
              hxx[km] += vxx * ph;
              hxy[km] += vxy * ph;
              hxz[km] += vxz * ph;
              hyy[km] += vyy * ph;
              hyz[km] += vyz * ph;
              hzz[km] += vzz * ph;
              if (need_strain) {
                auto* eg = eps_g.data() + 9u * km;
                auto* eh = eps_h.data() + 18u * km;
                for (int b = 0; b < 3; ++b) {
                  const auto pr = ph * r_rel[b];
                  eg[0 * 3 + b] += vx * pr;
                  eg[1 * 3 + b] += vy * pr;
                  eg[2 * 3 + b] += vz * pr;
                  eh[0 * 3 + b] += vxx * pr;
                  eh[1 * 3 + b] += vxy * pr;
                  eh[2 * 3 + b] += vxz * pr;
                  eh[3 * 3 + b] += vyy * pr;
                  eh[4 * 3 + b] += vyz * pr;
                  eh[5 * 3 + b] += vzz * pr;
                }
              }
            }
          }
        }
      }

      double rho_spin[2]{0.0, 0.0};
      double grad_spin[2][3]{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      double tau_spin[2]{0.0, 0.0};
      if (!is_uks) {
        double rho_tot = 0.0, grx = 0.0, gry = 0.0, grz = 0.0, tau_tot = 0.0;
        for (std::size_t m = 0; m < nk; ++m) {
          const double wk = kpoints[m].weight;
          const auto* dm = densities_k[m].data();
          const std::size_t off = m * nbf;
          double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0, tk = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const auto* drow = dm + mu * nbf;
            std::complex<double> sz{0.0, 0.0}, syx{0.0, 0.0}, syy{0.0, 0.0}, syz{0.0, 0.0};
            for (std::size_t nu = 0; nu < nbf; ++nu) {
              const auto dmn = drow[nu];
              sz += dmn * std::conj(phi[off + nu]);
              syx += dmn * std::conj(gx[off + nu]);
              syy += dmn * std::conj(gy[off + nu]);
              syz += dmn * std::conj(gz[off + nu]);
            }
            zm[off + mu] = sz;
            yx[off + mu] = syx;
            yy[off + mu] = syy;
            yz[off + mu] = syz;
            rk += (phi[off + mu] * sz).real();
            gxk += (gx[off + mu] * sz).real();
            gyk += (gy[off + mu] * sz).real();
            gzk += (gz[off + mu] * sz).real();
            if (needs_tau) {
              tk += (gx[off + mu] * syx + gy[off + mu] * syy + gz[off + mu] * syz).real();
            }
          }
          rho_tot += wk * rk;
          grx += 2.0 * wk * gxk;
          gry += 2.0 * wk * gyk;
          grz += 2.0 * wk * gzk;
          tau_tot += 0.5 * wk * tk;
        }
        rho_spin[0] = rho_spin[1] = 0.5 * rho_tot;
        grad_spin[0][0] = grad_spin[1][0] = 0.5 * grx;
        grad_spin[0][1] = grad_spin[1][1] = 0.5 * gry;
        grad_spin[0][2] = grad_spin[1][2] = 0.5 * grz;
        tau_spin[0] = tau_spin[1] = 0.5 * tau_tot;
      } else {
        for (std::size_t m = 0; m < nk; ++m) {
          const double wk = kpoints[m].weight;
          const auto* da = densities_k[m].data();
          const auto* db = (*densities_beta_k)[m].data();
          const std::size_t off = m * nbf;
          double rk[2]{0.0, 0.0}, gxk[2]{0.0, 0.0}, gyk[2]{0.0, 0.0}, gzk[2]{0.0, 0.0},
              tk[2]{0.0, 0.0};
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const auto* drow_a = da + mu * nbf;
            const auto* drow_b = db + mu * nbf;
            std::complex<double> sza{0.0, 0.0}, syxa{0.0, 0.0}, syya{0.0, 0.0}, syza{0.0, 0.0};
            std::complex<double> szb{0.0, 0.0}, syxb{0.0, 0.0}, syyb{0.0, 0.0}, syzb{0.0, 0.0};
            for (std::size_t nu = 0; nu < nbf; ++nu) {
              const auto pnc = std::conj(phi[off + nu]);
              const auto gxc = std::conj(gx[off + nu]);
              const auto gyc = std::conj(gy[off + nu]);
              const auto gzc = std::conj(gz[off + nu]);
              const auto dma = drow_a[nu];
              const auto dmb = drow_b[nu];
              sza += dma * pnc;
              syxa += dma * gxc;
              syya += dma * gyc;
              syza += dma * gzc;
              szb += dmb * pnc;
              syxb += dmb * gxc;
              syyb += dmb * gyc;
              syzb += dmb * gzc;
            }
            zm[off + mu] = sza;
            yx[off + mu] = syxa;
            yy[off + mu] = syya;
            yz[off + mu] = syza;
            zm_b[off + mu] = szb;
            yx_b[off + mu] = syxb;
            yy_b[off + mu] = syyb;
            yz_b[off + mu] = syzb;
            rk[0] += (phi[off + mu] * sza).real();
            rk[1] += (phi[off + mu] * szb).real();
            gxk[0] += (gx[off + mu] * sza).real();
            gxk[1] += (gx[off + mu] * szb).real();
            gyk[0] += (gy[off + mu] * sza).real();
            gyk[1] += (gy[off + mu] * szb).real();
            gzk[0] += (gz[off + mu] * sza).real();
            gzk[1] += (gz[off + mu] * szb).real();
            if (needs_tau) {
              tk[0] += (gx[off + mu] * syxa + gy[off + mu] * syya + gz[off + mu] * syza).real();
              tk[1] += (gx[off + mu] * syxb + gy[off + mu] * syyb + gz[off + mu] * syzb).real();
            }
          }
          for (int s = 0; s < 2; ++s) {
            rho_spin[s] += wk * rk[s];
            grad_spin[s][0] += 2.0 * wk * gxk[s];
            grad_spin[s][1] += 2.0 * wk * gyk[s];
            grad_spin[s][2] += 2.0 * wk * gzk[s];
            tau_spin[s] += 0.5 * wk * tk[s];
          }
        }
      }

      for (int s = 0; s < 2; ++s) {
        if (rho_spin[s] < 0.0 && rho_spin[s] > -1.0e-12) {
          rho_spin[s] = 0.0;
          grad_spin[s][0] = grad_spin[s][1] = grad_spin[s][2] = 0.0;
          tau_spin[s] = 0.0;
        }
        if (rho_spin[s] < 0.0 || !std::isfinite(rho_spin[s])) {
          if (tls_err[tid].empty()) {
            tls_err[tid] =
                "periodic k-point XC gradient encountered negative or non-finite density";
          }
          return;
        }
        if (needs_tau) {
          if (tau_spin[s] < 0.0 && tau_spin[s] > -1.0e-12) tau_spin[s] = 0.0;
          if (tau_spin[s] < 0.0 || !std::isfinite(tau_spin[s])) {
            if (tls_err[tid].empty()) {
              tls_err[tid] =
                  "periodic k-point r2SCAN XC gradient encountered negative or non-finite tau";
            }
            return;
          }
        }
      }
      if (rho_spin[0] + rho_spin[1] == 0.0) continue;

      double exc_pt = 0.0;
      double vr[2]{0.0, 0.0}, vgx[2]{0.0, 0.0}, vgy[2]{0.0, 0.0}, vgz[2]{0.0, 0.0}, vt[2]{0.0, 0.0};
      if (is_r2scan) {
        try {
          const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          for (int s = 0; s < 2; ++s) {
            vr[s] = wg * val.rho[s];
            vgx[s] = wg * val.gradient[s][0];
            vgy[s] = wg * val.gradient[s][1];
            vgz[s] = wg * val.gradient[s][2];
            vt[s] = wg * val.kinetic[s];
          }
        } catch (const std::exception& exc) {
          if (tls_err[tid].empty()) {
            tls_err[tid] = std::string("shared r2SCAN XC evaluator failed: ") + exc.what();
          }
          return;
        }
      } else if (is_program) {
        try {
          const auto val = semilocal_program->evaluate(rho_spin, grad_spin, tau_spin);
          exc_pt = val.energy;
          for (int s = 0; s < 2; ++s) {
            vr[s] = wg * val.rho[s];
            vgx[s] = wg * val.gradient[s][0];
            vgy[s] = wg * val.gradient[s][1];
            vgz[s] = wg * val.gradient[s][2];
            vt[s] = wg * val.kinetic[s];
          }
        } catch (const std::exception& exc) {
          if (tls_err[tid].empty()) {
            tls_err[tid] =
                std::string("periodic SemilocalPointProgram XC evaluator failed: ") + exc.what();
          }
          return;
        }
      } else if (is_hse06) {
        const auto val = point::evaluate_hse06(rho_spin, grad_spin, exchange_sr_omega, 0.25);
        if (!val.valid) {
          if (tls_err[tid].empty()) {
            tls_err[tid] = "shared HSE06 XC evaluator rejected density during k-point derivatives";
          }
          return;
        }
        exc_pt = val.energy;
        for (int s = 0; s < 2; ++s) {
          vr[s] = wg * val.rho[s];
          vgx[s] = wg * val.gradient[s][0];
          vgy[s] = wg * val.gradient[s][1];
          vgz[s] = wg * val.gradient[s][2];
        }
      } else {
        const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
        const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
        if (!val.valid) {
          if (tls_err[tid].empty()) {
            tls_err[tid] = "shared PBE XC evaluator rejected density during k-point derivatives";
          }
          return;
        }
        exc_pt = val.energy;
        for (int s = 0; s < 2; ++s) {
          vr[s] = wg * val.rho[s];
          vgx[s] = wg * val.gradient[s][0];
          vgy[s] = wg * val.gradient[s][1];
          vgz[s] = wg * val.gradient[s][2];
        }
      }

      const int nspin_passes = is_uks ? 2 : 1;
      const std::complex<double>* zm_ptrs[2]{zm.data(), is_uks ? zm_b.data() : nullptr};
      const std::complex<double>* yx_ptrs[2]{yx.data(), is_uks ? yx_b.data() : nullptr};
      const std::complex<double>* yy_ptrs[2]{yy.data(), is_uks ? yy_b.data() : nullptr};
      const std::complex<double>* yz_ptrs[2]{yz.data(), is_uks ? yz_b.data() : nullptr};

      if (need_grad) {
        double sum_ao[3]{0.0, 0.0, 0.0};
        for (int s = 0; s < nspin_passes; ++s) {
          for (std::size_t m = 0; m < nk; ++m) {
            const double m2w = -2.0 * kpoints[m].weight;
            const std::size_t off = m * nbf;
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              const std::size_t km = off + mu;
              const std::size_t at = ao_atom[mu];
              const auto zmu = zm_ptrs[s][km];
              const auto yxmu = yx_ptrs[s][km];
              const auto yymu = yy_ptrs[s][km];
              const auto yzmu = yz_ptrs[s][km];
              const auto c1 = m2w * (vr[s] * zmu + vgx[s] * yxmu + vgy[s] * yymu + vgz[s] * yzmu);
              const auto hx_c = m2w * (vgx[s] * zmu + vt[s] * yxmu);
              const auto hy_c = m2w * (vgy[s] * zmu + vt[s] * yymu);
              const auto hz_c = m2w * (vgz[s] * zmu + vt[s] * yzmu);
              const double d_x =
                  (c1 * gx[km] + hx_c * hxx[km] + hy_c * hxy[km] + hz_c * hxz[km]).real();
              const double d_y =
                  (c1 * gy[km] + hx_c * hxy[km] + hy_c * hyy[km] + hz_c * hyz[km]).real();
              const double d_z =
                  (c1 * gz[km] + hx_c * hxz[km] + hy_c * hyz[km] + hz_c * hzz[km]).real();
              lg[3u * at] += d_x;
              lg[3u * at + 1u] += d_y;
              lg[3u * at + 2u] += d_z;
              sum_ao[0] += d_x;
              sum_ao[1] += d_y;
              sum_ao[2] += d_z;
            }
          }
        }
        lg[3u * owner] -= sum_ao[0];
        lg[3u * owner + 1u] -= sum_ao[1];
        lg[3u * owner + 2u] -= sum_ao[2];
      }
      if (need_strain) {
        for (int s = 0; s < nspin_passes; ++s) {
          for (std::size_t m = 0; m < nk; ++m) {
            const double m2w = -2.0 * kpoints[m].weight;
            const std::size_t off = m * nbf;
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              const std::size_t km = off + mu;
              const auto zmu = zm_ptrs[s][km];
              const auto yxmu = yx_ptrs[s][km];
              const auto yymu = yy_ptrs[s][km];
              const auto yzmu = yz_ptrs[s][km];
              const auto c1 = m2w * (vr[s] * zmu + vgx[s] * yxmu + vgy[s] * yymu + vgz[s] * yzmu);
              const auto hx_c = m2w * (vgx[s] * zmu + vt[s] * yxmu);
              const auto hy_c = m2w * (vgy[s] * zmu + vt[s] * yymu);
              const auto hz_c = m2w * (vgz[s] * zmu + vt[s] * yzmu);
              const auto* eg = eps_g.data() + 9u * km;
              const auto* eh = eps_h.data() + 18u * km;
              for (int b = 0; b < 3; ++b) {
                ls[static_cast<std::size_t>(0 * 3 + b)] +=
                    (c1 * eg[0 * 3 + b] + hx_c * eh[0 * 3 + b] + hy_c * eh[1 * 3 + b] +
                     hz_c * eh[2 * 3 + b])
                        .real();
                ls[static_cast<std::size_t>(1 * 3 + b)] +=
                    (c1 * eg[1 * 3 + b] + hx_c * eh[1 * 3 + b] + hy_c * eh[3 * 3 + b] +
                     hz_c * eh[4 * 3 + b])
                        .real();
                ls[static_cast<std::size_t>(2 * 3 + b)] +=
                    (c1 * eg[2 * 3 + b] + hx_c * eh[2 * 3 + b] + hy_c * eh[4 * 3 + b] +
                     hz_c * eh[5 * 3 + b])
                        .real();
              }
            }
          }
        }
      }

      // Real periodic Becke partition weight nuclear & strain derivatives (identical to Gamma).
      const double eps_w = wg * exc_pt;
      if (eps_w == 0.0) continue;
      const double r_owner =
          std::sqrt(pt_off[0] * pt_off[0] + pt_off[1] * pt_off[1] + pt_off[2] * pt_off[2]);
      std::size_t owner_local_idx = std::numeric_limits<std::size_t>::max();
      for (std::size_t a = 0; a < m_base; ++a) {
        const auto& im = cluster.images[a];
        const double dx = r[0] - im.pos[0];
        const double dy = r[1] - im.pos[1];
        const double dz = r[2] - im.pos[2];
        dists[a] = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (owner_local_idx == std::numeric_limits<std::size_t>::max() && im.atom == owner) {
          const double odx = im.pos[0] - owner_shifted[0];
          const double ody = im.pos[1] - owner_shifted[1];
          const double odz = im.pos[2] - owner_shifted[2];
          if (odx * odx + ody * ody + odz * odz < 1.0e-18) owner_local_idx = a;
        }
      }
      const bool extra_owner = (owner_local_idx == std::numeric_limits<std::size_t>::max());
      const std::size_t m_tot = extra_owner ? (m_base + 1u) : m_base;
      if (extra_owner) {
        owner_local_idx = m_base;
        dists[m_base] = r_owner;
      }
      if (m_tot <= 1u) continue;
      if (!evaluate_periodic_becke_weights(cluster, dists, extra_owner, owner, owner_shifted, iters,
                                           cell_w, cell_p)) {
        continue;
      }
      if (cell_w[owner_local_idx] <= kBeckeWeightFloor) continue;

      auto accumulate_pair = [&](std::size_t a, std::size_t b, std::size_t atom_a,
                                 std::size_t atom_b, const std::array<double, 3>& pos_a,
                                 const std::array<double, 3>& pos_b, double rab_x, double rab_y,
                                 double rab_z, double inv_rab, double inv_rab2, double a_adj) {
        if (inv_rab == 0.0) return;
        const bool same_owner_atoms = (atom_a == owner && atom_b == owner);
        if (!need_strain && same_owner_atoms) return;
        const double coef_a = ((a == owner_local_idx) ? 1.0 : 0.0) - cell_w[a];
        const double coef_b = ((b == owner_local_idx) ? 1.0 : 0.0) - cell_w[b];
        if (std::abs(coef_a) < 1.0e-18 && std::abs(coef_b) < 1.0e-18) return;
        const double ra = dists[a];
        const double rb = dists[b];
        const double mu = std::clamp((ra - rb) * inv_rab, -1.0, 1.0);
        const double nu = mu + a_adj * (1.0 - mu * mu);
        double s_ab = 0.0, ds_dnu = 0.0;
        becke_step_and_deriv(nu, iters, s_ab, ds_dnu);
        if (ds_dnu == 0.0) return;
        const double ds_dmu = ds_dnu * (1.0 - 2.0 * a_adj * mu);
        double d_ab = 0.0;
        if (s_ab > 1.0e-15 && coef_a != 0.0) d_ab += coef_a * (ds_dmu / s_ab);
        if (1.0 - s_ab > 1.0e-15 && coef_b != 0.0) d_ab -= coef_b * (ds_dmu / (1.0 - s_ab));
        if (d_ab == 0.0) return;
        const double scale = eps_w * d_ab;

        double gra_x = -mu * rab_x * inv_rab2;
        double gra_y = -mu * rab_y * inv_rab2;
        double gra_z = -mu * rab_z * inv_rab2;
        if (ra > kZeroDistEps) {
          const double inv_ra_rab = inv_rab / ra;
          gra_x -= (r[0] - pos_a[0]) * inv_ra_rab;
          gra_y -= (r[1] - pos_a[1]) * inv_ra_rab;
          gra_z -= (r[2] - pos_a[2]) * inv_ra_rab;
        }
        double grb_x = mu * rab_x * inv_rab2;
        double grb_y = mu * rab_y * inv_rab2;
        double grb_z = mu * rab_z * inv_rab2;
        if (rb > kZeroDistEps) {
          const double inv_rb_rab = inv_rab / rb;
          grb_x += (r[0] - pos_b[0]) * inv_rb_rab;
          grb_y += (r[1] - pos_b[1]) * inv_rb_rab;
          grb_z += (r[2] - pos_b[2]) * inv_rb_rab;
        }

        if (need_grad && !same_owner_atoms) {
          lg[3u * atom_a] += scale * gra_x;
          lg[3u * atom_a + 1u] += scale * gra_y;
          lg[3u * atom_a + 2u] += scale * gra_z;
          lg[3u * atom_b] += scale * grb_x;
          lg[3u * atom_b + 1u] += scale * grb_y;
          lg[3u * atom_b + 2u] += scale * grb_z;
          lg[3u * owner] -= scale * (gra_x + grb_x);
          lg[3u * owner + 1u] -= scale * (gra_y + grb_y);
          lg[3u * owner + 2u] -= scale * (gra_z + grb_z);
        }
        if (need_strain) {
          const double rel_a[3]{pos_a[0] - owner_shifted[0], pos_a[1] - owner_shifted[1],
                                pos_a[2] - owner_shifted[2]};
          const double rel_b[3]{pos_b[0] - owner_shifted[0], pos_b[1] - owner_shifted[1],
                                pos_b[2] - owner_shifted[2]};
          const double gra[3]{gra_x, gra_y, gra_z};
          const double grb[3]{grb_x, grb_y, grb_z};
          for (int ax = 0; ax < 3; ++ax) {
            for (int bx = 0; bx < 3; ++bx) {
              ls[static_cast<std::size_t>(3 * ax + bx)] +=
                  scale * (gra[ax] * rel_a[bx] + grb[ax] * rel_b[bx]);
            }
          }
        }
      };

      // Visit only pairs where at least one endpoint is active (owner or cell_w >= 1e-18).
      for (std::size_t a = 0; a < m_base; ++a) {
        if (a != owner_local_idx && cell_w[a] < 1.0e-18) continue;
        const auto& ima = cluster.images[a];
        const double* inv_row = cluster.inv_rab.data() + a * m_base;
        const double* inv2_row = cluster.inv_rab2.data() + a * m_base;
        const double* adj_row = cluster.pair_a_adj.data() + a * m_base;
        const double* vec_row = cluster.rab_vec.data() + 3u * a * m_base;
        for (std::size_t b = 0; b < m_base; ++b) {
          if (b == a) continue;
          const bool b_active = (b == owner_local_idx || cell_w[b] >= 1.0e-18);
          if (b_active && b > a) continue;
          const auto& imb = cluster.images[b];
          accumulate_pair(a, b, ima.atom, imb.atom, ima.pos, imb.pos, vec_row[3u * b],
                          vec_row[3u * b + 1u], vec_row[3u * b + 2u], inv_row[b], inv2_row[b],
                          adj_row[b]);
        }
      }
      if (extra_owner) {
        for (std::size_t b = 0; b < m_base; ++b) {
          const auto& imb = cluster.images[b];
          const double dx = owner_shifted[0] - imb.pos[0];
          const double dy = owner_shifted[1] - imb.pos[1];
          const double dz = owner_shifted[2] - imb.pos[2];
          const double d2 = dx * dx + dy * dy + dz * dz;
          const double d = std::sqrt(d2);
          if (d < kZeroDistEps) continue;
          accumulate_pair(m_base, b, owner, imb.atom, owner_shifted, imb.pos, dx, dy, dz, 1.0 / d,
                          1.0 / d2, cluster.a_adj_atom[owner * nat + imb.atom]);
        }
      }
    }
  };

  if (nthreads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    std::exception_ptr first_exc;
    std::mutex exc_mutex;
    struct ThreadJoinGuard {
      std::vector<std::thread>& ts;
      ~ThreadJoinGuard() {
        for (auto& th : ts) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{threads};
    try {
      for (unsigned tid = 0; tid < nthreads; ++tid) {
        threads.emplace_back([&, tid]() {
          try {
            worker(tid);
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
          }
        });
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
  }
  for (unsigned tid = 0; tid < nthreads; ++tid) {
    if (!tls_err[tid].empty()) {
      error = tls_err[tid];
      return false;
    }
    if (need_grad) {
      for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_grad[tid][k];
    }
    if (need_strain) {
      for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_strain[tid][k];
    }
  }
  return true;
}

bool run_periodic_kpoints_rks_cpu_impl(const core::PeriodicCell& cell,
                                       const core::System& normalized_orb,
                                       const core::System& normalized_aux,
                                       const std::vector<core::PeriodicKPoint>& raw_kpoints,
                                       const PeriodicRksOptions& options,
                                       const integrals::PeriodicGaussianOptions& gopt,
                                       PeriodicRksResult& result, std::string& error) {
  std::vector<core::PeriodicKPoint> kpoints = raw_kpoints;
  const std::size_t nk = kpoints.size();
  double weight_sum = 0.0;
  for (const auto& kp : kpoints) weight_sum += kp.weight;
  if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
    error = "periodic k-point weights must have a strictly positive finite sum";
    return false;
  }
  for (auto& kp : kpoints) kp.weight /= weight_sum;
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);
  std::array<std::size_t, 3> pbe0_kmesh{1u, 1u, 1u};
  if (is_pbe0) {
    if (!integrals::infer_uniform_kpoint_mesh(kpoints, pbe0_kmesh, error)) return false;
  }
  integrals::PeriodicOneElectronKPoints one_e;
  if (!integrals::build_periodic_one_electron_kpoints(cell, normalized_orb, kpoints, gopt, one_e,
                                                      error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const bool is_smeared = (options.occupation_scheme != core::PeriodicOccupationScheme::Fixed);
  const std::size_t nocc = static_cast<std::size_t>(normalized_orb.electron_count / 2);
  const double target_nelec = static_cast<double>(normalized_orb.electron_count);
  std::vector<double> k_weights(nk, 0.0);
  for (std::size_t m = 0; m < nk; ++m) k_weights[m] = kpoints[m].weight;

  std::vector<std::vector<std::complex<double>>> x_k(nk);
  std::vector<std::size_t> nmo_k(nk, 0u);
  std::size_t min_nmo = nbf;
  double total_mo_capacity = 0.0;
  for (std::size_t m = 0; m < nk; ++m) {
    if (!build_periodic_canonical_orthogonalizer_complex(
            one_e.overlap_k[m], nbf, options.overlap_lindep_threshold, x_k[m], nmo_k[m], error)) {
      return false;
    }
    if (!is_smeared && nocc > nmo_k[m]) {
      error = "periodic Bloch basis has fewer linearly independent orbitals than occupied pairs";
      return false;
    }
    total_mo_capacity += 2.0 * k_weights[m] * static_cast<double>(nmo_k[m]);
    min_nmo = std::min(min_nmo, nmo_k[m]);
  }
  if (is_smeared && target_nelec > total_mo_capacity + 1.0e-12) {
    error =
        "periodic Bloch basis has fewer linearly independent orbitals than required for target "
        "electron count";
    return false;
  }

  integrals::PeriodicRsGdfKPoints df;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, normalized_orb, normalized_aux, kpoints,
                                                one_e.overlap_k, gopt, df, error)) {
    return false;
  }

  double madelung_const = 0.0;
  std::array<double, 9> d_madelung_d_eps{};
  integrals::PeriodicRsGdfKPointsExchange exx_df;
  integrals::PeriodicGaussianOptions gopt_exx = gopt;
  if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
  if (has_exx) {
    if (is_pbe0 &&
        !integrals::evaluate_periodic_madelung_constant(
            cell, pbe0_kmesh, options.ewald_eta_override, options.screening_tolerance,
            madelung_const, options.compute_stress ? &d_madelung_d_eps : nullptr, error)) {
      return false;
    }
    if (!integrals::build_periodic_rs_gdf_kpoints_exchange(cell, normalized_orb, normalized_aux,
                                                           kpoints, one_e.overlap_k, gopt_exx,
                                                           exx_df, error)) {
      return false;
    }
  }

  auto triple_hermitian_complex = [nbf](const std::vector<std::complex<double>>& a,
                                        const std::vector<std::complex<double>>& b) {
    std::vector<std::complex<double>> ab(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const auto aik = a[i * nbf + k];
        if (aik == std::complex<double>{0.0, 0.0}) continue;
        for (std::size_t j = 0; j < nbf; ++j) {
          ab[i * nbf + j] += aik * b[k * nbf + j];
        }
      }
    }
    std::vector<std::complex<double>> out(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const auto abik = ab[i * nbf + k];
        if (abik == std::complex<double>{0.0, 0.0}) continue;
        for (std::size_t j = 0; j < nbf; ++j) {
          out[i * nbf + j] += abik * a[k * nbf + j];
        }
      }
    }
    for (std::size_t i = 0; i < nbf; ++i) {
      out[i * nbf + i] = {out[i * nbf + i].real(), 0.0};
      for (std::size_t j = 0; j < i; ++j) {
        const auto sym = 0.5 * (out[i * nbf + j] + std::conj(out[j * nbf + i]));
        out[i * nbf + j] = sym;
        out[j * nbf + i] = std::conj(sym);
      }
    }
    return out;
  };

  PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, normalized_orb, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }
  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(normalized_orb, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  std::array<std::int32_t, 3> ao_bounds{};
  if (!cell.direct_search_bounds(max_shell_r, 0.5, ao_bounds, error)) return false;
  const auto& dnorms = cell.direct_norms();
  const double ao_max_r = max_shell_r + 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(ao_max_r, core::kDefaultMaxLatticeImages, true, ao_trans,
                                           error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  // Bounded complex AO-grid precomputation cache (falls back to streaming if > 128 MiB).
  PeriodicAoGridCacheKPoints ao_cache;
  if (grid.size() > 0u && nbf > 0u && nk > 0u &&
      grid.size() <= kMaxPrecomputedAoGridBytes / (4u * nk * nbf * sizeof(std::complex<double>))) {
    evaluate_periodic_ao_tile_kpoints(cell, grid_shells, ao_trans, kpoints, grid.points.data(),
                                      grid.size(), nbf, ao_cache.val_k, ao_cache.gx_k,
                                      ao_cache.gy_k, ao_cache.gz_k);
    ao_cache.populated = true;
  }

  std::vector<std::vector<std::complex<double>>> hcore_k(nk);
  std::vector<std::vector<double>> eps_k(nk);
  std::vector<std::vector<std::complex<double>>> coeff_k(nk);
  std::vector<std::vector<std::complex<double>>> densities_k(nk);
  detail::PeriodicSmearedOccupationResult smeared_occ;
  double current_entropy = 0.0;
  double current_fermi = 0.0;
  for (std::size_t m = 0; m < nk; ++m) {
    hcore_k[m].resize(nbf * nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      hcore_k[m][i] = one_e.kinetic_k[m][i] + one_e.nuclear_k[m][i];
    }
    solve_canonical_roothaan_complex(hcore_k[m], x_k[m], nbf, nmo_k[m], eps_k[m], coeff_k[m]);
  }
  if (is_smeared) {
    if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                    options.smearing_width_eh, target_nelec, eps_k,
                                                    k_weights, smeared_occ, error)) {
      return false;
    }
    current_entropy = smeared_occ.entropy_energy;
    current_fermi = smeared_occ.fermi_level;
    for (std::size_t m = 0; m < nk; ++m) {
      densities_k[m] =
          density_from_occupations_complex(coeff_k[m], smeared_occ.occupations_k[m], nbf, nmo_k[m]);
    }
  } else {
    for (std::size_t m = 0; m < nk; ++m) {
      densities_k[m] = density_from_canonical_orbitals_complex(coeff_k[m], nbf, nmo_k[m], nocc);
    }
  }

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);

  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  double last_de = std::numeric_limits<double>::infinity();
  double last_drms = std::numeric_limits<double>::infinity();
  double last_rrms = std::numeric_limits<double>::infinity();
  bool converged = false;
  unsigned iter = 0;

  std::vector<std::vector<std::complex<double>>> j_k, vxc_k, k_k;
  std::vector<std::vector<std::complex<double>>> fock_k(
      nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  double exc = 0.0, quad_e = 0.0, total_e = 0.0;
  double e_kin = 0.0, e_nuc = 0.0, e_j = 0.0, e_exx = 0.0;

  const std::size_t flat_dim = 2u * nk * nbf * nbf;
  std::vector<double> fock_flat(flat_dim, 0.0);
  std::vector<double> res_flat(flat_dim, 0.0);

  for (iter = 1u; iter <= options.max_iterations; ++iter) {
    if (!df.build_coulomb_j(densities_k, j_k, error)) return false;
    if (has_exx && !exx_df.build_exchange_k(densities_k, k_k, error)) return false;
    if (!integrate_periodic_kpoints_rks(cell, grid_shells, ao_trans, grid, kpoints, nbf, ao_cache,
                                        densities_k, options.xc_functional,
                                        options.exchange_sr_omega, options.semilocal_program, exc,
                                        quad_e, vxc_k, error)) {
      return false;
    }

    e_kin = 0.0;
    e_nuc = 0.0;
    e_j = 0.0;
    e_exx = 0.0;
    double res_sq_sum = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      const double sqrt_wk = std::sqrt(wk);
      if (has_exx) {
        if (is_pbe0) {
          const auto sds = triple_hermitian_complex(one_e.overlap_k[m], densities_k[m]);
          for (std::size_t i = 0; i < nbf * nbf; ++i) k_k[m][i] += madelung_const * sds[i];
        }
        for (std::size_t i = 0; i < nbf * nbf; ++i) {
          fock_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_k[m][i] - (0.5 * ax) * k_k[m][i];
          fock_flat[2u * (m * nbf * nbf + i)] = fock_k[m][i].real();
          fock_flat[2u * (m * nbf * nbf + i) + 1u] = fock_k[m][i].imag();
        }
        e_exx += (-0.25 * ax) * wk * trace_product_hermitian(densities_k[m], k_k[m]);
      } else {
        for (std::size_t i = 0; i < nbf * nbf; ++i) {
          fock_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_k[m][i];
          fock_flat[2u * (m * nbf * nbf + i)] = fock_k[m][i].real();
          fock_flat[2u * (m * nbf * nbf + i) + 1u] = fock_k[m][i].imag();
        }
      }
      e_kin += wk * trace_product_hermitian(densities_k[m], one_e.kinetic_k[m]);
      e_nuc += wk * trace_product_hermitian(densities_k[m], one_e.nuclear_k[m]);
      e_j += 0.5 * wk * trace_product_hermitian(densities_k[m], j_k[m]);

      const auto res_m =
          commutator_residual_complex(fock_k[m], densities_k[m], one_e.overlap_k[m], nbf);
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        const double rr = res_m[i].real();
        const double ri = res_m[i].imag();
        res_sq_sum += wk * (rr * rr + ri * ri);
        res_flat[2u * (m * nbf * nbf + i)] = sqrt_wk * rr;
        res_flat[2u * (m * nbf * nbf + i) + 1u] = sqrt_wk * ri;
      }
    }
    const double internal_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx;
    total_e = internal_e + current_entropy;
    last_rrms = std::sqrt(res_sq_sum / static_cast<double>(nbf * nbf));
    if (std::isfinite(prev_energy)) last_de = std::abs(total_e - prev_energy);

    if (iter > 1u && last_de <= options.energy_tolerance &&
        last_drms <= options.density_tolerance &&
        last_rrms <= std::max(1.0e-5, 10.0 * options.density_tolerance)) {
      converged = true;
      break;
    }

    const auto extrap_flat = diis.update(fock_flat, res_flat);
    for (std::size_t m = 0; m < nk; ++m) {
      std::vector<std::complex<double>> f_ext(nbf * nbf);
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        f_ext[i] = {extrap_flat[2u * (m * nbf * nbf + i)],
                    extrap_flat[2u * (m * nbf * nbf + i) + 1u]};
      }
      solve_canonical_roothaan_complex(f_ext, x_k[m], nbf, nmo_k[m], eps_k[m], coeff_k[m]);
    }
    if (is_smeared) {
      if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                      options.smearing_width_eh, target_nelec,
                                                      eps_k, k_weights, smeared_occ, error)) {
        return false;
      }
      current_entropy = smeared_occ.entropy_energy;
      current_fermi = smeared_occ.fermi_level;
    }
    double ddiff_sq = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      auto next_d = is_smeared
                        ? density_from_occupations_complex(coeff_k[m], smeared_occ.occupations_k[m],
                                                           nbf, nmo_k[m])
                        : density_from_canonical_orbitals_complex(coeff_k[m], nbf, nmo_k[m], nocc);
      const double wk = kpoints[m].weight;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        const auto diff = next_d[i] - densities_k[m][i];
        ddiff_sq += wk * (diff.real() * diff.real() + diff.imag() * diff.imag());
      }
      densities_k[m] = std::move(next_d);
    }
    last_drms = std::sqrt(ddiff_sq / static_cast<double>(nbf * nbf));
    prev_energy = total_e;
  }

  // Strict final physical verification at the converged density.
  if (!df.build_coulomb_j(densities_k, j_k, error)) return false;
  if (has_exx && !exx_df.build_exchange_k(densities_k, k_k, error)) return false;
  if (!integrate_periodic_kpoints_rks(cell, grid_shells, ao_trans, grid, kpoints, nbf, ao_cache,
                                      densities_k, options.xc_functional, options.exchange_sr_omega,
                                      options.semilocal_program, exc, quad_e, vxc_k, error)) {
    return false;
  }
  e_kin = 0.0;
  e_nuc = 0.0;
  e_j = 0.0;
  e_exx = 0.0;
  double mad_dsds_trace = 0.0;
  double elec_count = 0.0;
  double final_res_sq = 0.0;
  for (std::size_t m = 0; m < nk; ++m) {
    const double wk = kpoints[m].weight;
    if (has_exx) {
      if (is_pbe0) {
        const auto sds = triple_hermitian_complex(one_e.overlap_k[m], densities_k[m]);
        mad_dsds_trace += wk * trace_product_hermitian(densities_k[m], sds);
        for (std::size_t i = 0; i < nbf * nbf; ++i) k_k[m][i] += madelung_const * sds[i];
      }
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fock_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_k[m][i] - (0.5 * ax) * k_k[m][i];
      }
      e_exx += (-0.25 * ax) * wk * trace_product_hermitian(densities_k[m], k_k[m]);
    } else {
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fock_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_k[m][i];
      }
    }
    e_kin += wk * trace_product_hermitian(densities_k[m], one_e.kinetic_k[m]);
    e_nuc += wk * trace_product_hermitian(densities_k[m], one_e.nuclear_k[m]);
    e_j += 0.5 * wk * trace_product_hermitian(densities_k[m], j_k[m]);
    elec_count += wk * trace_product_hermitian(densities_k[m], one_e.overlap_k[m]);
    const auto res_m =
        commutator_residual_complex(fock_k[m], densities_k[m], one_e.overlap_k[m], nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      final_res_sq += wk * (res_m[i].real() * res_m[i].real() + res_m[i].imag() * res_m[i].imag());
    }
  }
  const double internal_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx;
  // Refresh entropy/chemical potential from the final physical Fock only when
  // converged; unconverged results retain the entropy paired with the density
  // used to evaluate internal_e.
  if (converged && is_smeared) {
    for (std::size_t m = 0; m < nk; ++m) {
      solve_canonical_roothaan_complex(fock_k[m], x_k[m], nbf, nmo_k[m], eps_k[m], coeff_k[m]);
    }
    if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                    options.smearing_width_eh, target_nelec, eps_k,
                                                    k_weights, smeared_occ, error)) {
      return false;
    }
    current_entropy = smeared_occ.entropy_energy;
    current_fermi = smeared_occ.fermi_level;
  }
  total_e = internal_e + current_entropy;
  last_rrms = std::sqrt(final_res_sq / static_cast<double>(nbf * nbf));

  if (options.compute_forces || options.compute_stress) {
    std::vector<std::vector<std::complex<double>>> w_mats_k(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      if (!is_smeared) {
        solve_canonical_roothaan_complex(fock_k[m], x_k[m], nbf, nmo_k[m], eps_k[m], coeff_k[m]);
        w_mats_k[m] = energy_weighted_density_complex(coeff_k[m], eps_k[m], nbf, nmo_k[m], nocc);
      } else {
        w_mats_k[m] = energy_weighted_density_occupations_complex(
            coeff_k[m], eps_k[m], smeared_occ.occupations_k[m], nbf, nmo_k[m]);
      }
      if (is_pbe0) {
        // Explicit dS derivative of E_K^mad = -(ax/4) xi_Mad sum w_m Tr[D S D S]
        // enters -Tr[W_eff dS] via W_eff += +(ax/2) xi_Mad (D S D).
        const auto dsd = triple_hermitian_complex(densities_k[m], one_e.overlap_k[m]);
        const double fac = 0.5 * ax * madelung_const;
        for (std::size_t i = 0; i < nbf * nbf; ++i) w_mats_k[m][i] += fac * dsd[i];
      }
    }

    std::vector<double> g_ion, g_1e, g_df, g_exx, g_xc;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_exx{}, s_xc{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_exx = options.compute_forces ? &g_exx : nullptr;
    std::vector<double>* p_g_xc = options.compute_forces ? &g_xc : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
    std::array<double, 9>* p_s_exx = options.compute_stress ? &s_exx : nullptr;
    std::array<double, 9>* p_s_xc = options.compute_stress ? &s_xc : nullptr;

    if (!integrals::evaluate_periodic_ion_ewald_derivatives(
            cell, normalized_orb.atoms, options.ewald_eta_override, options.screening_tolerance,
            p_g_ion, p_s_ion, error) ||
        !integrals::evaluate_periodic_one_electron_kpoints_derivatives(
            cell, normalized_orb, kpoints, densities_k, w_mats_k, gopt, p_g_1e, p_s_1e, error) ||
        !integrals::evaluate_periodic_rs_gdf_kpoints_derivatives(
            cell, normalized_orb, normalized_aux, df, densities_k, gopt, p_g_df, p_s_df, error) ||
        !evaluate_periodic_kpoints_xc_derivatives(
            cell, normalized_orb, grid_shells, ao_trans, grid, options.grid_spec, kpoints, nbf,
            densities_k, options.xc_functional, options.exchange_sr_omega,
            options.semilocal_program, p_g_xc, p_s_xc, error)) {
      return false;
    }
    if (has_exx) {
      if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
              cell, normalized_orb, normalized_aux, exx_df, densities_k, ax, gopt_exx, p_g_exx,
              p_s_exx, error)) {
        return false;
      }
    } else if (options.compute_forces) {
      g_exx.assign(3u * normalized_orb.atoms.size(), 0.0);
    }
    if (options.compute_forces) {
      const std::size_t n3 = 3u * normalized_orb.atoms.size();
      result.forces.assign(n3, 0.0);
      for (std::size_t k = 0; k < n3; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_exx[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      const double mad_strain_coeff = is_pbe0 ? (-0.25 * ax * mad_dsds_trace) : 0.0;
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_exx[k] + mad_strain_coeff * d_madelung_d_eps[k] +
                  s_xc[k]) *
                 inv_vol;
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          result.stress[static_cast<std::size_t>(3 * a + b)] =
              0.5 *
              (raw[static_cast<std::size_t>(3 * a + b)] + raw[static_cast<std::size_t>(3 * b + a)]);
        }
      }
      result.has_stress = true;
    }
  }

  result.converged = converged;
  result.iterations = std::min(iter, options.max_iterations);
  result.total_energy = total_e;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_j;
  result.exact_exchange_energy = e_exx;
  result.xc_energy = exc;
  result.internal_energy = internal_e;
  result.entropy_energy = current_entropy;
  result.fermi_level = current_fermi;
  result.has_smearing = is_smeared;
  result.energy_change = std::isfinite(last_de) ? last_de : 0.0;
  result.density_rms = std::isfinite(last_drms) ? last_drms : 0.0;
  result.residual_rms = last_rrms;
  result.electron_count = elec_count;
  result.quadrature_electrons = quad_e;
  result.ewald_eta = one_e.ewald_eta;
  result.df_omega = df.omega;
  result.grid_points = grid.size();
  result.canonical_mo_count = min_nmo;
  result.df_retained_bytes = df.retained_bytes + exx_df.retained_bytes;
  result.nbf = nbf;
  result.scf_kpoints = kpoints;
  result.scf_densities_k = densities_k;
  if (!df.build_fitted_coefficients(densities_k, result.scf_df_coeffs, error)) return false;
  if (!eps_k.empty()) result.orbital_energies = eps_k[0];
  return true;
}

bool run_periodic_kpoints_uks_cpu_impl(const core::PeriodicCell& cell,
                                       const core::System& normalized_orb,
                                       const core::System& normalized_aux,
                                       const std::vector<core::PeriodicKPoint>& raw_kpoints,
                                       const PeriodicRksOptions& options,
                                       const integrals::PeriodicGaussianOptions& gopt,
                                       PeriodicRksResult& result, std::string& error) {
  std::vector<core::PeriodicKPoint> kpoints = raw_kpoints;
  const std::size_t nk = kpoints.size();
  double weight_sum = 0.0;
  for (const auto& kp : kpoints) weight_sum += kp.weight;
  if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
    error = "periodic k-point weights must have a strictly positive finite sum";
    return false;
  }
  for (auto& kp : kpoints) kp.weight /= weight_sum;
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);
  std::array<std::size_t, 3> pbe0_kmesh{1u, 1u, 1u};
  if (is_pbe0) {
    if (!integrals::infer_uniform_kpoint_mesh(kpoints, pbe0_kmesh, error)) return false;
  }

  integrals::PeriodicOneElectronKPoints one_e;
  if (!integrals::build_periodic_one_electron_kpoints(cell, normalized_orb, kpoints, gopt, one_e,
                                                      error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const bool is_smeared = (options.occupation_scheme != core::PeriodicOccupationScheme::Fixed);
  const int spin_excess = static_cast<int>(normalized_orb.multiplicity) - 1;
  const std::size_t n_alpha =
      static_cast<std::size_t>((normalized_orb.electron_count + spin_excess) / 2);
  const std::size_t n_beta =
      static_cast<std::size_t>((normalized_orb.electron_count - spin_excess) / 2);
  const double target_n_alpha = static_cast<double>(n_alpha);
  const double target_n_beta = static_cast<double>(n_beta);
  std::vector<double> k_weights(nk, 0.0);
  for (std::size_t m = 0; m < nk; ++m) k_weights[m] = kpoints[m].weight;

  std::vector<std::vector<std::complex<double>>> x_k(nk);
  std::vector<std::size_t> nmo_k(nk, 0u);
  std::size_t min_nmo = nbf;
  double total_spin_mo_capacity = 0.0;
  for (std::size_t m = 0; m < nk; ++m) {
    if (!build_periodic_canonical_orthogonalizer_complex(
            one_e.overlap_k[m], nbf, options.overlap_lindep_threshold, x_k[m], nmo_k[m], error)) {
      return false;
    }
    if (!is_smeared && n_alpha > nmo_k[m]) {
      error = "periodic Bloch basis has fewer linearly independent orbitals than alpha electrons";
      return false;
    }
    total_spin_mo_capacity += k_weights[m] * static_cast<double>(nmo_k[m]);
    min_nmo = std::min(min_nmo, nmo_k[m]);
  }
  if (is_smeared && target_n_alpha > total_spin_mo_capacity + 1.0e-12) {
    error =
        "periodic Bloch basis has fewer linearly independent orbitals than required for alpha "
        "electron count";
    return false;
  }

  integrals::PeriodicRsGdfKPoints df;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, normalized_orb, normalized_aux, kpoints,
                                                one_e.overlap_k, gopt, df, error)) {
    return false;
  }

  double madelung_const = 0.0;
  std::array<double, 9> d_madelung_d_eps{};
  integrals::PeriodicRsGdfKPointsExchange exx_df;
  integrals::PeriodicGaussianOptions gopt_exx = gopt;
  if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
  if (has_exx) {
    if (is_pbe0 &&
        !integrals::evaluate_periodic_madelung_constant(
            cell, pbe0_kmesh, options.ewald_eta_override, options.screening_tolerance,
            madelung_const, options.compute_stress ? &d_madelung_d_eps : nullptr, error)) {
      return false;
    }
    if (!integrals::build_periodic_rs_gdf_kpoints_exchange(cell, normalized_orb, normalized_aux,
                                                           kpoints, one_e.overlap_k, gopt_exx,
                                                           exx_df, error)) {
      return false;
    }
  }

  auto triple_hermitian_complex = [nbf](const std::vector<std::complex<double>>& a,
                                        const std::vector<std::complex<double>>& b) {
    std::vector<std::complex<double>> ab(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const auto aik = a[i * nbf + k];
        if (aik == std::complex<double>{0.0, 0.0}) continue;
        for (std::size_t j = 0; j < nbf; ++j) {
          ab[i * nbf + j] += aik * b[k * nbf + j];
        }
      }
    }
    std::vector<std::complex<double>> out(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const auto abik = ab[i * nbf + k];
        if (abik == std::complex<double>{0.0, 0.0}) continue;
        for (std::size_t j = 0; j < nbf; ++j) {
          out[i * nbf + j] += abik * a[k * nbf + j];
        }
      }
    }
    for (std::size_t i = 0; i < nbf; ++i) {
      out[i * nbf + i] = {out[i * nbf + i].real(), 0.0};
      for (std::size_t j = 0; j < i; ++j) {
        const auto sym = 0.5 * (out[i * nbf + j] + std::conj(out[j * nbf + i]));
        out[i * nbf + j] = sym;
        out[j * nbf + i] = std::conj(sym);
      }
    }
    return out;
  };

  PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, normalized_orb, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }
  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(normalized_orb, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  std::array<std::int32_t, 3> ao_bounds{};
  if (!cell.direct_search_bounds(max_shell_r, 0.5, ao_bounds, error)) return false;
  const auto& dnorms = cell.direct_norms();
  const double ao_max_r = max_shell_r + 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(ao_max_r, core::kDefaultMaxLatticeImages, true, ao_trans,
                                           error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  PeriodicAoGridCacheKPoints ao_cache;
  if (grid.size() > 0u && nbf > 0u && nk > 0u &&
      grid.size() <= kMaxPrecomputedAoGridBytes / (4u * nk * nbf * sizeof(std::complex<double>))) {
    evaluate_periodic_ao_tile_kpoints(cell, grid_shells, ao_trans, kpoints, grid.points.data(),
                                      grid.size(), nbf, ao_cache.val_k, ao_cache.gx_k,
                                      ao_cache.gy_k, ao_cache.gz_k);
    ao_cache.populated = true;
  }

  std::vector<std::vector<std::complex<double>>> hcore_k(nk);
  std::vector<std::vector<double>> eps_alpha_k(nk), eps_beta_k(nk);
  std::vector<std::vector<std::complex<double>>> coeff_alpha_k(nk), coeff_beta_k(nk);
  std::vector<std::vector<std::complex<double>>> densities_alpha_k(nk), densities_beta_k(nk);
  std::vector<std::vector<std::complex<double>>> densities_tot_k(
      nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  detail::PeriodicSmearedOccupationResult smeared_alpha, smeared_beta;
  double current_entropy = 0.0;
  double current_fermi_alpha = 0.0;
  double current_fermi_beta = 0.0;

  for (std::size_t m = 0; m < nk; ++m) {
    hcore_k[m].resize(nbf * nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      hcore_k[m][i] = one_e.kinetic_k[m][i] + one_e.nuclear_k[m][i];
    }
    solve_canonical_roothaan_complex(hcore_k[m], x_k[m], nbf, nmo_k[m], eps_alpha_k[m],
                                     coeff_alpha_k[m]);
    eps_beta_k[m] = eps_alpha_k[m];
    coeff_beta_k[m] = coeff_alpha_k[m];
  }
  if (is_smeared) {
    if (!detail::solve_periodic_smeared_spin_occupations(
            options.occupation_scheme, options.smearing_width_eh, target_n_alpha, eps_alpha_k,
            k_weights, smeared_alpha, error) ||
        !detail::solve_periodic_smeared_spin_occupations(
            options.occupation_scheme, options.smearing_width_eh, target_n_beta, eps_beta_k,
            k_weights, smeared_beta, error)) {
      return false;
    }
    current_entropy = smeared_alpha.entropy_energy + smeared_beta.entropy_energy;
    current_fermi_alpha = smeared_alpha.fermi_level;
    current_fermi_beta = smeared_beta.fermi_level;
    for (std::size_t m = 0; m < nk; ++m) {
      densities_alpha_k[m] = density_from_occupations_complex(
          coeff_alpha_k[m], smeared_alpha.occupations_k[m], nbf, nmo_k[m]);
      densities_beta_k[m] = density_from_occupations_complex(
          coeff_beta_k[m], smeared_beta.occupations_k[m], nbf, nmo_k[m]);
    }
  } else {
    for (std::size_t m = 0; m < nk; ++m) {
      densities_alpha_k[m] =
          density_from_canonical_orbitals_spin_complex(coeff_alpha_k[m], nbf, nmo_k[m], n_alpha);
      densities_beta_k[m] =
          density_from_canonical_orbitals_spin_complex(coeff_beta_k[m], nbf, nmo_k[m], n_beta);
    }
  }

  auto update_total_density = [&]() {
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        densities_tot_k[m][i] = densities_alpha_k[m][i] + densities_beta_k[m][i];
      }
    }
  };
  update_total_density();

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);

  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  double last_de = std::numeric_limits<double>::infinity();
  double last_drms = std::numeric_limits<double>::infinity();
  double last_rrms = std::numeric_limits<double>::infinity();
  bool converged = false;
  unsigned iter = 0;

  std::vector<std::vector<std::complex<double>>> j_k, vxc_alpha_k, vxc_beta_k, k_alpha_k, k_beta_k;
  std::vector<std::vector<std::complex<double>>> fock_alpha_k(
      nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  std::vector<std::vector<std::complex<double>>> fock_beta_k(
      nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  double exc = 0.0, quad_e = 0.0, total_e = 0.0;
  double e_kin = 0.0, e_nuc = 0.0, e_j = 0.0, e_exx = 0.0;

  const std::size_t spin_block = 2u * nk * nbf * nbf;
  std::vector<double> fock_flat(2u * spin_block, 0.0);
  std::vector<double> res_flat(2u * spin_block, 0.0);

  for (iter = 1u; iter <= options.max_iterations; ++iter) {
    if (!df.build_coulomb_j(densities_tot_k, j_k, error)) return false;
    if (has_exx) {
      if (!exx_df.build_exchange_k(densities_alpha_k, k_alpha_k, error)) return false;
      if (n_beta > 0u) {
        if (!exx_df.build_exchange_k(densities_beta_k, k_beta_k, error)) return false;
      } else {
        k_beta_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
      }
    }
    if (!integrate_periodic_kpoints_uks(cell, grid_shells, ao_trans, grid, kpoints, nbf, ao_cache,
                                        densities_alpha_k, densities_beta_k, options.xc_functional,
                                        options.exchange_sr_omega, options.semilocal_program, exc,
                                        quad_e, vxc_alpha_k, vxc_beta_k, error)) {
      return false;
    }

    e_kin = 0.0;
    e_nuc = 0.0;
    e_j = 0.0;
    e_exx = 0.0;
    double res_sq_sum = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      const double sqrt_wk = std::sqrt(wk);
      const std::size_t m_off = 2u * m * nbf * nbf;
      if (has_exx) {
        if (is_pbe0) {
          const auto sds_a = triple_hermitian_complex(one_e.overlap_k[m], densities_alpha_k[m]);
          const auto sds_b = (n_beta > 0u)
                                 ? triple_hermitian_complex(one_e.overlap_k[m], densities_beta_k[m])
                                 : std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0});
          for (std::size_t i = 0; i < nbf * nbf; ++i) {
            k_alpha_k[m][i] += madelung_const * sds_a[i];
            k_beta_k[m][i] += madelung_const * sds_b[i];
          }
        }
        for (std::size_t i = 0; i < nbf * nbf; ++i) {
          fock_alpha_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_alpha_k[m][i] - ax * k_alpha_k[m][i];
          fock_beta_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_beta_k[m][i] - ax * k_beta_k[m][i];
          fock_flat[m_off + 2u * i] = fock_alpha_k[m][i].real();
          fock_flat[m_off + 2u * i + 1u] = fock_alpha_k[m][i].imag();
          fock_flat[spin_block + m_off + 2u * i] = fock_beta_k[m][i].real();
          fock_flat[spin_block + m_off + 2u * i + 1u] = fock_beta_k[m][i].imag();
        }
        e_exx += (-0.5 * ax) * wk *
                 (trace_product_hermitian(densities_alpha_k[m], k_alpha_k[m]) +
                  trace_product_hermitian(densities_beta_k[m], k_beta_k[m]));
      } else {
        for (std::size_t i = 0; i < nbf * nbf; ++i) {
          fock_alpha_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_alpha_k[m][i];
          fock_beta_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_beta_k[m][i];
          fock_flat[m_off + 2u * i] = fock_alpha_k[m][i].real();
          fock_flat[m_off + 2u * i + 1u] = fock_alpha_k[m][i].imag();
          fock_flat[spin_block + m_off + 2u * i] = fock_beta_k[m][i].real();
          fock_flat[spin_block + m_off + 2u * i + 1u] = fock_beta_k[m][i].imag();
        }
      }
      e_kin += wk * trace_product_hermitian(densities_tot_k[m], one_e.kinetic_k[m]);
      e_nuc += wk * trace_product_hermitian(densities_tot_k[m], one_e.nuclear_k[m]);
      e_j += 0.5 * wk * trace_product_hermitian(densities_tot_k[m], j_k[m]);

      const auto res_a = commutator_residual_complex(fock_alpha_k[m], densities_alpha_k[m],
                                                     one_e.overlap_k[m], nbf);
      const auto res_b =
          commutator_residual_complex(fock_beta_k[m], densities_beta_k[m], one_e.overlap_k[m], nbf);
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        const double ra_r = res_a[i].real();
        const double ra_i = res_a[i].imag();
        const double rb_r = res_b[i].real();
        const double rb_i = res_b[i].imag();
        res_sq_sum += wk * (ra_r * ra_r + ra_i * ra_i + rb_r * rb_r + rb_i * rb_i);
        res_flat[m_off + 2u * i] = sqrt_wk * ra_r;
        res_flat[m_off + 2u * i + 1u] = sqrt_wk * ra_i;
        res_flat[spin_block + m_off + 2u * i] = sqrt_wk * rb_r;
        res_flat[spin_block + m_off + 2u * i + 1u] = sqrt_wk * rb_i;
      }
    }
    const double internal_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx;
    total_e = internal_e + current_entropy;
    last_rrms = std::sqrt(res_sq_sum / static_cast<double>(nbf * nbf));
    if (std::isfinite(prev_energy)) last_de = std::abs(total_e - prev_energy);

    if (iter > 1u && last_de <= options.energy_tolerance &&
        last_drms <= options.density_tolerance &&
        last_rrms <= std::max(1.0e-5, 10.0 * options.density_tolerance)) {
      converged = true;
      break;
    }

    const auto extrap_flat = diis.update(fock_flat, res_flat);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t m_off = 2u * m * nbf * nbf;
      std::vector<std::complex<double>> fa_ext(nbf * nbf), fb_ext(nbf * nbf);
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fa_ext[i] = {extrap_flat[m_off + 2u * i], extrap_flat[m_off + 2u * i + 1u]};
        fb_ext[i] = {extrap_flat[spin_block + m_off + 2u * i],
                     extrap_flat[spin_block + m_off + 2u * i + 1u]};
      }
      solve_canonical_roothaan_complex(fa_ext, x_k[m], nbf, nmo_k[m], eps_alpha_k[m],
                                       coeff_alpha_k[m]);
      solve_canonical_roothaan_complex(fb_ext, x_k[m], nbf, nmo_k[m], eps_beta_k[m],
                                       coeff_beta_k[m]);
    }
    if (is_smeared) {
      if (!detail::solve_periodic_smeared_spin_occupations(
              options.occupation_scheme, options.smearing_width_eh, target_n_alpha, eps_alpha_k,
              k_weights, smeared_alpha, error) ||
          !detail::solve_periodic_smeared_spin_occupations(
              options.occupation_scheme, options.smearing_width_eh, target_n_beta, eps_beta_k,
              k_weights, smeared_beta, error)) {
        return false;
      }
      current_entropy = smeared_alpha.entropy_energy + smeared_beta.entropy_energy;
      current_fermi_alpha = smeared_alpha.fermi_level;
      current_fermi_beta = smeared_beta.fermi_level;
    }
    double ddiff_sq = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      auto next_da = is_smeared
                         ? density_from_occupations_complex(
                               coeff_alpha_k[m], smeared_alpha.occupations_k[m], nbf, nmo_k[m])
                         : density_from_canonical_orbitals_spin_complex(coeff_alpha_k[m], nbf,
                                                                        nmo_k[m], n_alpha);
      auto next_db = is_smeared ? density_from_occupations_complex(
                                      coeff_beta_k[m], smeared_beta.occupations_k[m], nbf, nmo_k[m])
                                : density_from_canonical_orbitals_spin_complex(coeff_beta_k[m], nbf,
                                                                               nmo_k[m], n_beta);
      const double wk = kpoints[m].weight;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        const auto da = next_da[i] - densities_alpha_k[m][i];
        const auto db = next_db[i] - densities_beta_k[m][i];
        ddiff_sq += wk * (da.real() * da.real() + da.imag() * da.imag() + db.real() * db.real() +
                          db.imag() * db.imag());
      }
      densities_alpha_k[m] = std::move(next_da);
      densities_beta_k[m] = std::move(next_db);
    }
    update_total_density();
    last_drms = std::sqrt(ddiff_sq / static_cast<double>(nbf * nbf));
    prev_energy = total_e;
  }

  // Strict final physical verification at the converged spin densities.
  if (!df.build_coulomb_j(densities_tot_k, j_k, error)) return false;
  if (has_exx) {
    if (!exx_df.build_exchange_k(densities_alpha_k, k_alpha_k, error)) return false;
    if (n_beta > 0u) {
      if (!exx_df.build_exchange_k(densities_beta_k, k_beta_k, error)) return false;
    } else {
      k_beta_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
    }
  }
  if (!integrate_periodic_kpoints_uks(cell, grid_shells, ao_trans, grid, kpoints, nbf, ao_cache,
                                      densities_alpha_k, densities_beta_k, options.xc_functional,
                                      options.exchange_sr_omega, options.semilocal_program, exc,
                                      quad_e, vxc_alpha_k, vxc_beta_k, error)) {
    return false;
  }
  e_kin = 0.0;
  e_nuc = 0.0;
  e_j = 0.0;
  e_exx = 0.0;
  double mad_dsds_trace = 0.0;
  double elec_count = 0.0;
  double final_res_sq = 0.0;
  for (std::size_t m = 0; m < nk; ++m) {
    const double wk = kpoints[m].weight;
    if (has_exx) {
      if (is_pbe0) {
        const auto sds_a = triple_hermitian_complex(one_e.overlap_k[m], densities_alpha_k[m]);
        const auto sds_b = (n_beta > 0u)
                               ? triple_hermitian_complex(one_e.overlap_k[m], densities_beta_k[m])
                               : std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0});
        mad_dsds_trace += wk * (trace_product_hermitian(densities_alpha_k[m], sds_a) +
                                trace_product_hermitian(densities_beta_k[m], sds_b));
        for (std::size_t i = 0; i < nbf * nbf; ++i) {
          k_alpha_k[m][i] += madelung_const * sds_a[i];
          k_beta_k[m][i] += madelung_const * sds_b[i];
        }
      }
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fock_alpha_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_alpha_k[m][i] - ax * k_alpha_k[m][i];
        fock_beta_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_beta_k[m][i] - ax * k_beta_k[m][i];
      }
      e_exx += (-0.5 * ax) * wk *
               (trace_product_hermitian(densities_alpha_k[m], k_alpha_k[m]) +
                trace_product_hermitian(densities_beta_k[m], k_beta_k[m]));
    } else {
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fock_alpha_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_alpha_k[m][i];
        fock_beta_k[m][i] = hcore_k[m][i] + j_k[m][i] + vxc_beta_k[m][i];
      }
    }
    e_kin += wk * trace_product_hermitian(densities_tot_k[m], one_e.kinetic_k[m]);
    e_nuc += wk * trace_product_hermitian(densities_tot_k[m], one_e.nuclear_k[m]);
    e_j += 0.5 * wk * trace_product_hermitian(densities_tot_k[m], j_k[m]);
    elec_count += wk * trace_product_hermitian(densities_tot_k[m], one_e.overlap_k[m]);
    const auto res_a =
        commutator_residual_complex(fock_alpha_k[m], densities_alpha_k[m], one_e.overlap_k[m], nbf);
    const auto res_b =
        commutator_residual_complex(fock_beta_k[m], densities_beta_k[m], one_e.overlap_k[m], nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      final_res_sq += wk * (res_a[i].real() * res_a[i].real() + res_a[i].imag() * res_a[i].imag() +
                            res_b[i].real() * res_b[i].real() + res_b[i].imag() * res_b[i].imag());
    }
  }
  const double internal_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx;
  if (converged && is_smeared) {
    for (std::size_t m = 0; m < nk; ++m) {
      solve_canonical_roothaan_complex(fock_alpha_k[m], x_k[m], nbf, nmo_k[m], eps_alpha_k[m],
                                       coeff_alpha_k[m]);
      solve_canonical_roothaan_complex(fock_beta_k[m], x_k[m], nbf, nmo_k[m], eps_beta_k[m],
                                       coeff_beta_k[m]);
    }
    if (!detail::solve_periodic_smeared_spin_occupations(
            options.occupation_scheme, options.smearing_width_eh, target_n_alpha, eps_alpha_k,
            k_weights, smeared_alpha, error) ||
        !detail::solve_periodic_smeared_spin_occupations(
            options.occupation_scheme, options.smearing_width_eh, target_n_beta, eps_beta_k,
            k_weights, smeared_beta, error)) {
      return false;
    }
    current_entropy = smeared_alpha.entropy_energy + smeared_beta.entropy_energy;
    current_fermi_alpha = smeared_alpha.fermi_level;
    current_fermi_beta = smeared_beta.fermi_level;
  }
  total_e = internal_e + current_entropy;
  last_rrms = std::sqrt(final_res_sq / static_cast<double>(nbf * nbf));

  if (options.compute_forces || options.compute_stress) {
    std::vector<std::vector<std::complex<double>>> w_mats_k(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      std::vector<std::complex<double>> wa, wb;
      if (!is_smeared) {
        solve_canonical_roothaan_complex(fock_alpha_k[m], x_k[m], nbf, nmo_k[m], eps_alpha_k[m],
                                         coeff_alpha_k[m]);
        solve_canonical_roothaan_complex(fock_beta_k[m], x_k[m], nbf, nmo_k[m], eps_beta_k[m],
                                         coeff_beta_k[m]);
        wa = energy_weighted_density_spin_complex(coeff_alpha_k[m], eps_alpha_k[m], nbf, nmo_k[m],
                                                  n_alpha);
        wb = energy_weighted_density_spin_complex(coeff_beta_k[m], eps_beta_k[m], nbf, nmo_k[m],
                                                  n_beta);
      } else {
        wa = energy_weighted_density_occupations_complex(
            coeff_alpha_k[m], eps_alpha_k[m], smeared_alpha.occupations_k[m], nbf, nmo_k[m]);
        wb = energy_weighted_density_occupations_complex(
            coeff_beta_k[m], eps_beta_k[m], smeared_beta.occupations_k[m], nbf, nmo_k[m]);
      }
      w_mats_k[m].resize(nbf * nbf);
      for (std::size_t i = 0; i < nbf * nbf; ++i) w_mats_k[m][i] = wa[i] + wb[i];
      if (is_pbe0) {
        // Explicit dS derivative of E_K^mad = -(ax/2) xi_Mad sum w_m (Tr[Da S Da S] + Tr[Db S Db
        // S]) enters -Tr[W_eff dS] via W_eff += +(ax * xi_Mad) * (Da S Da + Db S Db).
        const auto dsd_a = triple_hermitian_complex(densities_alpha_k[m], one_e.overlap_k[m]);
        const double fac = ax * madelung_const;
        for (std::size_t i = 0; i < nbf * nbf; ++i) w_mats_k[m][i] += fac * dsd_a[i];
        if (n_beta > 0u) {
          const auto dsd_b = triple_hermitian_complex(densities_beta_k[m], one_e.overlap_k[m]);
          for (std::size_t i = 0; i < nbf * nbf; ++i) w_mats_k[m][i] += fac * dsd_b[i];
        }
      }
    }

    std::vector<double> g_ion, g_1e, g_df, g_exx, g_xc;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_exx{}, s_xc{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_exx = options.compute_forces ? &g_exx : nullptr;
    std::vector<double>* p_g_xc = options.compute_forces ? &g_xc : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
    std::array<double, 9>* p_s_exx = options.compute_stress ? &s_exx : nullptr;
    std::array<double, 9>* p_s_xc = options.compute_stress ? &s_xc : nullptr;

    if (!integrals::evaluate_periodic_ion_ewald_derivatives(
            cell, normalized_orb.atoms, options.ewald_eta_override, options.screening_tolerance,
            p_g_ion, p_s_ion, error) ||
        !integrals::evaluate_periodic_one_electron_kpoints_derivatives(
            cell, normalized_orb, kpoints, densities_tot_k, w_mats_k, gopt, p_g_1e, p_s_1e,
            error) ||
        !integrals::evaluate_periodic_rs_gdf_kpoints_derivatives(
            cell, normalized_orb, normalized_aux, df, densities_tot_k, gopt, p_g_df, p_s_df,
            error) ||
        !evaluate_periodic_kpoints_xc_derivatives(
            cell, normalized_orb, grid_shells, ao_trans, grid, options.grid_spec, kpoints, nbf,
            densities_alpha_k, options.xc_functional, options.exchange_sr_omega,
            options.semilocal_program, p_g_xc, p_s_xc, error, &densities_beta_k)) {
      return false;
    }
    if (has_exx) {
      // Exchange derivative helper differentiates -(ax_arg / 4) Tr[D K[D]].
      // Passing 2 * ax differentiates -(ax / 2) Tr[D_sigma K[D_sigma]] for each spin.
      if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
              cell, normalized_orb, normalized_aux, exx_df, densities_alpha_k, 2.0 * ax, gopt_exx,
              p_g_exx, p_s_exx, error)) {
        return false;
      }
      if (n_beta > 0u) {
        std::vector<double> g_exx_b;
        std::array<double, 9> s_exx_b{};
        if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
                cell, normalized_orb, normalized_aux, exx_df, densities_beta_k, 2.0 * ax, gopt_exx,
                options.compute_forces ? &g_exx_b : nullptr,
                options.compute_stress ? &s_exx_b : nullptr, error)) {
          return false;
        }
        if (options.compute_forces) {
          for (std::size_t k = 0; k < g_exx.size(); ++k) g_exx[k] += g_exx_b[k];
        }
        if (options.compute_stress) {
          for (std::size_t k = 0; k < 9u; ++k) s_exx[k] += s_exx_b[k];
        }
      }
    } else if (options.compute_forces) {
      g_exx.assign(3u * normalized_orb.atoms.size(), 0.0);
    }
    if (options.compute_forces) {
      const std::size_t n3 = 3u * normalized_orb.atoms.size();
      result.forces.assign(n3, 0.0);
      for (std::size_t k = 0; k < n3; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_exx[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      const double mad_strain_coeff = is_pbe0 ? (-0.5 * ax * mad_dsds_trace) : 0.0;
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_exx[k] + mad_strain_coeff * d_madelung_d_eps[k] +
                  s_xc[k]) *
                 inv_vol;
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          result.stress[static_cast<std::size_t>(3 * a + b)] =
              0.5 *
              (raw[static_cast<std::size_t>(3 * a + b)] + raw[static_cast<std::size_t>(3 * b + a)]);
        }
      }
      result.has_stress = true;
    }
  }

  result.converged = converged;
  result.unrestricted = true;
  result.iterations = std::min(iter, options.max_iterations);
  result.total_energy = total_e;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_j;
  result.exact_exchange_energy = e_exx;
  result.xc_energy = exc;
  result.internal_energy = internal_e;
  result.entropy_energy = current_entropy;
  result.fermi_level = current_fermi_alpha;
  result.fermi_level_beta = current_fermi_beta;
  result.has_smearing = is_smeared;
  result.energy_change = std::isfinite(last_de) ? last_de : 0.0;
  result.density_rms = std::isfinite(last_drms) ? last_drms : 0.0;
  result.residual_rms = last_rrms;
  result.electron_count = elec_count;
  result.quadrature_electrons = quad_e;
  result.ewald_eta = one_e.ewald_eta;
  result.df_omega = df.omega;
  result.grid_points = grid.size();
  result.canonical_mo_count = min_nmo;
  result.df_retained_bytes = df.retained_bytes + exx_df.retained_bytes;
  result.nbf = nbf;
  result.scf_kpoints = kpoints;
  result.scf_densities_k = densities_alpha_k;
  result.scf_densities_beta_k = densities_beta_k;
  if (!df.build_fitted_coefficients(densities_tot_k, result.scf_df_coeffs, error)) return false;
  if (!eps_alpha_k.empty()) result.orbital_energies = eps_alpha_k[0];
  if (!eps_beta_k.empty()) result.orbital_energies_beta = eps_beta_k[0];
  return true;
}

}  // namespace

bool run_periodic_pbe_rks_cpu(const core::System& orbital_system,
                              const core::System* auxiliary_basis,
                              const PeriodicRksOptions& options, PeriodicRksResult& result,
                              std::string& error) {
  result = {};
  if (!orbital_system.periodic.enabled) {
    error = "periodic PBE RKS requires a periodic system";
    return false;
  }
  if (orbital_system.charge != 0) {
    error = "periodic PBE RKS currently requires electrically neutral cells (charge == 0)";
    return false;
  }
  const bool is_smeared = (options.occupation_scheme != core::PeriodicOccupationScheme::Fixed);
  if (is_smeared &&
      (!std::isfinite(options.smearing_width_eh) || !(options.smearing_width_eh > 0.0))) {
    error = "smeared periodic DFT requires a finite positive smearing_width_eh";
    return false;
  }
  if (options.unrestricted) {
    if (orbital_system.multiplicity < 1u || orbital_system.electron_count <= 0) {
      error = "periodic UKS requires multiplicity >= 1 and a positive electron count";
      return false;
    }
    const int spin_excess = static_cast<int>(orbital_system.multiplicity) - 1;
    if (spin_excess > orbital_system.electron_count ||
        ((orbital_system.electron_count + spin_excess) % 2) != 0) {
      error = "periodic UKS multiplicity is incompatible with the unit-cell electron count";
      return false;
    }
  } else if (is_smeared) {
    if (orbital_system.multiplicity != 1u || orbital_system.electron_count <= 0) {
      error = "smeared periodic RKS requires a spin-paired singlet cell with positive electrons";
      return false;
    }
  } else if (orbital_system.multiplicity != 1u || orbital_system.electron_count <= 0 ||
             (orbital_system.electron_count % 2) != 0) {
    error = "periodic PBE RKS requires an even-electron closed-shell singlet cell";
    return false;
  }

  core::PeriodicCell cell;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  cell, error)) {
    return false;
  }

  // orbital_system and auxiliary_basis are already validated and radially
  // normalized by core/molecule preparation (c_api_context / caller).
  const core::System& normalized_orb = orbital_system;

  // Prepare auxiliary basis (caller-supplied or automatic even-tempered).
  core::System generated_aux;
  const core::System* aux_ptr = auxiliary_basis;
  if (aux_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(normalized_orb, generated_aux, error)) {
      return false;
    }
    aux_ptr = &generated_aux;
  }
  const core::System& normalized_aux = *aux_ptr;

  // 1. Build exact Gamma-point periodic one-electron operators (S, T, V_nuc, E_ion).
  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  if (options.unrestricted) {
    std::vector<core::PeriodicKPoint> kpts = orbital_system.periodic.kpoints;
    if (kpts.empty()) kpts.push_back({{0.0, 0.0, 0.0}, 1.0});
    return run_periodic_kpoints_uks_cpu_impl(cell, normalized_orb, normalized_aux, kpts, options,
                                             gopt, result, error);
  }
  if (!orbital_system.periodic.is_gamma_only() || options.force_kpoint_path ||
      options.xc_functional == PeriodicXcFunctional::Hse06 ||
      options.xc_functional == PeriodicXcFunctional::Program) {
    std::vector<core::PeriodicKPoint> kpts = orbital_system.periodic.kpoints;
    if (kpts.empty()) kpts.push_back({{0.0, 0.0, 0.0}, 1.0});
    return run_periodic_kpoints_rks_cpu_impl(cell, normalized_orb, normalized_aux, kpts, options,
                                             gopt, result, error);
  }

  integrals::PeriodicOneElectronGamma one_e;
  if (!integrals::build_periodic_one_electron_gamma(cell, normalized_orb, gopt, one_e, error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const std::size_t nocc = static_cast<std::size_t>(normalized_orb.electron_count / 2);
  const double target_nelec = static_cast<double>(normalized_orb.electron_count);

  // 2. Canonical orthogonalization of periodic overlap S.
  std::vector<double> x_mat;
  std::size_t nmo = 0;
  if (!detail::build_periodic_canonical_orthogonalizer(
          one_e.overlap, nbf, options.overlap_lindep_threshold, x_mat, nmo, error)) {
    return false;
  }
  if (!is_smeared && nocc > nmo) {
    error = "periodic basis has fewer linearly independent orbitals than occupied pairs";
    return false;
  }
  if (is_smeared && target_nelec > 2.0 * static_cast<double>(nmo) + 1.0e-12) {
    error = "periodic basis has fewer linearly independent orbitals than target electron count";
    return false;
  }

  // 3. Build bounded Gamma-point RS-GDF Coulomb engine (+ Madelung constant for hybrid PBE0).
  integrals::PeriodicRsGdfGamma df;
  if (!integrals::build_periodic_rs_gdf_gamma(cell, normalized_orb, normalized_aux, one_e.overlap,
                                              gopt, df, error)) {
    return false;
  }
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0);
  const double ax = is_pbe0 ? 0.25 : 0.0;
  double madelung_const = 0.0;
  std::array<double, 9> d_madelung_d_eps{};
  if (is_pbe0) {
    if (!integrals::evaluate_periodic_madelung_constant(
            cell, {1u, 1u, 1u}, options.ewald_eta_override, options.screening_tolerance,
            madelung_const, options.compute_stress ? &d_madelung_d_eps : nullptr, error)) {
      return false;
    }
  }
  auto triple_sym_real = [nbf](const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> ab(nbf * nbf, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, a.data(), b.data(), ab.data(), 1.0, 0.0);
    std::vector<double> out(nbf * nbf, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ab.data(), a.data(), out.data(), 1.0, 0.0);
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        const double sym = 0.5 * (out[i * nbf + j] + out[j * nbf + i]);
        out[i * nbf + j] = sym;
        out[j * nbf + i] = sym;
      }
    }
    return out;
  };

  // 4. Build periodic Becke unit-cell quadrature grid and shell translation list.
  PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, normalized_orb, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }

  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(normalized_orb, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  std::array<std::int32_t, 3> ao_bounds{};
  if (!cell.direct_search_bounds(max_shell_r, 0.5, ao_bounds, error)) return false;
  const auto& dnorms = cell.direct_norms();
  const double ao_max_r = max_shell_r + 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(ao_max_r, core::kDefaultMaxLatticeImages, true, ao_trans,
                                           error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  // Bounded AO-grid precomputation cache (falls back to tile streaming if > 128 MiB).
  PeriodicAoGridCache ao_cache;
  if (grid.size() > 0u && nbf > 0u &&
      grid.size() <= kMaxPrecomputedAoGridBytes / (4u * nbf * sizeof(double))) {
    evaluate_periodic_ao_tile(cell, grid_shells, ao_trans, grid.points.data(), grid.size(), nbf,
                              ao_cache.val, ao_cache.gx, ao_cache.gy, ao_cache.gz);
    ao_cache.populated = true;
  }

  // 5. Core Hamiltonian H_core = T + V_nuc and initial H_core guess.
  std::vector<double> hcore(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf * nbf; ++i) {
    hcore[i] = one_e.kinetic[i] + one_e.nuclear[i];
  }

  std::vector<double> eps;
  std::vector<double> coeff;
  solve_canonical_roothaan(hcore, x_mat, nbf, nmo, eps, coeff);
  detail::PeriodicSmearedOccupationResult smeared_occ;
  double current_entropy = 0.0;
  double current_fermi = 0.0;
  std::vector<double> density;
  if (is_smeared) {
    if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                    options.smearing_width_eh, target_nelec, {eps},
                                                    {1.0}, smeared_occ, error)) {
      return false;
    }
    current_entropy = smeared_occ.entropy_energy;
    current_fermi = smeared_occ.fermi_level;
    density = density_from_occupations(coeff, smeared_occ.occupations_k[0], nbf, nmo);
  } else {
    density = density_from_canonical_orbitals(coeff, nbf, nmo, nocc);
  }

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);

  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  double last_de = std::numeric_limits<double>::infinity();
  double last_drms = std::numeric_limits<double>::infinity();
  double last_rrms = std::numeric_limits<double>::infinity();
  bool converged = false;
  unsigned iter = 0;

  std::vector<double> j_mat, k_mat, vxc_mat, fock(nbf * nbf, 0.0);
  double exc = 0.0;
  double e_exx = 0.0;
  double quad_e = 0.0;
  double total_e = 0.0;

  for (iter = 1u; iter <= options.max_iterations; ++iter) {
    if (!df.build_coulomb_j(density, j_mat, error)) return false;
    if (is_pbe0 && !df.build_exchange_k(density, k_mat, error)) return false;
    if (!integrate_periodic_pbe_rks(cell, grid_shells, ao_trans, grid, nbf, ao_cache, density,
                                    options.xc_functional, exc, quad_e, vxc_mat, error)) {
      return false;
    }

    if (is_pbe0) {
      const auto sds = triple_sym_real(one_e.overlap, density);
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        k_mat[i] += madelung_const * sds[i];
        fock[i] = hcore[i] + j_mat[i] + vxc_mat[i] - (0.5 * ax) * k_mat[i];
      }
      e_exx = (-0.25 * ax) * trace_product(density, k_mat);
    } else {
      e_exx = 0.0;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fock[i] = hcore[i] + j_mat[i] + vxc_mat[i];
      }
    }

    const double e_kin = trace_product(density, one_e.kinetic);
    const double e_nuc = trace_product(density, one_e.nuclear);
    const double e_j = 0.5 * trace_product(density, j_mat);
    total_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx + current_entropy;

    const auto residual = scf::reference::commutator_residual(fock, density, one_e.overlap, nbf);
    last_rrms = scf::reference::residual_rms(residual);
    if (std::isfinite(prev_energy)) {
      last_de = std::abs(total_e - prev_energy);
    }

    if (iter > 1u && last_de <= options.energy_tolerance &&
        last_drms <= options.density_tolerance &&
        last_rrms <= std::max(1.0e-5, 10.0 * options.density_tolerance)) {
      converged = true;
      break;
    }

    const auto fock_extrap = diis.update(fock, residual);
    solve_canonical_roothaan(fock_extrap, x_mat, nbf, nmo, eps, coeff);
    std::vector<double> next_density;
    if (is_smeared) {
      if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                      options.smearing_width_eh, target_nelec,
                                                      {eps}, {1.0}, smeared_occ, error)) {
        return false;
      }
      current_entropy = smeared_occ.entropy_energy;
      current_fermi = smeared_occ.fermi_level;
      next_density = density_from_occupations(coeff, smeared_occ.occupations_k[0], nbf, nmo);
    } else {
      next_density = density_from_canonical_orbitals(coeff, nbf, nmo, nocc);
    }
    last_drms = scf::reference::density_rms(next_density, density);
    prev_energy = total_e;
    density = std::move(next_density);
  }

  // Strict final physical verification at the converged density.
  if (!df.build_coulomb_j(density, j_mat, error)) return false;
  if (is_pbe0 && !df.build_exchange_k(density, k_mat, error)) return false;
  if (!integrate_periodic_pbe_rks(cell, grid_shells, ao_trans, grid, nbf, ao_cache, density,
                                  options.xc_functional, exc, quad_e, vxc_mat, error)) {
    return false;
  }
  double mad_dsds_trace = 0.0;
  if (is_pbe0) {
    const auto sds = triple_sym_real(one_e.overlap, density);
    mad_dsds_trace = trace_product(density, sds);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      k_mat[i] += madelung_const * sds[i];
      fock[i] = hcore[i] + j_mat[i] + vxc_mat[i] - (0.5 * ax) * k_mat[i];
    }
    e_exx = (-0.25 * ax) * trace_product(density, k_mat);
  } else {
    e_exx = 0.0;
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      fock[i] = hcore[i] + j_mat[i] + vxc_mat[i];
    }
  }
  const double e_kin = trace_product(density, one_e.kinetic);
  const double e_nuc = trace_product(density, one_e.nuclear);
  const double e_j = 0.5 * trace_product(density, j_mat);
  const double internal_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx;
  // Refresh entropy/chemical potential from the final physical Fock only when
  // converged; unconverged results retain the entropy paired with the density
  // used to evaluate internal_e.
  if (converged && is_smeared) {
    solve_canonical_roothaan(fock, x_mat, nbf, nmo, eps, coeff);
    if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                    options.smearing_width_eh, target_nelec, {eps},
                                                    {1.0}, smeared_occ, error)) {
      return false;
    }
    current_entropy = smeared_occ.entropy_energy;
    current_fermi = smeared_occ.fermi_level;
  }
  total_e = internal_e + current_entropy;
  const auto final_res = scf::reference::commutator_residual(fock, density, one_e.overlap, nbf);
  last_rrms = scf::reference::residual_rms(final_res);

  if (options.compute_forces || options.compute_stress) {
    std::vector<double> w_mat;
    if (!is_smeared) {
      solve_canonical_roothaan(fock, x_mat, nbf, nmo, eps, coeff);
      w_mat = energy_weighted_density_from_orbitals(coeff, eps, nbf, nmo, nocc);
    } else {
      w_mat = energy_weighted_density_from_occupations(coeff, eps, smeared_occ.occupations_k[0],
                                                       nbf, nmo);
    }
    if (is_pbe0) {
      const auto dsd = triple_sym_real(density, one_e.overlap);
      const double fac = 0.5 * ax * madelung_const;
      for (std::size_t i = 0; i < nbf * nbf; ++i) w_mat[i] += fac * dsd[i];
    }

    std::vector<double> g_ion, g_1e, g_df, g_exx, g_xc;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_exx{}, s_xc{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_exx = options.compute_forces ? &g_exx : nullptr;
    std::vector<double>* p_g_xc = options.compute_forces ? &g_xc : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
    std::array<double, 9>* p_s_exx = options.compute_stress ? &s_exx : nullptr;
    std::array<double, 9>* p_s_xc = options.compute_stress ? &s_xc : nullptr;

    if (!integrals::evaluate_periodic_ion_ewald_derivatives(
            cell, normalized_orb.atoms, options.ewald_eta_override, options.screening_tolerance,
            p_g_ion, p_s_ion, error) ||
        !integrals::evaluate_periodic_one_electron_gamma_derivatives(
            cell, normalized_orb, density, w_mat, gopt, p_g_1e, p_s_1e, error) ||
        !integrals::evaluate_periodic_rs_gdf_gamma_derivatives(
            cell, normalized_orb, normalized_aux, df, density, gopt, p_g_df, p_s_df, error) ||
        !evaluate_periodic_pbe_xc_derivatives(cell, normalized_orb, grid_shells, ao_trans, grid,
                                              options.grid_spec, nbf, density,
                                              options.xc_functional, p_g_xc, p_s_xc, error)) {
      return false;
    }
    if (is_pbe0) {
      if (!integrals::evaluate_periodic_rs_gdf_gamma_exchange_derivatives(
              cell, normalized_orb, normalized_aux, df, density, ax, gopt, p_g_exx, p_s_exx,
              error)) {
        return false;
      }
    } else if (options.compute_forces) {
      g_exx.assign(3u * normalized_orb.atoms.size(), 0.0);
    }
    if (options.compute_forces) {
      const std::size_t n3 = 3u * normalized_orb.atoms.size();
      result.forces.assign(n3, 0.0);
      for (std::size_t k = 0; k < n3; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_exx[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      const double mad_strain_coeff = is_pbe0 ? (-0.25 * ax * mad_dsds_trace) : 0.0;
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_exx[k] + mad_strain_coeff * d_madelung_d_eps[k] +
                  s_xc[k]) *
                 inv_vol;
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          result.stress[static_cast<std::size_t>(3 * a + b)] =
              0.5 *
              (raw[static_cast<std::size_t>(3 * a + b)] + raw[static_cast<std::size_t>(3 * b + a)]);
        }
      }
      result.has_stress = true;
    }
  }

  result.converged = converged;
  result.iterations = std::min(iter, options.max_iterations);
  result.total_energy = total_e;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_j;
  result.exact_exchange_energy = e_exx;
  result.xc_energy = exc;
  result.internal_energy = internal_e;
  result.entropy_energy = current_entropy;
  result.fermi_level = current_fermi;
  result.has_smearing = is_smeared;
  result.energy_change = std::isfinite(last_de) ? last_de : 0.0;
  result.density_rms = std::isfinite(last_drms) ? last_drms : 0.0;
  result.residual_rms = last_rrms;
  result.electron_count = trace_product(density, one_e.overlap);
  result.quadrature_electrons = quad_e;
  result.ewald_eta = one_e.ewald_eta;
  result.df_omega = df.omega;
  result.grid_points = grid.size();
  result.canonical_mo_count = nmo;
  result.df_retained_bytes = df.retained_bytes;
  result.nbf = nbf;
  result.scf_kpoints = {core::PeriodicKPoint{{0.0, 0.0, 0.0}, 1.0}};
  result.scf_densities_k.resize(1u);
  result.scf_densities_k[0].resize(density.size());
  for (std::size_t i = 0; i < density.size(); ++i) {
    result.scf_densities_k[0][i] = std::complex<double>(density[i], 0.0);
  }
  if (!df.build_fitted_coefficients(density, result.scf_df_coeffs, error)) return false;
  result.density = std::move(density);
  result.fock = std::move(fock);
  result.orbital_energies = std::move(eps);
  return true;
}

bool evaluate_periodic_rks_bands_cpu(const core::System& orbital_system,
                                     const core::System* auxiliary_basis,
                                     const PeriodicRksOptions& options,
                                     const PeriodicRksResult& scf_state,
                                     const std::vector<core::PeriodicKPoint>& band_kpoints,
                                     bool compute_projections, PeriodicBandStructureResult& out,
                                     std::string& error) {
  out = {};
  if (!orbital_system.periodic.enabled) {
    error = "periodic band evaluation requires a periodic system";
    return false;
  }
  if (!scf_state.converged || scf_state.scf_kpoints.empty() ||
      scf_state.scf_densities_k.size() != scf_state.scf_kpoints.size() ||
      (scf_state.unrestricted &&
       scf_state.scf_densities_beta_k.size() != scf_state.scf_kpoints.size()) ||
      scf_state.scf_df_coeffs.empty()) {
    error = "periodic band evaluation requires a converged periodic SCF state";
    return false;
  }
  if (band_kpoints.empty()) {
    error = "periodic band evaluation requires at least one band k-point";
    return false;
  }

  core::PeriodicCell cell;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  cell, error)) {
    return false;
  }
  const core::System& normalized_orb = orbital_system;
  core::System generated_aux;
  const core::System* aux_ptr = auxiliary_basis;
  if (aux_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(normalized_orb, generated_aux, error)) {
      return false;
    }
    aux_ptr = &generated_aux;
  }
  const core::System& normalized_aux = *aux_ptr;

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  // 1. One-electron Bloch operators S(k_b), T(k_b), V_nuc(k_b) at band k-points.
  integrals::PeriodicOneElectronKPoints one_e_band;
  if (!integrals::build_periodic_one_electron_kpoints(cell, normalized_orb, band_kpoints, gopt,
                                                      one_e_band, error)) {
    return false;
  }
  const std::size_t nbf = one_e_band.nbf;
  const std::size_t nbk = band_kpoints.size();
  const std::size_t nsk = scf_state.scf_kpoints.size();
  if (scf_state.nbf != nbf) {
    error = "periodic band evaluation basis size mismatch against converged SCF state";
    return false;
  }

  // 2. Non-SCF Coulomb J(k_b) contracted with the gauge-invariant fitted SCF auxiliary vector c.
  integrals::PeriodicRsGdfKPoints df_band;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, normalized_orb, normalized_aux, band_kpoints,
                                                one_e_band.overlap_k, gopt, df_band, error)) {
    return false;
  }
  std::vector<std::vector<std::complex<double>>> j_band_k;
  if (!df_band.build_coulomb_j_from_fitted_coefficients(scf_state.scf_df_coeffs, j_band_k, error)) {
    return false;
  }

  // 3. Non-SCF exact exchange K(k_b) for periodic hybrids (PBE0 / HSE06, chunked in budget).
  const bool is_uks = scf_state.unrestricted;
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan);
  if (is_program &&
      (options.semilocal_program == nullptr || options.semilocal_program->evaluate == nullptr)) {
    error = "periodic band evaluation Program XC requires a valid SemilocalPointProgram";
    return false;
  }
  const bool needs_tau =
      is_r2scan || (is_program && (options.semilocal_program->ingredient_mask & 8u) != 0u);
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);
  std::vector<std::vector<std::complex<double>>> k_band_k;
  std::vector<std::vector<std::complex<double>>> k_band_beta_k;
  if (has_exx) {
    integrals::PeriodicGaussianOptions gopt_exx = gopt;
    if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
    if (!integrals::build_periodic_rs_gdf_band_exchange_k(
            cell, normalized_orb, normalized_aux, scf_state.scf_kpoints, scf_state.scf_densities_k,
            band_kpoints, one_e_band.overlap_k, gopt_exx, k_band_k, error)) {
      return false;
    }
    if (is_uks) {
      if (!integrals::build_periodic_rs_gdf_band_exchange_k(
              cell, normalized_orb, normalized_aux, scf_state.scf_kpoints,
              scf_state.scf_densities_beta_k, band_kpoints, one_e_band.overlap_k, gopt_exx,
              k_band_beta_k, error)) {
        return false;
      }
    }
  }

  // 4. Non-SCF unit-cell Becke XC potential V_xc(k_b) from the converged SCF electron density.
  detail::PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, normalized_orb, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }
  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(normalized_orb, options.screening_tolerance, grid_nbf);
  if (grid_nbf != nbf) {
    error = "periodic band evaluation AO grid basis count mismatch";
    return false;
  }
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells)
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag + 1.0e-6,
                                           core::kDefaultMaxLatticeImages, true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  std::vector<std::vector<double>> scf_da_re, scf_da_im, scf_db_re, scf_db_im;
  deinterleave_complex_matrices(scf_state.scf_densities_k, scf_da_re, scf_da_im);
  if (is_uks) {
    deinterleave_complex_matrices(scf_state.scf_densities_beta_k, scf_db_re, scf_db_im);
  }
  std::vector<std::vector<double>> vxc_band_r(nbk, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_band_i(nbk, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_band_beta_r(is_uks ? nbk : 0u,
                                                   std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> vxc_band_beta_i(is_uks ? nbk : 0u,
                                                   std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<std::complex<double>>> scf_phi, scf_gx, scf_gy, scf_gz;
  std::vector<std::vector<std::complex<double>>> band_phi, band_gx, band_gy, band_gz;
  KPointXcBlasWorkspace ws;
  std::vector<double> rho_a_t(kXcTilePoints), rho_b_t(is_uks ? kXcTilePoints : 0u);
  std::vector<double> grx_a_t(kXcTilePoints), gry_a_t(kXcTilePoints), grz_a_t(kXcTilePoints);
  std::vector<double> grx_b_t(is_uks ? kXcTilePoints : 0u), gry_b_t(is_uks ? kXcTilePoints : 0u),
      grz_b_t(is_uks ? kXcTilePoints : 0u);
  std::vector<double> tau_a_t(kXcTilePoints), tau_b_t(is_uks ? kXcTilePoints : 0u);
  std::vector<double> vr_tile(kXcTilePoints, 0.0);
  std::vector<double> vgx_tile(kXcTilePoints, 0.0);
  std::vector<double> vgy_tile(kXcTilePoints, 0.0);
  std::vector<double> vgz_tile(kXcTilePoints, 0.0);
  std::vector<double> vt_tile(kXcTilePoints, 0.0);
  std::vector<double> vr_beta_tile(is_uks ? kXcTilePoints : 0u, 0.0);
  std::vector<double> vgx_beta_tile(is_uks ? kXcTilePoints : 0u, 0.0);
  std::vector<double> vgy_beta_tile(is_uks ? kXcTilePoints : 0u, 0.0);
  std::vector<double> vgz_beta_tile(is_uks ? kXcTilePoints : 0u, 0.0);
  std::vector<double> vt_beta_tile(is_uks ? kXcTilePoints : 0u, 0.0);

  const std::size_t npts = grid.size();
  for (std::size_t offset = 0; offset < npts; offset += kXcTilePoints) {
    const std::size_t count = std::min(kXcTilePoints, npts - offset);
    // Pass 1: Evaluate converged cell-periodic density/gradient/tau from SCF k-mesh and XC derivs.
    evaluate_periodic_ao_tile_kpoints(cell, grid_shells, ao_trans, scf_state.scf_kpoints,
                                      grid.points.data() + 3u * offset, count, nbf, scf_phi, scf_gx,
                                      scf_gy, scf_gz);
    std::fill_n(rho_a_t.begin(), count, 0.0);
    std::fill_n(grx_a_t.begin(), count, 0.0);
    std::fill_n(gry_a_t.begin(), count, 0.0);
    std::fill_n(grz_a_t.begin(), count, 0.0);
    std::fill_n(tau_a_t.begin(), count, 0.0);
    if (is_uks) {
      std::fill_n(rho_b_t.begin(), count, 0.0);
      std::fill_n(grx_b_t.begin(), count, 0.0);
      std::fill_n(gry_b_t.begin(), count, 0.0);
      std::fill_n(grz_b_t.begin(), count, 0.0);
      std::fill_n(tau_b_t.begin(), count, 0.0);
    }
    for (std::size_t m = 0; m < nsk; ++m) {
      ws.load_ao_tile(scf_phi[m].data(), scf_gx[m].data(), scf_gy[m].data(), scf_gz[m].data(),
                      count, nbf);
      ws.accumulate_density(scf_da_re[m].data(), scf_da_im[m].data(), count, nbf,
                            scf_state.scf_kpoints[m].weight, needs_tau, rho_a_t.data(),
                            grx_a_t.data(), gry_a_t.data(), grz_a_t.data(), tau_a_t.data());
      if (is_uks) {
        ws.accumulate_density(scf_db_re[m].data(), scf_db_im[m].data(), count, nbf,
                              scf_state.scf_kpoints[m].weight, needs_tau, rho_b_t.data(),
                              grx_b_t.data(), gry_b_t.data(), grz_b_t.data(), tau_b_t.data());
      }
    }
    bool any_active = false;
    for (std::size_t g = 0; g < count; ++g) {
      const double wg = grid.weights[offset + g];
      vr_tile[g] = vgx_tile[g] = vgy_tile[g] = vgz_tile[g] = vt_tile[g] = 0.0;
      if (is_uks) {
        vr_beta_tile[g] = vgx_beta_tile[g] = vgy_beta_tile[g] = vgz_beta_tile[g] = vt_beta_tile[g] =
            0.0;
      }
      double rho_spin[2]{0.0, 0.0};
      double grad_spin[2][3]{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      double tau_spin[2]{0.0, 0.0};
      if (is_uks) {
        rho_spin[0] = rho_a_t[g];
        rho_spin[1] = rho_b_t[g];
        grad_spin[0][0] = grx_a_t[g];
        grad_spin[0][1] = gry_a_t[g];
        grad_spin[0][2] = grz_a_t[g];
        grad_spin[1][0] = grx_b_t[g];
        grad_spin[1][1] = gry_b_t[g];
        grad_spin[1][2] = grz_b_t[g];
        tau_spin[0] = tau_a_t[g];
        tau_spin[1] = tau_b_t[g];
        for (int s = 0; s < 2; ++s) {
          if (rho_spin[s] < 0.0 && rho_spin[s] > -1.0e-12) {
            rho_spin[s] = 0.0;
            grad_spin[s][0] = grad_spin[s][1] = grad_spin[s][2] = 0.0;
            tau_spin[s] = 0.0;
          }
          if (rho_spin[s] < 0.0 || !std::isfinite(rho_spin[s])) {
            error = "periodic band evaluation encountered negative or non-finite spin density";
            return false;
          }
          if (needs_tau) {
            if (tau_spin[s] < 0.0 && tau_spin[s] > -1.0e-12) tau_spin[s] = 0.0;
            if (tau_spin[s] < 0.0 || !std::isfinite(tau_spin[s])) {
              error = "periodic band evaluation encountered negative or non-finite spin tau";
              return false;
            }
          }
        }
      } else {
        double rho = rho_a_t[g];
        double grx = grx_a_t[g], gry = gry_a_t[g], grz = grz_a_t[g];
        double tau_tot = tau_a_t[g];
        if (rho < 0.0 && rho > -1.0e-12) {
          rho = 0.0;
          grx = gry = grz = 0.0;
          tau_tot = 0.0;
        }
        if (rho < 0.0 || !std::isfinite(rho)) {
          error = "periodic band evaluation encountered negative or non-finite density";
          return false;
        }
        if (needs_tau) {
          if (tau_tot < 0.0 && tau_tot > -1.0e-12) tau_tot = 0.0;
          if (tau_tot < 0.0 || !std::isfinite(tau_tot)) {
            error = "periodic band evaluation encountered negative or non-finite kinetic density";
            return false;
          }
        }
        rho_spin[0] = rho_spin[1] = 0.5 * rho;
        grad_spin[0][0] = grad_spin[1][0] = 0.5 * grx;
        grad_spin[0][1] = grad_spin[1][1] = 0.5 * gry;
        grad_spin[0][2] = grad_spin[1][2] = 0.5 * grz;
        tau_spin[0] = tau_spin[1] = 0.5 * tau_tot;
      }
      if (rho_spin[0] + rho_spin[1] == 0.0) continue;
      any_active = true;
      if (is_r2scan) {
        try {
          const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
          vr_tile[g] = wg * val.rho[0];
          vgx_tile[g] = wg * val.gradient[0][0];
          vgy_tile[g] = wg * val.gradient[0][1];
          vgz_tile[g] = wg * val.gradient[0][2];
          vt_tile[g] = wg * val.kinetic[0];
          if (is_uks) {
            vr_beta_tile[g] = wg * val.rho[1];
            vgx_beta_tile[g] = wg * val.gradient[1][0];
            vgy_beta_tile[g] = wg * val.gradient[1][1];
            vgz_beta_tile[g] = wg * val.gradient[1][2];
            vt_beta_tile[g] = wg * val.kinetic[1];
          }
        } catch (const std::exception& exc) {
          error = std::string("shared r2SCAN XC evaluator failed during band evaluation: ") +
                  exc.what();
          return false;
        }
      } else if (is_program) {
        try {
          const auto val = options.semilocal_program->evaluate(rho_spin, grad_spin, tau_spin);
          vr_tile[g] = wg * val.rho[0];
          vgx_tile[g] = wg * val.gradient[0][0];
          vgy_tile[g] = wg * val.gradient[0][1];
          vgz_tile[g] = wg * val.gradient[0][2];
          vt_tile[g] = wg * val.kinetic[0];
          if (is_uks) {
            vr_beta_tile[g] = wg * val.rho[1];
            vgx_beta_tile[g] = wg * val.gradient[1][0];
            vgy_beta_tile[g] = wg * val.gradient[1][1];
            vgz_beta_tile[g] = wg * val.gradient[1][2];
            vt_beta_tile[g] = wg * val.kinetic[1];
          }
        } catch (const std::exception& exc) {
          error = std::string("periodic SemilocalPointProgram XC failed during band evaluation: ") +
                  exc.what();
          return false;
        }
      } else if (is_hse06) {
        const auto val =
            point::evaluate_hse06(rho_spin, grad_spin, options.exchange_sr_omega, 0.25);
        if (!val.valid) {
          error = "shared HSE06 XC point evaluator rejected density feature during band evaluation";
          return false;
        }
        vr_tile[g] = wg * val.rho[0];
        vgx_tile[g] = wg * val.gradient[0][0];
        vgy_tile[g] = wg * val.gradient[0][1];
        vgz_tile[g] = wg * val.gradient[0][2];
        vt_tile[g] = 0.0;
        if (is_uks) {
          vr_beta_tile[g] = wg * val.rho[1];
          vgx_beta_tile[g] = wg * val.gradient[1][0];
          vgy_beta_tile[g] = wg * val.gradient[1][1];
          vgz_beta_tile[g] = wg * val.gradient[1][2];
          vt_beta_tile[g] = 0.0;
        }
      } else {
        const double x_scale = is_pbe0 ? 0.75 : 1.0;
        const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
        if (!val.valid) {
          error = "shared PBE XC point evaluator rejected density feature during band evaluation";
          return false;
        }
        vr_tile[g] = wg * val.rho[0];
        vgx_tile[g] = wg * val.gradient[0][0];
        vgy_tile[g] = wg * val.gradient[0][1];
        vgz_tile[g] = wg * val.gradient[0][2];
        vt_tile[g] = 0.0;
        if (is_uks) {
          vr_beta_tile[g] = wg * val.rho[1];
          vgx_beta_tile[g] = wg * val.gradient[1][0];
          vgy_beta_tile[g] = wg * val.gradient[1][1];
          vgz_beta_tile[g] = wg * val.gradient[1][2];
          vt_beta_tile[g] = 0.0;
        }
      }
    }

    if (!any_active) continue;
    // Pass 2: Contract V_xc(k_b) at all requested band k-points using the converged XC potentials.
    evaluate_periodic_ao_tile_kpoints(cell, grid_shells, ao_trans, band_kpoints,
                                      grid.points.data() + 3u * offset, count, nbf, band_phi,
                                      band_gx, band_gy, band_gz);
    for (std::size_t b = 0; b < nbk; ++b) {
      ws.load_ao_tile(band_phi[b].data(), band_gx[b].data(), band_gy[b].data(), band_gz[b].data(),
                      count, nbf);
      ws.accumulate_vxc(count, nbf, vr_tile.data(), vgx_tile.data(), vgy_tile.data(),
                        vgz_tile.data(), vt_tile.data(), needs_tau, vxc_band_r[b].data(),
                        vxc_band_i[b].data());
      if (is_uks) {
        ws.accumulate_vxc(count, nbf, vr_beta_tile.data(), vgx_beta_tile.data(),
                          vgy_beta_tile.data(), vgz_beta_tile.data(), vt_beta_tile.data(),
                          needs_tau, vxc_band_beta_r[b].data(), vxc_band_beta_i[b].data());
      }
    }
  }
  std::vector<std::vector<std::complex<double>>> vxc_band_k;
  finalize_hermitian_vxc(nbf, vxc_band_r, vxc_band_i, vxc_band_k);
  std::vector<std::vector<std::complex<double>>> vxc_band_beta_k;
  if (is_uks) {
    finalize_hermitian_vxc(nbf, vxc_band_beta_r, vxc_band_beta_i, vxc_band_beta_k);
  }

  // 5. Assemble F(k_b), diagonalize in canonical orthogonal basis, and compute Mulliken PDOS.
  std::vector<std::size_t> atom_of_ao(nbf, 0u);
  for (const auto& sh : grid_shells) {
    for (std::size_t a = 0; a < sh.ao_count; ++a) atom_of_ao[sh.ao_begin + a] = sh.atom_index;
  }
  const std::size_t natoms = normalized_orb.atoms.size();

  std::vector<std::vector<double>> eps_band(nbk), eps_band_beta(is_uks ? nbk : 0u);
  std::vector<std::vector<std::complex<double>>> coeff_band(nbk),
      coeff_band_beta(is_uks ? nbk : 0u);
  std::vector<std::size_t> nmo_band(nbk, 0u);
  std::size_t min_nmo = nbf;

  auto build_hermitian_fock = [&](std::size_t b, const std::vector<std::complex<double>>& vxc_b,
                                  const std::vector<std::complex<double>>* k_b, double k_scale) {
    std::vector<std::complex<double>> fock_b(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      const double v_ii = vxc_b[i * nbf + i].real();
      std::complex<double> f_ii = one_e_band.kinetic_k[b][i * nbf + i] +
                                  one_e_band.nuclear_k[b][i * nbf + i] + j_band_k[b][i * nbf + i] +
                                  std::complex<double>(v_ii, 0.0);
      if (k_b != nullptr) f_ii -= k_scale * (*k_b)[i * nbf + i];
      fock_b[i * nbf + i] = {f_ii.real(), 0.0};
      for (std::size_t j = 0; j < i; ++j) {
        const auto v_ij = 0.5 * (vxc_b[i * nbf + j] + std::conj(vxc_b[j * nbf + i]));
        std::complex<double> f_ij = one_e_band.kinetic_k[b][i * nbf + j] +
                                    one_e_band.nuclear_k[b][i * nbf + j] +
                                    j_band_k[b][i * nbf + j] + v_ij;
        if (k_b != nullptr) f_ij -= k_scale * (*k_b)[i * nbf + j];
        fock_b[i * nbf + j] = f_ij;
        fock_b[j * nbf + i] = std::conj(f_ij);
      }
    }
    return fock_b;
  };

  for (std::size_t b = 0; b < nbk; ++b) {
    std::vector<std::complex<double>> x_b;
    if (!build_periodic_canonical_orthogonalizer_complex(one_e_band.overlap_k[b], nbf,
                                                         options.overlap_lindep_threshold, x_b,
                                                         nmo_band[b], error)) {
      return false;
    }
    if (nmo_band[b] == 0u) {
      error = "periodic band evaluation produced zero linearly independent orbitals";
      return false;
    }
    const double k_scale = is_uks ? ax : (0.5 * ax);
    const auto fock_a =
        build_hermitian_fock(b, vxc_band_k[b], has_exx ? &k_band_k[b] : nullptr, k_scale);
    solve_canonical_roothaan_complex(fock_a, x_b, nbf, nmo_band[b], eps_band[b], coeff_band[b]);
    if (is_uks) {
      const auto fock_b =
          build_hermitian_fock(b, vxc_band_beta_k[b], has_exx ? &k_band_beta_k[b] : nullptr, ax);
      solve_canonical_roothaan_complex(fock_b, x_b, nbf, nmo_band[b], eps_band_beta[b],
                                       coeff_band_beta[b]);
    }
    min_nmo = std::min(min_nmo, nmo_band[b]);
  }

  const std::size_t out_bands = is_uks ? (2u * min_nmo) : min_nmo;
  out.n_kpoints = nbk;
  out.n_bands = out_bands;
  out.n_atoms = natoms;
  out.eigenvalues.assign(nbk * out_bands, 0.0);
  if (compute_projections) {
    out.atom_projections.assign(nbk * out_bands * natoms, 0.0);
  }
  auto store_spin_bands = [&](std::size_t b, std::size_t band_offset,
                              const std::vector<double>& eps_b,
                              const std::vector<std::complex<double>>& cmat) {
    const std::size_t nmo_b = nmo_band[b];
    for (std::size_t i = 0; i < min_nmo; ++i) {
      out.eigenvalues[b * out_bands + band_offset + i] = eps_b[i];
    }
    if (compute_projections) {
      const auto& smat = one_e_band.overlap_k[b];
      for (std::size_t i = 0; i < min_nmo; ++i) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          std::complex<double> sc_mui{0.0, 0.0};
          const auto* srow = smat.data() + mu * nbf;
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            sc_mui += srow[nu] * cmat[nu * nmo_b + i];
          }
          const double w = (std::conj(cmat[mu * nmo_b + i]) * sc_mui).real();
          out.atom_projections[(b * out_bands + band_offset + i) * natoms + atom_of_ao[mu]] += w;
        }
      }
    }
  };
  for (std::size_t b = 0; b < nbk; ++b) {
    store_spin_bands(b, 0u, eps_band[b], coeff_band[b]);
    if (is_uks) {
      store_spin_bands(b, min_nmo, eps_band_beta[b], coeff_band_beta[b]);
    }
  }
  return true;
}

namespace detail {

bool build_periodic_canonical_orthogonalizer_complex_pub(
    const std::vector<std::complex<double>>& overlap, std::size_t nbf, double lindep_threshold,
    std::vector<std::complex<double>>& x_mat, std::size_t& nmo, std::string& error) {
  return build_periodic_canonical_orthogonalizer_complex(overlap, nbf, lindep_threshold, x_mat, nmo,
                                                         error);
}

void solve_canonical_roothaan_complex_pub(const std::vector<std::complex<double>>& fock,
                                          const std::vector<std::complex<double>>& x_mat,
                                          std::size_t nbf, std::size_t nmo,
                                          std::vector<double>& eps_out,
                                          std::vector<std::complex<double>>& coeff_out) {
  solve_canonical_roothaan_complex(fock, x_mat, nbf, nmo, eps_out, coeff_out);
}

bool evaluate_periodic_xc_point_rks_pub(PeriodicXcFunctional functional, double exchange_sr_omega,
                                        const SemilocalPointProgram* semilocal_program, double rho,
                                        double gx, double gy, double gz, double tau,
                                        double& exc_out, double& vr_out, double& vgx_out,
                                        double& vgy_out, double& vgz_out, double& vt_out) {
  exc_out = 0.0;
  vr_out = vgx_out = vgy_out = vgz_out = vt_out = 0.0;
  if (!(rho > 0.0) || !std::isfinite(rho)) return true;
  const double rho_spin[2]{0.5 * rho, 0.5 * rho};
  const double grad_spin[2][3]{{0.5 * gx, 0.5 * gy, 0.5 * gz}, {0.5 * gx, 0.5 * gy, 0.5 * gz}};
  const double tau_clamped = (tau > 0.0 && std::isfinite(tau)) ? tau : 0.0;
  const double tau_spin[2]{0.5 * tau_clamped, 0.5 * tau_clamped};
  if (functional == PeriodicXcFunctional::R2scan) {
    try {
      const auto val = evaluate_r2scan_point(rho_spin, grad_spin, tau_spin);
      exc_out = val.energy;
      vr_out = val.rho[0];
      vgx_out = val.gradient[0][0];
      vgy_out = val.gradient[0][1];
      vgz_out = val.gradient[0][2];
      vt_out = val.kinetic[0];
      return true;
    } catch (const std::exception&) {
      return false;
    }
  }
  if (functional == PeriodicXcFunctional::Program) {
    if (semilocal_program == nullptr || semilocal_program->evaluate == nullptr) return false;
    try {
      const auto val = semilocal_program->evaluate(rho_spin, grad_spin, tau_spin);
      exc_out = val.energy;
      vr_out = val.rho[0];
      vgx_out = val.gradient[0][0];
      vgy_out = val.gradient[0][1];
      vgz_out = val.gradient[0][2];
      vt_out = val.kinetic[0];
      return true;
    } catch (const std::exception&) {
      return false;
    }
  }
  if (functional == PeriodicXcFunctional::Hse06) {
    const auto val = point::evaluate_hse06(rho_spin, grad_spin, exchange_sr_omega, 0.25);
    if (!val.valid) return false;
    exc_out = val.energy;
    vr_out = val.rho[0];
    vgx_out = val.gradient[0][0];
    vgy_out = val.gradient[0][1];
    vgz_out = val.gradient[0][2];
    return true;
  }
  const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
  const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
  if (!val.valid) return false;
  exc_out = val.energy;
  vr_out = val.rho[0];
  vgx_out = val.gradient[0][0];
  vgy_out = val.gradient[0][1];
  vgz_out = val.gradient[0][2];
  return true;
}

bool evaluate_periodic_bloch_ao_grid_slice_cpu(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const PeriodicUnitCellGrid& grid, std::size_t point_offset, std::size_t point_count,
    const std::vector<core::PeriodicKPoint>& kpoints, double screening_tolerance,
    std::vector<std::vector<std::complex<double>>>& val_k_out,
    std::vector<std::vector<std::complex<double>>>& gx_k_out,
    std::vector<std::vector<std::complex<double>>>& gy_k_out,
    std::vector<std::vector<std::complex<double>>>& gz_k_out, std::string& error) {
  std::size_t nbf = 0;
  const auto shells = prepare_periodic_grid_shells(orbital_system, screening_tolerance, nbf);
  if (nbf == 0u || kpoints.empty()) {
    error = "periodic Bloch AO grid evaluation requires non-empty shells and k-points";
    return false;
  }
  if (point_offset > grid.size() || point_count > grid.size() - point_offset) {
    error = "periodic Bloch AO grid slice out of bounds";
    return false;
  }
  double max_shell_r = 0.0;
  for (const auto& sh : shells) max_shell_r = std::max(max_shell_r, std::sqrt(sh.cutoff_radius_sq));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag, core::kDefaultMaxLatticeImages,
                                           true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });
  evaluate_periodic_ao_tile_kpoints(cell, shells, ao_trans, kpoints,
                                    grid.points.data() + 3u * point_offset, point_count, nbf,
                                    val_k_out, gx_k_out, gy_k_out, gz_k_out);
  return true;
}

bool evaluate_periodic_bloch_ao_grid_cpu(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const PeriodicUnitCellGrid& grid, const std::vector<core::PeriodicKPoint>& kpoints,
    double screening_tolerance, std::vector<std::vector<std::complex<double>>>& val_k_out,
    std::vector<std::vector<std::complex<double>>>& gx_k_out,
    std::vector<std::vector<std::complex<double>>>& gy_k_out,
    std::vector<std::vector<std::complex<double>>>& gz_k_out, std::string& error) {
  return evaluate_periodic_bloch_ao_grid_slice_cpu(cell, orbital_system, grid, 0u, grid.size(),
                                                   kpoints, screening_tolerance, val_k_out,
                                                   gx_k_out, gy_k_out, gz_k_out, error);
}

bool evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
    const core::System& orbital_system, const core::System* auxiliary_basis,
    const std::vector<core::PeriodicKPoint>& raw_kpoints,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const std::vector<std::vector<std::complex<double>>>* energy_weighted_densities_k,
    const PeriodicRksOptions& options,
    std::vector<std::vector<std::complex<double>>>* overlap_k_out,
    std::vector<std::vector<std::complex<double>>>* fock_k_out, std::vector<double>* forces_out,
    std::string& error) {
  if (!orbital_system.periodic.enabled) {
    error = "fixed-density periodic RKS evaluation requires a periodic system";
    return false;
  }
  if (raw_kpoints.empty() || densities_k.size() != raw_kpoints.size()) {
    error = "fixed-density periodic RKS evaluation requires matching k-points and densities";
    return false;
  }
  core::PeriodicCell cell;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  cell, error)) {
    return false;
  }
  std::vector<core::PeriodicKPoint> kpoints = raw_kpoints;
  const std::size_t nk = kpoints.size();
  double wsum = 0.0;
  for (const auto& kp : kpoints) wsum += kp.weight;
  if (!(wsum > 0.0) || !std::isfinite(wsum)) {
    error = "periodic k-point weights must have a strictly positive finite sum";
    return false;
  }
  for (auto& kp : kpoints) kp.weight /= wsum;

  core::System generated_aux;
  const core::System* aux_ptr = auxiliary_basis;
  if (aux_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(orbital_system, generated_aux, error)) {
      return false;
    }
    aux_ptr = &generated_aux;
  }
  const core::System& normalized_aux = *aux_ptr;

  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  integrals::PeriodicOneElectronKPoints one_e;
  if (!integrals::build_periodic_one_electron_kpoints(cell, orbital_system, kpoints, gopt, one_e,
                                                      error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  for (std::size_t m = 0; m < nk; ++m) {
    if (densities_k[m].size() != nbf * nbf) {
      error = "fixed-density periodic RKS density block size mismatch";
      return false;
    }
  }

  integrals::PeriodicRsGdfKPoints df;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, orbital_system, normalized_aux, kpoints,
                                                one_e.overlap_k, gopt, df, error)) {
    return false;
  }

  double madelung_const = 0.0;
  integrals::PeriodicRsGdfKPointsExchange exx_df;
  integrals::PeriodicGaussianOptions gopt_exx = gopt;
  if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
  if (has_exx) {
    if (is_pbe0) {
      std::array<std::size_t, 3> pbe0_kmesh{1u, 1u, 1u};
      if (!integrals::infer_uniform_kpoint_mesh(kpoints, pbe0_kmesh, error)) return false;
      if (!integrals::evaluate_periodic_madelung_constant(
              cell, pbe0_kmesh, options.ewald_eta_override, options.screening_tolerance,
              madelung_const, nullptr, error)) {
        return false;
      }
    }
    if (!integrals::build_periodic_rs_gdf_kpoints_exchange(cell, orbital_system, normalized_aux,
                                                           kpoints, one_e.overlap_k, gopt_exx,
                                                           exx_df, error)) {
      return false;
    }
  }

  auto triple_hermitian_complex = [nbf](const std::vector<std::complex<double>>& a,
                                        const std::vector<std::complex<double>>& b) {
    std::vector<std::complex<double>> ab(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const auto aik = a[i * nbf + k];
        if (aik == std::complex<double>{0.0, 0.0}) continue;
        for (std::size_t j = 0; j < nbf; ++j) ab[i * nbf + j] += aik * b[k * nbf + j];
      }
    }
    std::vector<std::complex<double>> out(nbf * nbf, {0.0, 0.0});
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const auto abik = ab[i * nbf + k];
        if (abik == std::complex<double>{0.0, 0.0}) continue;
        for (std::size_t j = 0; j < nbf; ++j) out[i * nbf + j] += abik * a[k * nbf + j];
      }
    }
    for (std::size_t i = 0; i < nbf; ++i) {
      out[i * nbf + i] = {out[i * nbf + i].real(), 0.0};
      for (std::size_t j = 0; j < i; ++j) {
        const auto sym = 0.5 * (out[i * nbf + j] + std::conj(out[j * nbf + i]));
        out[i * nbf + j] = sym;
        out[j * nbf + i] = std::conj(sym);
      }
    }
    return out;
  };

  PeriodicUnitCellGrid grid;
  if (!build_periodic_becke_grid(cell, orbital_system, options.grid_spec, options.grid_level, grid,
                                 error)) {
    return false;
  }
  std::size_t grid_nbf = 0;
  const auto grid_shells =
      prepare_periodic_grid_shells(orbital_system, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& sh : grid_shells)
    max_shell_r = std::max(max_shell_r, std::sqrt(sh.cutoff_radius_sq));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag, core::kDefaultMaxLatticeImages,
                                           true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  if (overlap_k_out != nullptr) *overlap_k_out = one_e.overlap_k;

  if (fock_k_out != nullptr) {
    std::vector<std::vector<std::complex<double>>> j_k, k_k, vxc_k;
    if (!df.build_coulomb_j(densities_k, j_k, error)) return false;
    if (has_exx && !exx_df.build_exchange_k(densities_k, k_k, error)) return false;
    PeriodicAoGridCacheKPoints ao_cache;
    double exc = 0.0, quad_e = 0.0;
    if (!integrate_periodic_kpoints_rks(cell, grid_shells, ao_trans, grid, kpoints, nbf, ao_cache,
                                        densities_k, options.xc_functional,
                                        options.exchange_sr_omega, options.semilocal_program, exc,
                                        quad_e, vxc_k, error)) {
      return false;
    }
    fock_k_out->assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      if (has_exx && is_pbe0) {
        const auto sds = triple_hermitian_complex(one_e.overlap_k[m], densities_k[m]);
        for (std::size_t i = 0; i < nbf * nbf; ++i) k_k[m][i] += madelung_const * sds[i];
      }
      auto& fm = (*fock_k_out)[m];
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        fm[i] = one_e.kinetic_k[m][i] + one_e.nuclear_k[m][i] + j_k[m][i] + vxc_k[m][i];
        if (has_exx) fm[i] -= 0.5 * ax * k_k[m][i];
      }
      for (std::size_t i = 0; i < nbf; ++i) {
        fm[i * nbf + i] = {fm[i * nbf + i].real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
          const auto sym = 0.5 * (fm[i * nbf + j] + std::conj(fm[j * nbf + i]));
          fm[i * nbf + j] = sym;
          fm[j * nbf + i] = std::conj(sym);
        }
      }
    }
  }

  if (forces_out != nullptr) {
    if (energy_weighted_densities_k == nullptr || energy_weighted_densities_k->size() != nk) {
      error = "fixed-density periodic RKS force evaluation requires energy-weighted densities";
      return false;
    }
    std::vector<std::vector<std::complex<double>>> w_eff_k = *energy_weighted_densities_k;
    if (is_pbe0) {
      const double fac = 0.5 * ax * madelung_const;
      for (std::size_t m = 0; m < nk; ++m) {
        const auto dsd = triple_hermitian_complex(densities_k[m], one_e.overlap_k[m]);
        for (std::size_t i = 0; i < nbf * nbf; ++i) w_eff_k[m][i] += fac * dsd[i];
      }
    }

    std::vector<double> g_ion, g_1e, g_df, g_exx, g_xc;
    if (!integrals::evaluate_periodic_ion_ewald_derivatives(
            cell, orbital_system.atoms, options.ewald_eta_override, options.screening_tolerance,
            &g_ion, nullptr, error) ||
        !integrals::evaluate_periodic_one_electron_kpoints_derivatives(
            cell, orbital_system, kpoints, densities_k, w_eff_k, gopt, &g_1e, nullptr, error) ||
        !integrals::evaluate_periodic_rs_gdf_kpoints_derivatives(
            cell, orbital_system, normalized_aux, df, densities_k, gopt, &g_df, nullptr, error) ||
        !evaluate_periodic_kpoints_xc_derivatives(
            cell, orbital_system, grid_shells, ao_trans, grid, options.grid_spec, kpoints, nbf,
            densities_k, options.xc_functional, options.exchange_sr_omega,
            options.semilocal_program, &g_xc, nullptr, error)) {
      return false;
    }
    if (has_exx) {
      if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
              cell, orbital_system, normalized_aux, exx_df, densities_k, ax, gopt_exx, &g_exx,
              nullptr, error)) {
        return false;
      }
    } else {
      g_exx.assign(3u * orbital_system.atoms.size(), 0.0);
    }
    const std::size_t n3 = 3u * orbital_system.atoms.size();
    forces_out->assign(n3, 0.0);
    for (std::size_t i = 0; i < n3; ++i) {
      (*forces_out)[i] = -(g_ion[i] + g_1e[i] + g_df[i] + g_exx[i] + g_xc[i]);
    }
  }
  return true;
}

namespace {

/** 1-D primitive Gaussian derivatives d^n/dx^n [ x^l exp(-a x^2) ] for n = 0, 1, 2, 3. */
inline void gauss_1d_derivs_0123(unsigned l, double a, double x, double exp_ax2,
                                 double out[4]) noexcept {
  auto pow_x = [x](int k) -> double {
    if (k < 0) return 0.0;
    double p = 1.0;
    for (int i = 0; i < k; ++i) p *= x;
    return p;
  };
  const int li = static_cast<int>(l);
  const double a2 = a * a;
  const double a3 = a2 * a;
  out[0] = pow_x(li) * exp_ax2;
  out[1] = (static_cast<double>(li) * pow_x(li - 1) - 2.0 * a * pow_x(li + 1)) * exp_ax2;
  out[2] = (static_cast<double>(li * (li - 1)) * pow_x(li - 2) -
            2.0 * a * static_cast<double>(2 * li + 1) * pow_x(li) + 4.0 * a2 * pow_x(li + 2)) *
           exp_ax2;
  out[3] = (static_cast<double>(li * (li - 1) * (li - 2)) * pow_x(li - 3) -
            6.0 * a * static_cast<double>(li * li) * pow_x(li - 1) +
            12.0 * a2 * static_cast<double>(li + 1) * pow_x(li + 1) - 8.0 * a3 * pow_x(li + 3)) *
           exp_ax2;
}

/** Symmetric 3x3 index map (a, b) -> 0..5: (0,0)=0, (0,1)=1, (0,2)=2, (1,1)=3, (1,2)=4, (2,2)=5. */
inline int sym2_idx(int a, int b) noexcept {
  if (a > b) std::swap(a, b);
  static constexpr int kMap[3][3]{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  return kMap[a][b];
}

/** Symmetric 3x3x3 index map (a, b, c) -> 0..9. */
inline int sym3_idx(int a, int b, int c) noexcept {
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
  // 10 unique sorted triples: 000,001,002,011,012,022,111,112,122,222.
  if (a == 0) {
    if (b == 0) return c;      // 0, 1, 2
    if (b == 1) return 2 + c;  // 3, 4
    return 5;                  // 022
  }
  if (a == 1) {
    if (b == 1) return 5 + c;  // 6, 7
    return 8;                  // 122
  }
  return 9;  // 222
}

}  // namespace

void compute_periodic_xc_hessian_5x5_rks_cpu(PeriodicXcFunctional functional,
                                             double exchange_sr_omega,
                                             const SemilocalPointProgram* semilocal_program,
                                             bool needs_tau, double rho, double gx, double gy,
                                             double gz, double tk, double h5[5][5]) noexcept {
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) h5[i][j] = 0.0;
  }
  if (!(rho > 1.0e-12) || !std::isfinite(rho)) return;

  const double grad[3]{gx, gy, gz};

  // Path 1: Exact analytic second-order AD for PBE and PBE0 via compiler-owned ResponseJet.
  if (functional == PeriodicXcFunctional::Pbe || functional == PeriodicXcFunctional::Pbe0) {
    const double x_scale = (functional == PeriodicXcFunctional::Pbe0) ? 0.75 : 1.0;
    double raw[4][4]{};
    bool all_ok = true;
    for (int j = 0; j < 4; ++j) {
      const double dr = (j == 0) ? 1.0 : 0.0;
      const double dg[3]{(j == 1) ? 1.0 : 0.0, (j == 2) ? 1.0 : 0.0, (j == 3) ? 1.0 : 0.0};
      const auto resp = point::restricted_response(true, rho, grad, dr, dg, x_scale, 1.0);
      if (!resp.valid) {
        all_ok = false;
        break;
      }
      raw[0][j] = resp.rho[0];
      raw[1][j] = resp.gradient[0][0];
      raw[2][j] = resp.gradient[0][1];
      raw[3][j] = resp.gradient[0][2];
    }
    if (all_ok) {
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          h5[i][j] = 0.5 * (raw[i][j] + raw[j][i]);
        }
      }
      return;
    }
  }

  // Path 2: Exact analytic second-order AD for HSE06:
  //   PBE correlation via ResponseJet + WPBEH screened exchange via Dual2Second.
  //   Note: e_x^RKS(rho, g) = 2 * e_x^spin(rho/2, g/2) => d^2 e_x^RKS = 0.5 * d^2 e_x^spin.
  if (functional == PeriodicXcFunctional::Hse06 && std::isfinite(exchange_sr_omega) &&
      exchange_sr_omega > 0.0) {
    double raw[4][4]{};
    bool all_ok = true;
    for (int j = 0; j < 4; ++j) {
      const double dr = (j == 0) ? 1.0 : 0.0;
      const double dg[3]{(j == 1) ? 1.0 : 0.0, (j == 2) ? 1.0 : 0.0, (j == 3) ? 1.0 : 0.0};
      const auto resp = point::restricted_response(true, rho, grad, dr, dg, 0.0, 1.0);
      if (!resp.valid) {
        all_ok = false;
        break;
      }
      raw[0][j] = resp.rho[0];
      raw[1][j] = resp.gradient[0][0];
      raw[2][j] = resp.gradient[0][1];
      raw[3][j] = resp.gradient[0][2];
    }
    if (all_ok) {
      const double grad_spin[3]{0.5 * gx, 0.5 * gy, 0.5 * gz};
      double h4_ex[4][4]{};
      point::hse06_detail::eval_hse06_exchange_spin_hessian(0.5 * rho, grad_spin, exchange_sr_omega,
                                                            0.25, h4_ex);
      for (int i = 0; i < 4 && all_ok; ++i) {
        for (int j = 0; j < 4; ++j) {
          if (!std::isfinite(h4_ex[i][j])) {
            all_ok = false;
            break;
          }
          raw[i][j] += 0.5 * h4_ex[i][j];
        }
      }
      if (all_ok) {
        for (int i = 0; i < 4; ++i) {
          for (int j = 0; j < 4; ++j) {
            h5[i][j] = 0.5 * (raw[i][j] + raw[j][i]);
          }
        }
        return;
      }
    }
  }

  // Path 3: High-order 4th-order Richardson extrapolation (interior) and 2nd-order 3-point
  // forward stencil near tau = 0 for r2SCAN, arbitrary compiled SemilocalPointPrograms, and
  // any rare tail-underflow fallback.
  const int ndim = needs_tau ? 5 : 4;
  const double tk_safe = std::max(0.0, tk);
  const double base[5]{rho, gx, gy, gz, tk_safe};
  const double gnorm = std::sqrt(gx * gx + gy * gy + gz * gz);
  const double g_scale = std::max(gnorm, 1.0e-3 * rho);
  const double tk_scale = std::max(tk_safe, 1.0e-3 * rho);
  const double steps[5]{
      std::max(1.0e-12, 1.0e-4 * rho),      std::max(1.0e-12, 1.0e-4 * g_scale),
      std::max(1.0e-12, 1.0e-4 * g_scale),  std::max(1.0e-12, 1.0e-4 * g_scale),
      std::max(1.0e-12, 1.0e-4 * tk_scale),
  };
  auto eval_v = [&](const double x[5], double v_out[5]) -> bool {
    double e_dummy = 0.0;
    return evaluate_periodic_xc_point_rks_pub(functional, exchange_sr_omega, semilocal_program,
                                              x[0], x[1], x[2], x[3], 0.5 * x[4], e_dummy, v_out[0],
                                              v_out[1], v_out[2], v_out[3], v_out[4]);
  };

  double raw[5][5]{};
  for (int j = 0; j < ndim; ++j) {
    double h = steps[j];
    if (j == 0 && h >= 0.2 * rho) h = 0.1 * rho;
    if (j == 4 && tk_safe < 2.0 * h) {
      // 2nd-order 3-point forward difference at/near the tau = 0 boundary so small tk
      // does not shrink h into ULP roundoff cancellation.
      double x1[5]{base[0], base[1], base[2], base[3], base[4] + h};
      double x2[5]{base[0], base[1], base[2], base[3], base[4] + 2.0 * h};
      double v0[5]{}, v1[5]{}, v2[5]{};
      const bool ok0 = eval_v(base, v0);
      const bool ok1 = eval_v(x1, v1);
      const bool ok2 = eval_v(x2, v2);
      if (ok0 && ok1 && ok2) {
        const double inv_2h = 0.5 / h;
        for (int i = 0; i < ndim; ++i) {
          raw[i][j] = (-3.0 * v0[i] + 4.0 * v1[i] - v2[i]) * inv_2h;
        }
      } else if (ok0 && ok1) {
        for (int i = 0; i < ndim; ++i) raw[i][j] = (v1[i] - v0[i]) / h;
      }
      continue;
    }

    double xp1[5]{base[0], base[1], base[2], base[3], base[4]};
    double xm1[5]{base[0], base[1], base[2], base[3], base[4]};
    double xp2[5]{base[0], base[1], base[2], base[3], base[4]};
    double xm2[5]{base[0], base[1], base[2], base[3], base[4]};
    const double h2 = 0.5 * h;
    xp1[j] += h;
    xm1[j] -= h;
    xp2[j] += h2;
    xm2[j] -= h2;

    double vp1[5]{}, vm1[5]{}, vp2[5]{}, vm2[5]{};
    const bool okp1 = eval_v(xp1, vp1);
    const bool okm1 = eval_v(xm1, vm1);
    const bool okp2 = eval_v(xp2, vp2);
    const bool okm2 = eval_v(xm2, vm2);
    if (okp1 && okm1 && okp2 && okm2) {
      const double inv_2h = 0.5 / h;
      const double inv_h = 1.0 / h;
      for (int i = 0; i < ndim; ++i) {
        const double d_h = (vp1[i] - vm1[i]) * inv_2h;
        const double d_h2 = (vp2[i] - vm2[i]) * inv_h;
        raw[i][j] = (4.0 * d_h2 - d_h) / 3.0;
      }
    } else if (okp2 && okm2) {
      const double inv_h = 1.0 / h;
      for (int i = 0; i < ndim; ++i) raw[i][j] = (vp2[i] - vm2[i]) * inv_h;
    } else if (okp1 && okm1) {
      const double inv_2h = 0.5 / h;
      for (int i = 0; i < ndim; ++i) raw[i][j] = (vp1[i] - vm1[i]) * inv_2h;
    }
  }

  for (int i = 0; i < ndim; ++i) {
    for (int j = 0; j < ndim; ++j) {
      h5[i][j] = 0.5 * (raw[i][j] + raw[j][i]);
    }
  }
}

bool evaluate_periodic_becke_xc_qpoint_skeleton_cpu(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const PeriodicUnitCellGrid& grid, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::array<double, 3>& q_fractional,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const PeriodicRksOptions& options,
    std::vector<std::vector<std::vector<std::complex<double>>>>& vxc1_skel_kq_out,
    std::vector<std::complex<double>>& phi_xc_skel_q_out, std::string& error) {
  const std::size_t nat = orbital_system.atoms.size();
  const std::size_t nk = kpoints.size();
  const std::size_t npts = grid.size();
  if (nat == 0u || nk == 0u) {
    error = "periodic q-point XC skeleton requires non-empty atoms and k-points";
    return false;
  }
  std::size_t nbf = 0;
  const auto shells =
      prepare_periodic_grid_shells(orbital_system, options.screening_tolerance, nbf);
  if (nbf == 0u) {
    error = "periodic q-point XC skeleton requires non-empty orbital shells";
    return false;
  }
  const std::size_t nmodes = 3u * nat;
  const std::size_t nbf2 = nbf * nbf;

  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan);
  const bool needs_tau = is_r2scan || (is_program && options.semilocal_program != nullptr &&
                                       (options.semilocal_program->ingredient_mask & 8u) != 0u);

  vxc1_skel_kq_out.assign(nmodes, std::vector<std::vector<std::complex<double>>>(
                                      nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0})));
  phi_xc_skel_q_out.assign(nmodes * nmodes, {0.0, 0.0});
  if (npts == 0u) return true;

  std::vector<std::size_t> ao_atom(nbf, 0u);
  for (const auto& sh : shells) {
    for (std::size_t a = 0; a < sh.ao_count; ++a) ao_atom[sh.ao_begin + a] = sh.atom_index;
  }

  double max_shell_r = 0.0;
  for (const auto& sh : shells) max_shell_r = std::max(max_shell_r, std::sqrt(sh.cutoff_radius_sq));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag, core::kDefaultMaxLatticeImages,
                                           true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  // Evaluate Bloch AO jets (0, 1, 2, 3 spatial derivatives) at k, k+q, and k-q per grid point.
  std::vector<std::array<double, 3>> kp_0(nk), kp_p(nk), kp_m(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    for (int d = 0; d < 3; ++d) {
      kp_0[m][d] = kpoints[m].fractional[d];
      kp_p[m][d] = kpoints[m].fractional[d] + q_fractional[d];
      kp_m[m][d] = kpoints[m].fractional[d] - q_fractional[d];
    }
  }

  const std::size_t kn = nk * nbf;
  // Per grid point workspace (including 3rd derivatives at k, k+q, k-q for moving-grid
  // GGA/meta-GGA).
  std::vector<std::complex<double>> phi0(kn), g0(3u * kn), h0(6u * kn), t0(10u * kn);
  std::vector<std::complex<double>> phip(kn), gp(3u * kn), hp(6u * kn), tp(10u * kn);
  std::vector<std::complex<double>> phim(kn), gm(3u * kn), hm(6u * kn), tm(10u * kn);
  std::vector<std::complex<double>> ph_0(nk), ph_p(nk), ph_m(nk);
  std::vector<double> c_0, c_1, c_2, c_3;

  // Periodic Becke cluster and +q Bloch phases per image for exact moving-grid and
  // Becke partition-weight nuclear derivatives (1st and 2nd order).
  const bool has_owner_meta =
      (grid.owner_atom.size() == npts && grid.owner_shifted.size() == 3u * npts);
  PeriodicBeckeCluster cluster;
  std::vector<std::complex<double>> img_phase_q;
  std::size_t m_base = 0u;
  const unsigned becke_iters =
      options.grid_spec.partition_iterations == 0u ? 3u : options.grid_spec.partition_iterations;
  if (has_owner_meta) {
    if (!build_periodic_becke_cluster(cell, orbital_system, options.grid_spec, cluster, error)) {
      return false;
    }
    m_base = cluster.images.size();
    img_phase_q.resize(m_base);
    for (std::size_t a = 0; a < m_base; ++a) {
      const auto& im = cluster.images[a];
      const auto& ref_pos = orbital_system.atoms[im.atom].position;
      const auto f_img = cell.cartesian_to_fractional(
          {im.pos[0] - ref_pos[0], im.pos[1] - ref_pos[1], im.pos[2] - ref_pos[2]});
      const std::array<int, 3> sh_img{
          static_cast<int>(std::llround(f_img[0])),
          static_cast<int>(std::llround(f_img[1])),
          static_cast<int>(std::llround(f_img[2])),
      };
      img_phase_q[a] = bloch_phase_cpu(q_fractional, sh_img, {0, 0, 0});
    }
  }
  std::vector<double> dists(m_base + 1u, 0.0);
  std::vector<double> cell_p(m_base + 1u, 0.0);
  std::vector<double> cell_w(m_base + 1u, 0.0);
  std::vector<int> active_slot(m_base + 1u, -1);
  std::vector<std::size_t> active_images;
  std::vector<std::complex<double>> dl_active;
  std::vector<std::complex<double>> w_lambda(nmodes);
  std::vector<std::complex<double>> w_Lambda(nmodes * nmodes);
  std::vector<std::complex<double>> mean_dl(nmodes);

  // Per-mode skeleton density derivative vector dx_skel[mode][5] = (drho, dgx, dgy, dgz, dtk).
  std::vector<std::array<std::complex<double>, 5>> dx_skel(nmodes);
  std::vector<std::array<std::complex<double>, 5>> dv_kern(nmodes);
  std::vector<std::array<std::complex<double>, 5>> dv_vxc(nmodes);

  for (std::size_t g = 0; g < npts; ++g) {
    const double wg = grid.weights[g];
    if (wg == 0.0) continue;
    const std::array<double, 3> r{grid.points[3u * g], grid.points[3u * g + 1u],
                                  grid.points[3u * g + 2u]};

    std::fill(phi0.begin(), phi0.end(), std::complex<double>{0.0, 0.0});
    std::fill(g0.begin(), g0.end(), std::complex<double>{0.0, 0.0});
    std::fill(h0.begin(), h0.end(), std::complex<double>{0.0, 0.0});
    std::fill(t0.begin(), t0.end(), std::complex<double>{0.0, 0.0});
    std::fill(phip.begin(), phip.end(), std::complex<double>{0.0, 0.0});
    std::fill(gp.begin(), gp.end(), std::complex<double>{0.0, 0.0});
    std::fill(hp.begin(), hp.end(), std::complex<double>{0.0, 0.0});
    std::fill(tp.begin(), tp.end(), std::complex<double>{0.0, 0.0});
    std::fill(phim.begin(), phim.end(), std::complex<double>{0.0, 0.0});
    std::fill(gm.begin(), gm.end(), std::complex<double>{0.0, 0.0});
    std::fill(hm.begin(), hm.end(), std::complex<double>{0.0, 0.0});
    std::fill(tm.begin(), tm.end(), std::complex<double>{0.0, 0.0});

    for (const auto& sh : shells) {
      const std::size_t ncart = sh.cart_components.size();
      const std::array<double, 3> diff{r[0] - sh.center[0], r[1] - sh.center[1],
                                       r[2] - sh.center[2]};
      const auto f_raw = cell.cartesian_to_fractional(diff);
      const std::array<std::int32_t, 3> n0{
          static_cast<std::int32_t>(std::round(f_raw[0])),
          static_cast<std::int32_t>(std::round(f_raw[1])),
          static_cast<std::int32_t>(std::round(f_raw[2])),
      };
      const std::array<double, 3> base_vec = cell.fractional_to_cartesian(
          {f_raw[0] - static_cast<double>(n0[0]), f_raw[1] - static_cast<double>(n0[1]),
           f_raw[2] - static_cast<double>(n0[2])});
      const double tr_break_sq = (std::sqrt(sh.cutoff_radius_sq) + half_diag) *
                                 (std::sqrt(sh.cutoff_radius_sq) + half_diag);

      for (const auto& tr : ao_trans) {
        if (tr.norm_squared > tr_break_sq) break;
        const double dx = base_vec[0] - tr.vector[0];
        const double dy = base_vec[1] - tr.vector[1];
        const double dz = base_vec[2] - tr.vector[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.cutoff_radius_sq) continue;

        c_0.assign(ncart, 0.0);
        c_1.assign(3u * ncart, 0.0);
        c_2.assign(6u * ncart, 0.0);
        c_3.assign(10u * ncart, 0.0);

        for (const auto& prim : sh.primitives) {
          const double a = prim.exponent;
          const double ex = std::exp(-a * dx * dx);
          const double ey = std::exp(-a * dy * dy);
          const double ez = std::exp(-a * dz * dz);
          const double ccoef = prim.coefficient;
          for (std::size_t c = 0; c < ncart; ++c) {
            const auto& lc = sh.cart_components[c];
            double fx[4], fy[4], fz[4];
            gauss_1d_derivs_0123(lc[0], a, dx, ex, fx);
            gauss_1d_derivs_0123(lc[1], a, dy, ey, fy);
            gauss_1d_derivs_0123(lc[2], a, dz, ez, fz);
            c_0[c] += ccoef * fx[0] * fy[0] * fz[0];
            c_1[0u * ncart + c] += ccoef * fx[1] * fy[0] * fz[0];
            c_1[1u * ncart + c] += ccoef * fx[0] * fy[1] * fz[0];
            c_1[2u * ncart + c] += ccoef * fx[0] * fy[0] * fz[1];
            c_2[0u * ncart + c] += ccoef * fx[2] * fy[0] * fz[0];  // xx
            c_2[1u * ncart + c] += ccoef * fx[1] * fy[1] * fz[0];  // xy
            c_2[2u * ncart + c] += ccoef * fx[1] * fy[0] * fz[1];  // xz
            c_2[3u * ncart + c] += ccoef * fx[0] * fy[2] * fz[0];  // yy
            c_2[4u * ncart + c] += ccoef * fx[0] * fy[1] * fz[1];  // yz
            c_2[5u * ncart + c] += ccoef * fx[0] * fy[0] * fz[2];  // zz
            // 3rd spatial derivatives: 000,001,002,011,012,022,111,112,122,222.
            c_3[0u * ncart + c] += ccoef * fx[3] * fy[0] * fz[0];
            c_3[1u * ncart + c] += ccoef * fx[2] * fy[1] * fz[0];
            c_3[2u * ncart + c] += ccoef * fx[2] * fy[0] * fz[1];
            c_3[3u * ncart + c] += ccoef * fx[1] * fy[2] * fz[0];
            c_3[4u * ncart + c] += ccoef * fx[1] * fy[1] * fz[1];
            c_3[5u * ncart + c] += ccoef * fx[1] * fy[0] * fz[2];
            c_3[6u * ncart + c] += ccoef * fx[0] * fy[3] * fz[0];
            c_3[7u * ncart + c] += ccoef * fx[0] * fy[2] * fz[1];
            c_3[8u * ncart + c] += ccoef * fx[0] * fy[1] * fz[2];
            c_3[9u * ncart + c] += ccoef * fx[0] * fy[0] * fz[3];
          }
        }

        for (std::size_t m = 0; m < nk; ++m) {
          ph_0[m] = bloch_phase_cpu(kp_0[m], n0, tr.shift);
          ph_p[m] = bloch_phase_cpu(kp_p[m], n0, tr.shift);
          ph_m[m] = bloch_phase_cpu(kp_m[m], n0, tr.shift);
        }

        for (std::size_t a = 0; a < sh.ao_count; ++a) {
          const double* wrow = sh.cart_to_ao.data() + a * ncart;
          double v0 = 0.0, v1[3]{}, v2[6]{}, v3[10]{};
          for (std::size_t c = 0; c < ncart; ++c) {
            const double w = wrow[c];
            if (w == 0.0) continue;
            v0 += w * c_0[c];
            for (int d = 0; d < 3; ++d) v1[d] += w * c_1[static_cast<std::size_t>(d) * ncart + c];
            for (int d = 0; d < 6; ++d) v2[d] += w * c_2[static_cast<std::size_t>(d) * ncart + c];
            for (int d = 0; d < 10; ++d) v3[d] += w * c_3[static_cast<std::size_t>(d) * ncart + c];
          }
          for (std::size_t m = 0; m < nk; ++m) {
            const std::size_t km = m * nbf + sh.ao_begin + a;
            phi0[km] += v0 * ph_0[m];
            phip[km] += v0 * ph_p[m];
            phim[km] += v0 * ph_m[m];
            for (int d = 0; d < 3; ++d) {
              g0[static_cast<std::size_t>(d) * kn + km] += v1[d] * ph_0[m];
              gp[static_cast<std::size_t>(d) * kn + km] += v1[d] * ph_p[m];
              gm[static_cast<std::size_t>(d) * kn + km] += v1[d] * ph_m[m];
            }
            for (int d = 0; d < 6; ++d) {
              h0[static_cast<std::size_t>(d) * kn + km] += v2[d] * ph_0[m];
              hp[static_cast<std::size_t>(d) * kn + km] += v2[d] * ph_p[m];
              hm[static_cast<std::size_t>(d) * kn + km] += v2[d] * ph_m[m];
            }
            for (int d = 0; d < 10; ++d) {
              t0[static_cast<std::size_t>(d) * kn + km] += v3[d] * ph_0[m];
              tp[static_cast<std::size_t>(d) * kn + km] += v3[d] * ph_p[m];
              tm[static_cast<std::size_t>(d) * kn + km] += v3[d] * ph_m[m];
            }
          }
        }
      }
    }

    // Evaluate ground-state density (rho0, gx0, gy0, gz0, tk0 = 2*tau0).
    double rho0 = 0.0, gx0 = 0.0, gy0 = 0.0, gz0 = 0.0, tk0 = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      const auto* dm = densities_k[m].data();
      const std::size_t off = m * nbf;
      double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0, tkk = 0.0;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t km = off + mu;
        const auto* drow = dm + mu * nbf;
        std::complex<double> sz{0.0, 0.0}, syx{0.0, 0.0}, syy{0.0, 0.0}, syz{0.0, 0.0};
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t knu = off + nu;
          const auto dmn = drow[nu];
          sz += dmn * std::conj(phi0[knu]);
          if (needs_tau) {
            syx += dmn * std::conj(g0[0u * kn + knu]);
            syy += dmn * std::conj(g0[1u * kn + knu]);
            syz += dmn * std::conj(g0[2u * kn + knu]);
          }
        }
        rk += (phi0[km] * sz).real();
        gxk += (g0[0u * kn + km] * sz).real();
        gyk += (g0[1u * kn + km] * sz).real();
        gzk += (g0[2u * kn + km] * sz).real();
        if (needs_tau) {
          tkk += (g0[0u * kn + km] * syx + g0[1u * kn + km] * syy + g0[2u * kn + km] * syz).real();
        }
      }
      rho0 += wk * rk;
      gx0 += 2.0 * wk * gxk;
      gy0 += 2.0 * wk * gyk;
      gz0 += 2.0 * wk * gzk;
      tk0 += wk * tkk;
    }
    if (!(rho0 > 1.0e-12)) continue;
    if (tk0 < 0.0) tk0 = 0.0;

    double exc_pt = 0.0, vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vt = 0.0;
    if (!evaluate_periodic_xc_point_rks_pub(options.xc_functional, options.exchange_sr_omega,
                                            options.semilocal_program, rho0, gx0, gy0, gz0,
                                            0.5 * tk0, exc_pt, vr, vgx, vgy, vgz, vt)) {
      error = "periodic q-point XC skeleton point evaluator failed";
      return false;
    }
    double h5[5][5];
    compute_periodic_xc_hessian_5x5_rks_cpu(options.xc_functional, options.exchange_sr_omega,
                                            options.semilocal_program, needs_tau, rho0, gx0, gy0,
                                            gz0, tk0, h5);

    const double wvr = wg * vr;
    const double wvg[3]{wg * vgx, wg * vgy, wg * vgz};
    const double wvt = needs_tau ? (wg * vt) : 0.0;
    const double wv_arr[5]{wvr, wvg[0], wvg[1], wvg[2], wvt};

    // 0. Owner atom phase and exact 1st & 2nd periodic Becke partition-weight derivatives
    //    w_lambda[b] = d_b^(+q)(ln W_o), w_Lambda[a,b] = (1/W_o) d_a^(-q) d_b^(+q) W_o.
    std::size_t owner = 0u;
    std::complex<double> e_o{1.0, 0.0};
    std::fill(w_lambda.begin(), w_lambda.end(), std::complex<double>{0.0, 0.0});
    std::fill(w_Lambda.begin(), w_Lambda.end(), std::complex<double>{0.0, 0.0});
    if (has_owner_meta) {
      owner = static_cast<std::size_t>(grid.owner_atom[g]);
      const std::array<double, 3> owner_shifted{grid.owner_shifted[3u * g],
                                                grid.owner_shifted[3u * g + 1u],
                                                grid.owner_shifted[3u * g + 2u]};
      const auto& owner_ref = orbital_system.atoms[owner].position;
      const auto f_own = cell.cartesian_to_fractional({owner_shifted[0] - owner_ref[0],
                                                       owner_shifted[1] - owner_ref[1],
                                                       owner_shifted[2] - owner_ref[2]});
      const std::array<int, 3> sh_own{
          static_cast<int>(std::llround(f_own[0])),
          static_cast<int>(std::llround(f_own[1])),
          static_cast<int>(std::llround(f_own[2])),
      };
      e_o = bloch_phase_cpu(q_fractional, sh_own, {0, 0, 0});

      const std::array<double, 3> pt_off{r[0] - owner_shifted[0], r[1] - owner_shifted[1],
                                         r[2] - owner_shifted[2]};
      const double r_owner =
          std::sqrt(pt_off[0] * pt_off[0] + pt_off[1] * pt_off[1] + pt_off[2] * pt_off[2]);
      std::size_t owner_local_idx = std::numeric_limits<std::size_t>::max();
      for (std::size_t a = 0; a < m_base; ++a) {
        const auto& im = cluster.images[a];
        const double dx = r[0] - im.pos[0];
        const double dy = r[1] - im.pos[1];
        const double dz = r[2] - im.pos[2];
        dists[a] = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (owner_local_idx == std::numeric_limits<std::size_t>::max() && im.atom == owner) {
          const double odx = im.pos[0] - owner_shifted[0];
          const double ody = im.pos[1] - owner_shifted[1];
          const double odz = im.pos[2] - owner_shifted[2];
          if (odx * odx + ody * ody + odz * odz < 1.0e-18) owner_local_idx = a;
        }
      }
      const bool extra_owner = (owner_local_idx == std::numeric_limits<std::size_t>::max());
      const std::size_t m_tot = extra_owner ? (m_base + 1u) : m_base;
      if (extra_owner) {
        owner_local_idx = m_base;
        dists[m_base] = r_owner;
      }
      if (m_tot > 1u &&
          evaluate_periodic_becke_weights(cluster, dists, extra_owner, owner, owner_shifted,
                                          becke_iters, cell_w, cell_p)) {
        if (cell_w[owner_local_idx] > kBeckeWeightFloor) {
          active_images.clear();
          std::fill(active_slot.begin(), active_slot.begin() + static_cast<std::ptrdiff_t>(m_tot),
                    -1);
          for (std::size_t a = 0; a < m_tot; ++a) {
            if (a == owner_local_idx || cell_w[a] > 1.0e-14) {
              active_slot[a] = static_cast<int>(active_images.size());
              active_images.push_back(a);
            }
          }
          const std::size_t n_act = active_images.size();
          dl_active.assign(n_act * nmodes, {0.0, 0.0});

          auto accum_becke_pair = [&](std::size_t a, std::size_t b, std::size_t atom_a,
                                      std::size_t atom_b, const std::array<double, 3>& pos_a,
                                      const std::array<double, 3>& pos_b,
                                      const std::complex<double>& ea,
                                      const std::complex<double>& eb, double rab_x, double rab_y,
                                      double rab_z, double inv_rab, double a_adj) {
            if (inv_rab == 0.0) return;
            const int sa = active_slot[a];
            const int sb = active_slot[b];
            if (sa < 0 && sb < 0) return;
            const double coef_a = ((a == owner_local_idx) ? 1.0 : 0.0) - cell_w[a];
            const double coef_b = ((b == owner_local_idx) ? 1.0 : 0.0) - cell_w[b];
            const double ra = dists[a];
            const double rb = dists[b];
            const double mu = std::clamp((ra - rb) * inv_rab, -1.0, 1.0);
            const double nu = mu + a_adj * (1.0 - mu * mu);
            double s_ab = 0.0, ds_dnu = 0.0, d2s_dnu2 = 0.0;
            becke_step_deriv12(nu, becke_iters, s_ab, ds_dnu, d2s_dnu2);
            if (ds_dnu == 0.0 && d2s_dnu2 == 0.0) return;
            const double dnu_dmu = 1.0 - 2.0 * a_adj * mu;
            const double s1 = ds_dnu * dnu_dmu;
            const double s2 = d2s_dnu2 * dnu_dmu * dnu_dmu + ds_dnu * (-2.0 * a_adj);
            double fa1 = 0.0, fa2 = 0.0, fb1 = 0.0, fb2 = 0.0;
            if (s_ab > 1.0e-15) {
              fa1 = s1 / s_ab;
              fa2 = s2 / s_ab - fa1 * fa1;
            }
            if (1.0 - s_ab > 1.0e-15) {
              fb1 = -s1 / (1.0 - s_ab);
              fb2 = -s2 / (1.0 - s_ab) - fb1 * fb1;
            }
            const double c1 = coef_a * fa1 + coef_b * fb1;
            const double c2 = coef_a * fa2 + coef_b * fb2;

            // Collect up to 3 distinct atoms in {atom_a, atom_b, owner} with deduplicated
            // relative-displacement +q phase weights cu (P_a - P_o), cv (P_b - P_o), cR
            // (P_a - P_b).
            std::size_t inv_at[3]{};
            std::size_t n_inv = 0u;
            auto add_at = [&](std::size_t at) {
              for (std::size_t k = 0; k < n_inv; ++k) {
                if (inv_at[k] == at) return;
              }
              inv_at[n_inv++] = at;
            };
            add_at(atom_a);
            add_at(atom_b);
            add_at(owner);

            std::complex<double> cu[3]{}, cv[3]{}, cR[3]{};
            for (std::size_t k = 0; k < n_inv; ++k) {
              const std::size_t at = inv_at[k];
              if (at == atom_a) cu[k] += ea;
              if (at == owner) cu[k] -= e_o;
              if (at == atom_b) cv[k] += eb;
              if (at == owner) cv[k] -= e_o;
              cR[k] = cu[k] - cv[k];
            }
            // Note: if a == owner_local_idx then pos_a == owner_shifted and ea == e_o, so
            // cu == 0.
            const double ua[3]{
                (ra > kZeroDistEps) ? (r[0] - pos_a[0]) / ra : 0.0,
                (ra > kZeroDistEps) ? (r[1] - pos_a[1]) / ra : 0.0,
                (ra > kZeroDistEps) ? (r[2] - pos_a[2]) / ra : 0.0,
            };
            const double ub[3]{
                (rb > kZeroDistEps) ? (r[0] - pos_b[0]) / rb : 0.0,
                (rb > kZeroDistEps) ? (r[1] - pos_b[1]) / rb : 0.0,
                (rb > kZeroDistEps) ? (r[2] - pos_b[2]) / rb : 0.0,
            };
            const double eab[3]{rab_x * inv_rab, rab_y * inv_rab, rab_z * inv_rab};

            std::size_t modes_loc[9]{};
            std::complex<double> dmu_loc[9]{}, dR_loc[9]{};
            std::size_t k_of[9]{};
            int ax_of[9]{};
            std::size_t n_loc = 0u;
            for (std::size_t k = 0; k < n_inv; ++k) {
              for (int ax = 0; ax < 3; ++ax) {
                const std::size_t mode = 3u * inv_at[k] + static_cast<std::size_t>(ax);
                const auto dra = -cu[k] * ua[ax];
                const auto drb = -cv[k] * ub[ax];
                const auto dR = cR[k] * eab[ax];
                const auto dmu = (dra - drb - mu * dR) * inv_rab;
                modes_loc[n_loc] = mode;
                dmu_loc[n_loc] = dmu;
                dR_loc[n_loc] = dR;
                k_of[n_loc] = k;
                ax_of[n_loc] = ax;
                ++n_loc;
                if (c1 != 0.0) w_lambda[mode] += c1 * dmu;
                if (sa >= 0 && fa1 != 0.0) {
                  dl_active[static_cast<std::size_t>(sa) * nmodes + mode] += fa1 * dmu;
                }
                if (sb >= 0 && fb1 != 0.0) {
                  dl_active[static_cast<std::size_t>(sb) * nmodes + mode] += fb1 * dmu;
                }
              }
            }
            if (c1 == 0.0 && c2 == 0.0) return;
            const double inv_ra = (ra > kZeroDistEps) ? (1.0 / ra) : 0.0;
            const double inv_rb = (rb > kZeroDistEps) ? (1.0 / rb) : 0.0;
            for (std::size_t p = 0; p < n_loc; ++p) {
              const std::size_t mp = modes_loc[p];
              const std::size_t k1 = k_of[p];
              const int ax1 = ax_of[p];
              const auto cu1_c = std::conj(cu[k1]);
              const auto cv1_c = std::conj(cv[k1]);
              const auto cR1_c = std::conj(cR[k1]);
              const auto dmu1_c = std::conj(dmu_loc[p]);
              const auto dR1_c = std::conj(dR_loc[p]);
              for (std::size_t q = 0; q < n_loc; ++q) {
                const std::size_t mq = modes_loc[q];
                const std::size_t k2 = k_of[q];
                const int ax2 = ax_of[q];
                const double delta_ax = (ax1 == ax2) ? 1.0 : 0.0;
                const double hra = (delta_ax - ua[ax1] * ua[ax2]) * inv_ra;
                const double hrb = (delta_ax - ub[ax1] * ub[ax2]) * inv_rb;
                const double hR = (delta_ax - eab[ax1] * eab[ax2]) * inv_rab;
                const auto d2ra = cu1_c * cu[k2] * hra;
                const auto d2rb = cv1_c * cv[k2] * hrb;
                const auto d2R = cR1_c * cR[k2] * hR;
                const auto d2mu =
                    (d2ra - d2rb - mu * d2R - dmu1_c * dR_loc[q] - dR1_c * dmu_loc[q]) * inv_rab;
                w_Lambda[mp * nmodes + mq] += c2 * dmu1_c * dmu_loc[q] + c1 * d2mu;
              }
            }
          };

          for (const std::size_t a : active_images) {
            if (a >= m_base) continue;
            const auto& ima = cluster.images[a];
            const double* inv_row = cluster.inv_rab.data() + a * m_base;
            const double* adj_row = cluster.pair_a_adj.data() + a * m_base;
            const double* vec_row = cluster.rab_vec.data() + 3u * a * m_base;
            for (std::size_t b = 0; b < m_base; ++b) {
              if (b == a) continue;
              if (active_slot[b] >= 0 && b > a) continue;
              const auto& imb = cluster.images[b];
              accum_becke_pair(a, b, ima.atom, imb.atom, ima.pos, imb.pos, img_phase_q[a],
                               img_phase_q[b], vec_row[3u * b], vec_row[3u * b + 1u],
                               vec_row[3u * b + 2u], inv_row[b], adj_row[b]);
            }
          }
          if (extra_owner) {
            for (std::size_t b = 0; b < m_base; ++b) {
              const auto& imb = cluster.images[b];
              const double dx = owner_shifted[0] - imb.pos[0];
              const double dy = owner_shifted[1] - imb.pos[1];
              const double dz = owner_shifted[2] - imb.pos[2];
              const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
              if (d < kZeroDistEps) continue;
              accum_becke_pair(m_base, b, owner, imb.atom, owner_shifted, imb.pos, e_o,
                               img_phase_q[b], dx, dy, dz, 1.0 / d,
                               cluster.a_adj_atom[owner * nat + imb.atom]);
            }
          }

          // Complete softmax 2nd derivative:
          //   Lambda_{pq} += lambda_p^* lambda_q - Cov_W(dl_p, dl_q).
          std::fill(mean_dl.begin(), mean_dl.end(), std::complex<double>{0.0, 0.0});
          for (std::size_t ci = 0; ci < n_act; ++ci) {
            const double wc = cell_w[active_images[ci]];
            if (wc == 0.0) continue;
            const auto* dl_row = dl_active.data() + ci * nmodes;
            for (std::size_t p = 0; p < nmodes; ++p) mean_dl[p] += wc * dl_row[p];
          }
          for (std::size_t p = 0; p < nmodes; ++p) {
            const auto lp_c = std::conj(w_lambda[p]);
            const auto mp_c = std::conj(mean_dl[p]);
            for (std::size_t q = 0; q < nmodes; ++q) {
              std::complex<double> e_pq{0.0, 0.0};
              for (std::size_t ci = 0; ci < n_act; ++ci) {
                const double wc = cell_w[active_images[ci]];
                if (wc == 0.0) continue;
                e_pq += wc * std::conj(dl_active[ci * nmodes + p]) * dl_active[ci * nmodes + q];
              }
              const auto cov_pq = e_pq - mp_c * mean_dl[q];
              w_Lambda[p * nmodes + q] += lp_c * w_lambda[q] - cov_pq;
            }
          }
        }
      }
    }

    // 1. Skeleton first-order density features dx_skel[mode] (wavevector +q), including
    //    both orbital-center motion and rigid grid-point translation with owner atom:
    //   D_b(phi_mu^k) = -delta(at_mu, at_b) d_a(phi_mu^{k+q}) + delta(owner, at_b) e_o
    //   d_a(phi_mu^k)
    for (std::size_t mode = 0; mode < nmodes; ++mode) {
      dx_skel[mode].fill({0.0, 0.0});
    }
    double dx0_spatial[3][5]{};
    dx0_spatial[0][0] = gx0;
    dx0_spatial[1][0] = gy0;
    dx0_spatial[2][0] = gz0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      const auto* dm = densities_k[m].data();
      const std::size_t off = m * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t km = off + mu;
        const std::size_t at_mu = ao_atom[mu];
        const auto* drow = dm + mu * nbf;
        // Term 1: moving mu (uses gp, hp at k+q against conj(phi0, g0) at k).
        std::complex<double> z0{0.0, 0.0}, zg[3]{};
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t knu = off + nu;
          const auto dmn = drow[nu];
          z0 += dmn * std::conj(phi0[knu]);
          for (int gdir = 0; gdir < 3; ++gdir) {
            zg[gdir] += dmn * std::conj(g0[static_cast<std::size_t>(gdir) * kn + knu]);
          }
        }
        if (has_owner_meta) {
          for (int a = 0; a < 3; ++a) {
            for (int gdir = 0; gdir < 3; ++gdir) {
              const auto h_ag = h0[static_cast<std::size_t>(sym2_idx(a, gdir)) * kn + km];
              const auto g_g = g0[static_cast<std::size_t>(gdir) * kn + km];
              dx0_spatial[a][1 + gdir] += 2.0 * wk * (h_ag * z0 + g_g * zg[a]).real();
              if (needs_tau) {
                dx0_spatial[a][4] += 2.0 * wk * (h_ag * zg[gdir]).real();
              }
            }
          }
        }
        for (int a = 0; a < 3; ++a) {
          const std::size_t mode = 3u * at_mu + static_cast<std::size_t>(a);
          const auto dphi = -gp[static_cast<std::size_t>(a) * kn + km];
          dx_skel[mode][0] += wk * dphi * z0;
          for (int gdir = 0; gdir < 3; ++gdir) {
            const auto dg = -hp[static_cast<std::size_t>(sym2_idx(a, gdir)) * kn + km];
            dx_skel[mode][1 + gdir] += wk * (dg * z0 + dphi * zg[gdir]);
            if (needs_tau) {
              dx_skel[mode][4] += wk * dg * zg[gdir];
            }
          }
        }
        // Term 2: moving nu (uses conj(gm, hm) at k-q against phi0, g0 at k).
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t knu = off + nu;
          const std::size_t at_nu = ao_atom[nu];
          const auto dmn = wk * drow[nu];
          if (dmn == std::complex<double>{0.0, 0.0}) continue;
          const auto p_mu = phi0[km];
          const std::complex<double> g_mu[3]{g0[0u * kn + km], g0[1u * kn + km], g0[2u * kn + km]};
          for (int a = 0; a < 3; ++a) {
            const std::size_t mode = 3u * at_nu + static_cast<std::size_t>(a);
            const auto dphi_c = -std::conj(gm[static_cast<std::size_t>(a) * kn + knu]);
            dx_skel[mode][0] += dmn * p_mu * dphi_c;
            for (int gdir = 0; gdir < 3; ++gdir) {
              const auto dg_c =
                  -std::conj(hm[static_cast<std::size_t>(sym2_idx(a, gdir)) * kn + knu]);
              dx_skel[mode][1 + gdir] += dmn * (g_mu[gdir] * dphi_c + p_mu * dg_c);
              if (needs_tau) {
                dx_skel[mode][4] += dmn * g_mu[gdir] * dg_c;
              }
            }
          }
        }
      }
    }
    if (has_owner_meta) {
      for (int a = 0; a < 3; ++a) {
        const std::size_t mode = 3u * owner + static_cast<std::size_t>(a);
        for (int i = 0; i < 5; ++i) dx_skel[mode][i] += e_o * dx0_spatial[a][i];
      }
    }

    // Apply local XC Hessian H5 to dx_skel -> dv_kern = wg * H5 * dx_skel,
    // and add Becke weight derivative -> dv_vxc = dv_kern + (wg * lambda) * vxc0.
    const int ndim = needs_tau ? 5 : 4;
    for (std::size_t mode = 0; mode < nmodes; ++mode) {
      dv_kern[mode].fill({0.0, 0.0});
      dv_vxc[mode].fill({0.0, 0.0});
      for (int i = 0; i < ndim; ++i) {
        std::complex<double> acc{0.0, 0.0};
        for (int j = 0; j < ndim; ++j) acc += h5[i][j] * dx_skel[mode][j];
        dv_kern[mode][i] = wg * acc;
        dv_vxc[mode][i] = dv_kern[mode][i] + w_lambda[mode] * wv_arr[i];
      }
    }

    // 2. Weight Hessian, Weight x Density-Gradient, and Kernel contributions to Phi^(xc,skel):
    //    sum_g [ wg * exc * Lambda_{ab}
    //          + lambda_a^* (w_vxc0 . dx_b) + lambda_b (w_vxc0 . dx_a)^*
    //          + dx_a^H (wg * H5) dx_b ].
    std::vector<std::complex<double>> s_dot(nmodes, {0.0, 0.0});
    for (std::size_t mode = 0; mode < nmodes; ++mode) {
      std::complex<double> acc{0.0, 0.0};
      for (int i = 0; i < ndim; ++i) acc += wv_arr[i] * dx_skel[mode][i];
      s_dot[mode] = acc;
    }
    const double wg_exc = wg * exc_pt;
    for (std::size_t ma = 0; ma < nmodes; ++ma) {
      const auto la_c = std::conj(w_lambda[ma]);
      const auto sda_c = std::conj(s_dot[ma]);
      for (std::size_t mb = 0; mb < nmodes; ++mb) {
        std::complex<double> acc =
            wg_exc * w_Lambda[ma * nmodes + mb] + la_c * s_dot[mb] + w_lambda[mb] * sda_c;
        for (int i = 0; i < ndim; ++i) acc += std::conj(dx_skel[ma][i]) * dv_kern[mb][i];
        phi_xc_skel_q_out[ma * nmodes + mb] += acc;
      }
    }

    // 3. Second-order total skeleton density contribution to Phi^(xc,skel):
    //    sum_g w_g [ vr rho^(2) + vg . grad rho^(2) + vt tk^(2) ], including moving-grid terms.
    const auto eo_c = std::conj(e_o);
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      const auto* dm = densities_k[m].data();
      const std::size_t off = m * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t km = off + mu;
        const std::size_t at_mu = ao_atom[mu];
        const auto* drow = dm + mu * nbf;

        // 3a. Same-orbital 2nd derivatives (center-center, grid-grid, center-grid, grid-center).
        std::complex<double> z0{0.0, 0.0}, zg[3]{};
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t knu = off + nu;
          const auto dmn = drow[nu];
          z0 += dmn * std::conj(phi0[knu]);
          for (int gdir = 0; gdir < 3; ++gdir) {
            zg[gdir] += dmn * std::conj(g0[static_cast<std::size_t>(gdir) * kn + knu]);
          }
        }
        const auto c_phi = wvr * z0 + wvg[0] * zg[0] + wvg[1] * zg[1] + wvg[2] * zg[2];
        const std::complex<double> c_g[3]{wvg[0] * z0 + wvt * zg[0], wvg[1] * z0 + wvt * zg[1],
                                          wvg[2] * z0 + wvt * zg[2]};
        for (int a = 0; a < 3; ++a) {
          const std::size_t ma_mu = 3u * at_mu + static_cast<std::size_t>(a);
          const std::size_t ma_own = 3u * owner + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            const std::size_t mb_mu = 3u * at_mu + static_cast<std::size_t>(b);
            const std::size_t mb_own = 3u * owner + static_cast<std::size_t>(b);
            const std::size_t s2 = static_cast<std::size_t>(sym2_idx(a, b));
            std::complex<double> term0 = c_phi * h0[s2 * kn + km];
            for (int gdir = 0; gdir < 3; ++gdir) {
              term0 += c_g[gdir] * t0[static_cast<std::size_t>(sym3_idx(a, b, gdir)) * kn + km];
            }
            const double val0 = 2.0 * wk * term0.real();
            phi_xc_skel_q_out[ma_mu * nmodes + mb_mu] += val0;
            if (has_owner_meta) {
              // Grid-grid: (+e_o^* e_o) * d_a d_b phi0 = +d_a d_b phi0.
              phi_xc_skel_q_out[ma_own * nmodes + mb_own] += val0;
              // Grid(a) x Center(b): -e_o^* * d_a d_b phi^{k+q} (plus conjugate from nu at (mb,
              // ma)).
              std::complex<double> term_p = c_phi * hp[s2 * kn + km];
              for (int gdir = 0; gdir < 3; ++gdir) {
                term_p += c_g[gdir] * tp[static_cast<std::size_t>(sym3_idx(a, b, gdir)) * kn + km];
              }
              const auto contrib_p = -wk * eo_c * term_p;
              phi_xc_skel_q_out[ma_own * nmodes + mb_mu] += contrib_p;
              phi_xc_skel_q_out[mb_mu * nmodes + ma_own] += std::conj(contrib_p);
              // Center(a) x Grid(b): -e_o * d_a d_b phi^{k-q} (plus conjugate from nu at (mb, ma)).
              std::complex<double> term_m = c_phi * hm[s2 * kn + km];
              for (int gdir = 0; gdir < 3; ++gdir) {
                term_m += c_g[gdir] * tm[static_cast<std::size_t>(sym3_idx(a, b, gdir)) * kn + km];
              }
              const auto contrib_m = -wk * e_o * term_m;
              phi_xc_skel_q_out[ma_mu * nmodes + mb_own] += contrib_m;
              phi_xc_skel_q_out[mb_own * nmodes + ma_mu] += std::conj(contrib_m);
            }
          }
        }

        // 3b. Cross-orbital: (D_b phi_mu)(D_a^* phi_nu^*) at k+q and (D_a^* phi_mu)(D_b phi_nu^*)
        // at k-q.
        auto contract_pair =
            [&](const std::complex<double>& dphi1, const std::complex<double> dg1[3],
                const std::complex<double>& dphi2, const std::complex<double> dg2[3]) {
              std::complex<double> acc = wvr * dphi1 * dphi2;
              for (int gdir = 0; gdir < 3; ++gdir) {
                acc += wvg[gdir] * (dg1[gdir] * dphi2 + dphi1 * dg2[gdir]);
                if (needs_tau) acc += wvt * dg1[gdir] * dg2[gdir];
              }
              return acc;
            };
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t knu = off + nu;
          const std::size_t at_nu = ao_atom[nu];
          const auto dmn = wk * drow[nu];
          if (dmn == std::complex<double>{0.0, 0.0}) continue;

          for (int a = 0; a < 3; ++a) {
            const auto dphi_nu_p = std::conj(gp[static_cast<std::size_t>(a) * kn + knu]);
            const auto dphi_mu_m = gm[static_cast<std::size_t>(a) * kn + km];
            const auto dphi_nu_0c = std::conj(g0[static_cast<std::size_t>(a) * kn + knu]);
            const auto dphi_mu_0 = g0[static_cast<std::size_t>(a) * kn + km];
            std::complex<double> dg_nu_p[3], dg_mu_m[3], dg_nu_0c[3], dg_mu_0[3];
            for (int gdir = 0; gdir < 3; ++gdir) {
              const std::size_t s2 = static_cast<std::size_t>(sym2_idx(a, gdir));
              dg_nu_p[gdir] = std::conj(hp[s2 * kn + knu]);
              dg_mu_m[gdir] = hm[s2 * kn + km];
              dg_nu_0c[gdir] = std::conj(h0[s2 * kn + knu]);
              dg_mu_0[gdir] = h0[s2 * kn + km];
            }
            const std::size_t ma_nu = 3u * at_nu + static_cast<std::size_t>(a);
            const std::size_t ma_mu = 3u * at_mu + static_cast<std::size_t>(a);
            const std::size_t ma_own = 3u * owner + static_cast<std::size_t>(a);

            for (int b = 0; b < 3; ++b) {
              const auto dphi_mu_p = gp[static_cast<std::size_t>(b) * kn + km];
              const auto dphi_nu_m = std::conj(gm[static_cast<std::size_t>(b) * kn + knu]);
              const auto dphi_mu_0b = g0[static_cast<std::size_t>(b) * kn + km];
              const auto dphi_nu_0bc = std::conj(g0[static_cast<std::size_t>(b) * kn + knu]);
              std::complex<double> dg_mu_p[3], dg_nu_m[3], dg_mu_0b[3], dg_nu_0bc[3];
              for (int gdir = 0; gdir < 3; ++gdir) {
                const std::size_t s2 = static_cast<std::size_t>(sym2_idx(b, gdir));
                dg_mu_p[gdir] = hp[s2 * kn + km];
                dg_nu_m[gdir] = std::conj(hm[s2 * kn + knu]);
                dg_mu_0b[gdir] = h0[s2 * kn + km];
                dg_nu_0bc[gdir] = std::conj(h0[s2 * kn + knu]);
              }
              const std::size_t mb_mu = 3u * at_mu + static_cast<std::size_t>(b);
              const std::size_t mb_nu = 3u * at_nu + static_cast<std::size_t>(b);
              const std::size_t mb_own = 3u * owner + static_cast<std::size_t>(b);

              // Center-center (k+q and k-q).
              phi_xc_skel_q_out[ma_nu * nmodes + mb_mu] +=
                  dmn * contract_pair(dphi_mu_p, dg_mu_p, dphi_nu_p, dg_nu_p);
              phi_xc_skel_q_out[ma_mu * nmodes + mb_nu] +=
                  dmn * contract_pair(dphi_mu_m, dg_mu_m, dphi_nu_m, dg_nu_m);

              if (has_owner_meta) {
                // k+q moving-grid cross terms:
                phi_xc_skel_q_out[ma_own * nmodes + mb_mu] -=
                    dmn * eo_c * contract_pair(dphi_mu_p, dg_mu_p, dphi_nu_0c, dg_nu_0c);
                phi_xc_skel_q_out[ma_nu * nmodes + mb_own] -=
                    dmn * e_o * contract_pair(dphi_mu_0b, dg_mu_0b, dphi_nu_p, dg_nu_p);
                phi_xc_skel_q_out[ma_own * nmodes + mb_own] +=
                    dmn * contract_pair(dphi_mu_0b, dg_mu_0b, dphi_nu_0c, dg_nu_0c);

                // k-q moving-grid cross terms:
                phi_xc_skel_q_out[ma_mu * nmodes + mb_own] -=
                    dmn * e_o * contract_pair(dphi_mu_m, dg_mu_m, dphi_nu_0bc, dg_nu_0bc);
                phi_xc_skel_q_out[ma_own * nmodes + mb_nu] -=
                    dmn * eo_c * contract_pair(dphi_mu_0, dg_mu_0, dphi_nu_m, dg_nu_m);
                phi_xc_skel_q_out[ma_own * nmodes + mb_own] +=
                    dmn * contract_pair(dphi_mu_0, dg_mu_0, dphi_nu_0bc, dg_nu_0bc);
              }
            }
          }
        }
      }
    }

    // 4. First-order skeleton XC potential V_xc,skel^(1)(k_m + q, k_m; mode):
    //    (i)   kernel + weight-deriv term: <phi_mu^{k+q} | dv_vxc[mode] | phi_nu^k>
    //    (ii)  bra center deriv (at_mu == at_mode): <(-d_a phi_mu^k) | v_xc0 | phi_nu^k>
    //    (iii) ket center deriv (at_nu == at_mode): <phi_mu^{k+q} | v_xc0 | (-d_a phi_nu^{k+q})>
    //    (iv)  moving-grid deriv (owner == at_mode): +e_o d_a <phi_mu^{k+q} | v_xc0 | phi_nu^k>
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t off = m * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t km = off + mu;
        const std::size_t at_mu = ao_atom[mu];
        const auto pm_p_c = std::conj(phip[km]);
        const auto gxm_p_c = std::conj(gp[0u * kn + km]);
        const auto gym_p_c = std::conj(gp[1u * kn + km]);
        const auto gzm_p_c = std::conj(gp[2u * kn + km]);

        // (i) Kernel + Becke weight-derivative term for every mode.
        for (std::size_t mode = 0; mode < nmodes; ++mode) {
          const auto dvr = dv_vxc[mode][0];
          const auto dvgx = dv_vxc[mode][1];
          const auto dvgy = dv_vxc[mode][2];
          const auto dvgz = dv_vxc[mode][3];
          const auto dvt = needs_tau ? dv_vxc[mode][4] : std::complex<double>{0.0, 0.0};
          const auto c_phi = dvr * pm_p_c + dvgx * gxm_p_c + dvgy * gym_p_c + dvgz * gzm_p_c;
          auto* vrow = vxc1_skel_kq_out[mode][m].data() + mu * nbf;
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            const std::size_t knu = off + nu;
            const auto gn =
                dvgx * g0[0u * kn + knu] + dvgy * g0[1u * kn + knu] + dvgz * g0[2u * kn + knu];
            auto val = c_phi * phi0[knu] + pm_p_c * gn;
            if (needs_tau && dvt != std::complex<double>{0.0, 0.0}) {
              val += dvt * (gxm_p_c * g0[0u * kn + knu] + gym_p_c * g0[1u * kn + knu] +
                            gzm_p_c * g0[2u * kn + knu]);
            }
            vrow[nu] += val;
          }
        }

        // (ii) Bra derivative (mode on at_mu): (-d_a phi_mu^k)^* against (phi_nu^k, g_nu^k).
        for (int a = 0; a < 3; ++a) {
          const std::size_t mode = 3u * at_mu + static_cast<std::size_t>(a);
          const auto dpm_c = -std::conj(g0[static_cast<std::size_t>(a) * kn + km]);
          const auto dgxm_c = -std::conj(h0[static_cast<std::size_t>(sym2_idx(a, 0)) * kn + km]);
          const auto dgym_c = -std::conj(h0[static_cast<std::size_t>(sym2_idx(a, 1)) * kn + km]);
          const auto dgzm_c = -std::conj(h0[static_cast<std::size_t>(sym2_idx(a, 2)) * kn + km]);
          const auto c_phi = wvr * dpm_c + wvg[0] * dgxm_c + wvg[1] * dgym_c + wvg[2] * dgzm_c;
          auto* vrow = vxc1_skel_kq_out[mode][m].data() + mu * nbf;
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            const std::size_t knu = off + nu;
            const auto gn = wvg[0] * g0[0u * kn + knu] + wvg[1] * g0[1u * kn + knu] +
                            wvg[2] * g0[2u * kn + knu];
            auto val = c_phi * phi0[knu] + dpm_c * gn;
            if (needs_tau && wvt != 0.0) {
              val += wvt * (dgxm_c * g0[0u * kn + knu] + dgym_c * g0[1u * kn + knu] +
                            dgzm_c * g0[2u * kn + knu]);
            }
            vrow[nu] += val;
          }
        }

        // (iii) Ket derivative (mode on at_nu): (phi_mu^{k+q})^* against (-d_a phi_nu^{k+q}).
        const auto c_phi_ket =
            wvr * pm_p_c + wvg[0] * gxm_p_c + wvg[1] * gym_p_c + wvg[2] * gzm_p_c;
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t knu = off + nu;
          const std::size_t at_nu = ao_atom[nu];
          for (int a = 0; a < 3; ++a) {
            const std::size_t mode = 3u * at_nu + static_cast<std::size_t>(a);
            const auto dpn = -gp[static_cast<std::size_t>(a) * kn + knu];
            const auto dgxn = -hp[static_cast<std::size_t>(sym2_idx(a, 0)) * kn + knu];
            const auto dgyn = -hp[static_cast<std::size_t>(sym2_idx(a, 1)) * kn + knu];
            const auto dgzn = -hp[static_cast<std::size_t>(sym2_idx(a, 2)) * kn + knu];
            auto val = c_phi_ket * dpn + pm_p_c * (wvg[0] * dgxn + wvg[1] * dgyn + wvg[2] * dgzn);
            if (needs_tau && wvt != 0.0) {
              val += wvt * (gxm_p_c * dgxn + gym_p_c * dgyn + gzm_p_c * dgzn);
            }
            vxc1_skel_kq_out[mode][m][mu * nbf + nu] += val;
          }
        }

        // (iv) Moving-grid derivative (mode on owner): +e_o * d_a [ (phi_mu^{k+q})^* v_xc0 phi_nu^k
        // ].
        if (has_owner_meta) {
          for (int a = 0; a < 3; ++a) {
            const std::size_t mode = 3u * owner + static_cast<std::size_t>(a);
            const auto dpm_p_c = e_o * std::conj(gp[static_cast<std::size_t>(a) * kn + km]);
            const auto dgxm_p_c =
                e_o * std::conj(hp[static_cast<std::size_t>(sym2_idx(a, 0)) * kn + km]);
            const auto dgym_p_c =
                e_o * std::conj(hp[static_cast<std::size_t>(sym2_idx(a, 1)) * kn + km]);
            const auto dgzm_p_c =
                e_o * std::conj(hp[static_cast<std::size_t>(sym2_idx(a, 2)) * kn + km]);
            const auto c_bra_mv =
                wvr * dpm_p_c + wvg[0] * dgxm_p_c + wvg[1] * dgym_p_c + wvg[2] * dgzm_p_c;
            auto* vrow = vxc1_skel_kq_out[mode][m].data() + mu * nbf;
            for (std::size_t nu = 0; nu < nbf; ++nu) {
              const std::size_t knu = off + nu;
              // Moving bra against unperturbed ket:
              const auto gn0 = wvg[0] * g0[0u * kn + knu] + wvg[1] * g0[1u * kn + knu] +
                               wvg[2] * g0[2u * kn + knu];
              auto val = c_bra_mv * phi0[knu] + dpm_p_c * gn0;
              if (needs_tau && wvt != 0.0) {
                val += wvt * (dgxm_p_c * g0[0u * kn + knu] + dgym_p_c * g0[1u * kn + knu] +
                              dgzm_p_c * g0[2u * kn + knu]);
              }
              // Unperturbed bra against moving ket:
              const auto dpn0 = e_o * g0[static_cast<std::size_t>(a) * kn + knu];
              const auto dgxn0 = e_o * h0[static_cast<std::size_t>(sym2_idx(a, 0)) * kn + knu];
              const auto dgyn0 = e_o * h0[static_cast<std::size_t>(sym2_idx(a, 1)) * kn + knu];
              const auto dgzn0 = e_o * h0[static_cast<std::size_t>(sym2_idx(a, 2)) * kn + knu];
              val += c_phi_ket * dpn0 + pm_p_c * (wvg[0] * dgxn0 + wvg[1] * dgyn0 + wvg[2] * dgzn0);
              if (needs_tau && wvt != 0.0) {
                val += wvt * (gxm_p_c * dgxn0 + gym_p_c * dgyn0 + gzm_p_c * dgzn0);
              }
              vrow[nu] += val;
            }
          }
        }
      }
    }
  }

  // Symmetrize Hermitian Phi^(xc,skel).
  for (std::size_t i = 0; i < nmodes; ++i) {
    phi_xc_skel_q_out[i * nmodes + i] = {phi_xc_skel_q_out[i * nmodes + i].real(), 0.0};
    for (std::size_t j = 0; j < i; ++j) {
      const auto sym =
          0.5 * (phi_xc_skel_q_out[i * nmodes + j] + std::conj(phi_xc_skel_q_out[j * nmodes + i]));
      phi_xc_skel_q_out[i * nmodes + j] = sym;
      phi_xc_skel_q_out[j * nmodes + i] = std::conj(sym);
    }
  }
  return true;
}

}  // namespace detail

}  // namespace generativeqc::dft
