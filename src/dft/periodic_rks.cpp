#include "dft/periodic_rks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "molecule/basis.hpp"
#include "scf/reference/linalg.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/diis.hpp"

namespace generativeqc::dft {
namespace {

constexpr double kZeroDistEps = 1.0e-12;
constexpr double kBeckeClusterRadiusBohr = 15.0;
constexpr double kBeckeWeightFloor = 1.0e-15;
constexpr std::size_t kXcTilePoints = 256u;
constexpr std::size_t kMaxPrecomputedAoGridBytes = 128ull * 1024ull * 1024ull;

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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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
      const std::size_t m = extra_owner ? (m_base + 1u) : m_base;
      if (extra_owner) {
        owner_local_idx = m_base;
        dists[m_base] = r_owner;
      }

      std::fill(cell_p.begin(), cell_p.begin() + static_cast<std::ptrdiff_t>(m), 0.0);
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
          cell_p[a] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
          cell_p[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
        }
      }
      if (extra_owner) {
        const double ra = dists[m_base];
        for (std::size_t b = 0; b < m_base; ++b) {
          const auto& imb = cluster.images[b];
          const double dx = owner_shifted[0] - imb.pos[0];
          const double dy = owner_shifted[1] - imb.pos[1];
          const double dz = owner_shifted[2] - imb.pos[2];
          const double rab = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (rab < kZeroDistEps) continue;
          const double mu = std::clamp((ra - dists[b]) / rab, -1.0, 1.0);
          const double aij = cluster.a_adj_atom[owner * nat + imb.atom];
          const double nu = mu + aij * (1.0 - mu * mu);
          const double s_ab = std::clamp(becke_step(nu, iters), 0.0, 1.0);
          cell_p[m_base] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
          cell_p[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
        }
      }

      const double max_log =
          *std::max_element(cell_p.begin(), cell_p.begin() + static_cast<std::ptrdiff_t>(m));
      double p_sum = 0.0;
      for (std::size_t a = 0; a < m; ++a) {
        cell_p[a] = std::exp(cell_p[a] - max_log);
        p_sum += cell_p[a];
      }
      if (!(p_sum > 0.0) || !std::isfinite(p_sum)) continue;
      const double w_becke = cell_p[owner_local_idx] / p_sum;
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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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

          double px[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double py[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double pz[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          for (unsigned k = 1; k <= sh.l; ++k) {
            px[k] = px[k - 1u] * dx;
            py[k] = py[k - 1u] * dy;
            pz[k] = pz[k - 1u] * dz;
          }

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
        // Shared compiler-owned PBE XC evaluator (zero functional duplication).
        const auto val = point::evaluate(true, rho_spin, grad_spin);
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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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

          double px[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double py[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double pz[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          for (unsigned k = 1u; k <= sh.l; ++k) {
            px[k] = px[k - 1u] * dx;
            py[k] = py[k - 1u] * dy;
            pz[k] = pz[k - 1u] * dz;
          }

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
        const auto val = point::evaluate(true, rho_spin, grad_spin);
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

      std::fill(cell_p.begin(), cell_p.begin() + static_cast<std::ptrdiff_t>(m), 0.0);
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
          cell_p[a] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
          cell_p[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
        }
      }
      if (extra_owner) {
        const double ra = dists[m_base];
        for (std::size_t b = 0; b < m_base; ++b) {
          const auto& imb = cluster.images[b];
          const double dx = owner_shifted[0] - imb.pos[0];
          const double dy = owner_shifted[1] - imb.pos[1];
          const double dz = owner_shifted[2] - imb.pos[2];
          const double rab = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (rab < kZeroDistEps) continue;
          const double mu = std::clamp((ra - dists[b]) / rab, -1.0, 1.0);
          const double aij = cluster.a_adj_atom[owner * nat + imb.atom];
          const double nu = mu + aij * (1.0 - mu * mu);
          const double s_ab = std::clamp(becke_step(nu, iters), 0.0, 1.0);
          cell_p[m_base] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
          cell_p[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
        }
      }
      const double max_log =
          *std::max_element(cell_p.begin(), cell_p.begin() + static_cast<std::ptrdiff_t>(m));
      double p_sum = 0.0;
      for (std::size_t a = 0; a < m; ++a) {
        cell_w[a] = std::exp(cell_p[a] - max_log);
        p_sum += cell_w[a];
      }
      if (!(p_sum > 0.0) || !std::isfinite(p_sum)) continue;
      const double inv_p_sum = 1.0 / p_sum;
      for (std::size_t a = 0; a < m; ++a) cell_w[a] *= inv_p_sum;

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

      for (std::size_t a = 0; a < m_base; ++a) {
        const auto& ima = cluster.images[a];
        const double* inv_row = cluster.inv_rab.data() + a * m_base;
        const double* inv2_row = cluster.inv_rab2.data() + a * m_base;
        const double* adj_row = cluster.pair_a_adj.data() + a * m_base;
        const double* vec_row = cluster.rab_vec.data() + 3u * a * m_base;
        for (std::size_t b = 0; b < a; ++b) {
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
  if (orbital_system.multiplicity != 1u || orbital_system.electron_count <= 0 ||
      (orbital_system.electron_count % 2) != 0) {
    error = "periodic PBE RKS requires an even-electron closed-shell singlet cell";
    return false;
  }
  if (!orbital_system.ecp_terms.empty()) {
    error = "periodic PBE RKS does not yet admit effective core potentials";
    return false;
  }
  for (const auto& atom : orbital_system.atoms) {
    if (atom.ecp_core != 0) {
      error = "periodic PBE RKS does not yet admit effective core potentials";
      return false;
    }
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

  integrals::PeriodicOneElectronGamma one_e;
  if (!integrals::build_periodic_one_electron_gamma(cell, normalized_orb, gopt, one_e, error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const std::size_t nocc = static_cast<std::size_t>(normalized_orb.electron_count / 2);

  // 2. Canonical orthogonalization of periodic overlap S.
  std::vector<double> x_mat;
  std::size_t nmo = 0;
  if (!detail::build_periodic_canonical_orthogonalizer(
          one_e.overlap, nbf, options.overlap_lindep_threshold, x_mat, nmo, error)) {
    return false;
  }
  if (nocc > nmo) {
    error = "periodic basis has fewer linearly independent orbitals than occupied pairs";
    return false;
  }

  // 3. Build bounded Gamma-point RS-GDF Coulomb engine.
  integrals::PeriodicRsGdfGamma df;
  if (!integrals::build_periodic_rs_gdf_gamma(cell, normalized_orb, normalized_aux, one_e.overlap,
                                              gopt, df, error)) {
    return false;
  }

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
  std::vector<double> density = density_from_canonical_orbitals(coeff, nbf, nmo, nocc);

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);

  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  double last_de = std::numeric_limits<double>::infinity();
  double last_drms = std::numeric_limits<double>::infinity();
  double last_rrms = std::numeric_limits<double>::infinity();
  bool converged = false;
  unsigned iter = 0;

  std::vector<double> j_mat, vxc_mat, fock(nbf * nbf, 0.0);
  double exc = 0.0;
  double quad_e = 0.0;
  double total_e = 0.0;

  for (iter = 1u; iter <= options.max_iterations; ++iter) {
    if (!df.build_coulomb_j(density, j_mat, error)) return false;
    if (!integrate_periodic_pbe_rks(cell, grid_shells, ao_trans, grid, nbf, ao_cache, density,
                                    options.xc_functional, exc, quad_e, vxc_mat, error)) {
      return false;
    }

    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      fock[i] = hcore[i] + j_mat[i] + vxc_mat[i];
    }

    const double e_kin = trace_product(density, one_e.kinetic);
    const double e_nuc = trace_product(density, one_e.nuclear);
    const double e_j = 0.5 * trace_product(density, j_mat);
    total_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc;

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
    auto next_density = density_from_canonical_orbitals(coeff, nbf, nmo, nocc);
    last_drms = scf::reference::density_rms(next_density, density);
    prev_energy = total_e;
    density = std::move(next_density);
  }

  // Strict final physical verification at the converged density.
  if (!df.build_coulomb_j(density, j_mat, error)) return false;
  if (!integrate_periodic_pbe_rks(cell, grid_shells, ao_trans, grid, nbf, ao_cache, density,
                                  options.xc_functional, exc, quad_e, vxc_mat, error)) {
    return false;
  }
  for (std::size_t i = 0; i < nbf * nbf; ++i) {
    fock[i] = hcore[i] + j_mat[i] + vxc_mat[i];
  }
  const double e_kin = trace_product(density, one_e.kinetic);
  const double e_nuc = trace_product(density, one_e.nuclear);
  const double e_j = 0.5 * trace_product(density, j_mat);
  total_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc;
  const auto final_res = scf::reference::commutator_residual(fock, density, one_e.overlap, nbf);
  last_rrms = scf::reference::residual_rms(final_res);

  if (options.compute_forces || options.compute_stress) {
    solve_canonical_roothaan(fock, x_mat, nbf, nmo, eps, coeff);
    const auto w_mat = energy_weighted_density_from_orbitals(coeff, eps, nbf, nmo, nocc);

    std::vector<double> g_ion, g_1e, g_df, g_xc;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_xc{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_xc = options.compute_forces ? &g_xc : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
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
    if (options.compute_forces) {
      const std::size_t n3 = 3u * normalized_orb.atoms.size();
      result.forces.assign(n3, 0.0);
      for (std::size_t k = 0; k < n3; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_xc[k]) * inv_vol;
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
  result.xc_energy = exc;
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
  result.density = std::move(density);
  result.fock = std::move(fock);
  result.orbital_energies = std::move(eps);
  return true;
}

}  // namespace generativeqc::dft
