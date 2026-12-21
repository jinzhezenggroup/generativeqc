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
#include "dft/xc_point.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "molecule/basis.hpp"
#include "scf/reference/linalg.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/diis.hpp"

namespace generativeqc::dft {
namespace {

constexpr double kZeroDistEps = 1.0e-12;
constexpr double kBeckeClusterCutoffBohr = 12.0;
constexpr double kBeckeWeightFloor = 1.0e-15;
constexpr std::size_t kXcTilePoints = 256u;
constexpr std::size_t kMaxPrecomputedAoGridBytes = 128ull * 1024ull * 1024ull;

/** Precomputed public AO shell metadata for periodic Bloch-sum grid evaluation. */
struct PeriodicGridShell {
  std::size_t ao_begin{};
  std::size_t ao_count{};
  unsigned l{};
  double min_exponent{};
  double cutoff_radius_sq{};
  std::array<double, 3> center{};
  std::vector<core::Primitive> primitives;
  std::vector<molecule::CartesianComponent> cart_components;
  std::vector<double> cart_to_ao;
};

std::vector<PeriodicGridShell> prepare_grid_shells(const core::System& system, double screening,
                                                   std::size_t& total_ao) {
  std::vector<PeriodicGridShell> out;
  out.reserve(system.shells.size());
  total_ao = 0;
  const double log_tol = std::max(1.0, -std::log(std::max(screening, 1.0e-16)) + 4.0);
  for (const core::Shell& shell : system.shells) {
    PeriodicGridShell info;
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

inline std::array<double, 3> min_image_displacement(const core::PeriodicCell& cell,
                                                    const std::array<double, 3>& first,
                                                    const std::array<double, 3>& second) noexcept {
  return cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(first, second));
}

inline std::array<double, 3> wrap_into_cell(const core::PeriodicCell& cell,
                                            const std::array<double, 3>& pos) noexcept {
  const auto f = cell.cartesian_to_fractional(pos);
  return cell.fractional_to_cartesian(
      {f[0] - std::floor(f[0]), f[1] - std::floor(f[1]), f[2] - std::floor(f[2])});
}

inline double becke_step(double mu, unsigned iterations) noexcept {
  double x = std::clamp(mu, -1.0, 1.0);
  for (unsigned it = 0; it < iterations; ++it) {
    x = 0.5 * x * (3.0 - x * x);
  }
  return 0.5 * (1.0 - x);
}

struct PeriodicUnitCellGrid {
  /** Wrapped Cartesian coordinates in unit cell [3 * npoint]. */
  std::vector<double> points;
  /** Quadrature weights w_g [npoint]. */
  std::vector<double> weights;

  [[nodiscard]] std::size_t size() const noexcept { return weights.size(); }
};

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

  // Wrap atomic centers into the fundamental unit cell for uniform neighbor search.
  std::vector<std::array<double, 3>> wrapped_atoms(nat);
  for (std::size_t i = 0; i < nat; ++i) {
    wrapped_atoms[i] = wrap_into_cell(cell, system.atoms[i].position);
  }

  // Precompute pairwise Bragg-Slater radius adjustments a_ij.
  std::vector<double> a_adj(nat * nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    const unsigned zi = static_cast<unsigned>(system.atoms[i].atomic_number);
    for (std::size_t j = 0; j < nat; ++j) {
      if (i == j) continue;
      const unsigned zj = static_cast<unsigned>(system.atoms[j].atomic_number);
      a_adj[i * nat + j] = grid_radius_adjustment(spec, zi, zj);
    }
  }

  // Enumerate direct translations covering the Becke partition cluster around
  // the unit cell. Use a full-cell (1.0) fractional margin because wrapped
  // atoms and wrapped quadrature points both span [0, 1) and can differ by
  // almost one lattice vector across opposite faces of large cells.
  std::array<std::int32_t, 3> bounds{};
  if (!cell.direct_search_bounds(kBeckeClusterCutoffBohr, 1.0, bounds, error)) return false;

  struct ClusterImage {
    std::size_t atom{};
    std::array<double, 3> pos{};
  };
  std::vector<ClusterImage> all_images;
  for (int nx = -bounds[0]; nx <= bounds[0]; ++nx) {
    for (int ny = -bounds[1]; ny <= bounds[1]; ++ny) {
      for (int nz = -bounds[2]; nz <= bounds[2]; ++nz) {
        const auto t = cell.fractional_to_cartesian(
            {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
        for (std::size_t j = 0; j < nat; ++j) {
          all_images.push_back({j,
                                {wrapped_atoms[j][0] + t[0], wrapped_atoms[j][1] + t[1],
                                 wrapped_atoms[j][2] + t[2]}});
        }
      }
    }
  }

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

  auto worker = [&](unsigned tid) {
    const std::size_t n = raw_points.size();
    const std::size_t begin = (n * tid) / nthreads;
    const std::size_t end = (n * (tid + 1u)) / nthreads;
    auto& out_pts = tls_points[tid];
    auto& out_wts = tls_weights[tid];
    out_pts.reserve(3u * (end - begin));
    out_wts.reserve(end - begin);

    std::vector<ClusterImage> local_imgs;
    std::vector<double> dists;
    std::vector<double> cell_p;

    for (std::size_t idx = begin; idx < end; ++idx) {
      const std::size_t owner = raw_points[idx].owner;
      const auto& pt = raw_points[idx].pt;
      const auto& owner_pos = wrapped_atoms[owner];
      const double rx = owner_pos[0] + pt[0];
      const double ry = owner_pos[1] + pt[1];
      const double rz = owner_pos[2] + pt[2];
      const double r_owner = std::sqrt(pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]);

      // Shift r into the unit cell by integer lattice translation T_shift;
      // the owner image shifts by the exact same -T_shift.
      const auto frac = cell.cartesian_to_fractional({rx, ry, rz});
      const double sx = std::floor(frac[0]);
      const double sy = std::floor(frac[1]);
      const double sz = std::floor(frac[2]);
      const auto shift_cart = cell.fractional_to_cartesian({sx, sy, sz});
      const std::array<double, 3> r_wrapped{rx - shift_cart[0], ry - shift_cart[1],
                                            rz - shift_cart[2]};
      const std::array<double, 3> owner_shifted{
          owner_pos[0] - shift_cart[0], owner_pos[1] - shift_cart[1], owner_pos[2] - shift_cart[2]};

      local_imgs.clear();
      dists.clear();
      std::size_t owner_local_idx = std::numeric_limits<std::size_t>::max();
      double min_dist = r_owner;

      for (const auto& im : all_images) {
        const double dx = r_wrapped[0] - im.pos[0];
        const double dy = r_wrapped[1] - im.pos[1];
        const double dz = r_wrapped[2] - im.pos[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_dist * min_dist) min_dist = std::sqrt(d2);
      }

      if (r_owner > min_dist + kBeckeClusterCutoffBohr) continue;
      const double local_cut = min_dist + 8.0;
      const double local_cut_sq = local_cut * local_cut;

      for (const auto& im : all_images) {
        const double dx = r_wrapped[0] - im.pos[0];
        const double dy = r_wrapped[1] - im.pos[1];
        const double dz = r_wrapped[2] - im.pos[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > local_cut_sq) continue;
        const double d = std::sqrt(d2);
        if (im.atom == owner) {
          const double odx = im.pos[0] - owner_shifted[0];
          const double ody = im.pos[1] - owner_shifted[1];
          const double odz = im.pos[2] - owner_shifted[2];
          if (odx * odx + ody * ody + odz * odz < 1.0e-18) {
            owner_local_idx = local_imgs.size();
          }
        }
        local_imgs.push_back(im);
        dists.push_back(d);
      }
      if (owner_local_idx == std::numeric_limits<std::size_t>::max()) {
        owner_local_idx = local_imgs.size();
        local_imgs.push_back({owner, owner_shifted});
        dists.push_back(r_owner);
      }

      const std::size_t m = local_imgs.size();
      cell_p.assign(m, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        const auto& ima = local_imgs[a];
        const double ra = dists[a];
        for (std::size_t b = 0; b < a; ++b) {
          const auto& imb = local_imgs[b];
          const double dx = ima.pos[0] - imb.pos[0];
          const double dy = ima.pos[1] - imb.pos[1];
          const double dz = ima.pos[2] - imb.pos[2];
          const double rab = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (rab < kZeroDistEps) continue;
          const double mu = std::clamp((ra - dists[b]) / rab, -1.0, 1.0);
          const double aij = a_adj[ima.atom * nat + imb.atom];
          const double nu = mu + aij * (1.0 - mu * mu);
          const double s_ab = std::clamp(becke_step(nu, iters), 0.0, 1.0);
          cell_p[a] += (s_ab > 0.0) ? std::log(s_ab) : -1.0e300;
          cell_p[b] += (s_ab < 1.0) ? std::log1p(-s_ab) : -1.0e300;
        }
      }

      const double max_log = *std::max_element(cell_p.begin(), cell_p.end());
      double p_sum = 0.0;
      for (double& v : cell_p) {
        v = std::exp(v - max_log);
        p_sum += v;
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
  std::size_t total_kept = 0;
  for (const auto& wv : tls_weights) total_kept += wv.size();
  grid.points.reserve(3u * total_kept);
  grid.weights.reserve(total_kept);
  for (unsigned tid = 0; tid < nthreads; ++tid) {
    grid.points.insert(grid.points.end(), tls_points[tid].begin(), tls_points[tid].end());
    grid.weights.insert(grid.weights.end(), tls_weights[tid].begin(), tls_weights[tid].end());
  }

  if (grid.size() == 0u) {
    error = "periodic Becke grid generated zero quadrature points";
    return false;
  }
  return true;
}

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

/** Integrate periodic PBE XC energy and matrix V_xc over periodic AO values/gradients
 * using the shared compiler-owned point::evaluate PBE Graph. */
bool integrate_periodic_pbe_rks(
    const core::PeriodicCell& cell, const std::vector<PeriodicGridShell>& shells,
    const std::vector<core::LatticeTranslation>& ao_trans, const PeriodicUnitCellGrid& grid,
    std::size_t nbf, const PeriodicAoGridCache& ao_cache, const std::vector<double>& density,
    double& exc_out, double& electrons_out, std::vector<double>& vxc_out, std::string& error) {
  exc_out = 0.0;
  electrons_out = 0.0;
  vxc_out.assign(nbf * nbf, 0.0);

  std::vector<double> phi, dphix, dphiy, dphiz;
  std::vector<double> d_phi(kXcTilePoints * nbf, 0.0);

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

    // Contract X[g, mu] = sum_nu D[mu, nu] * phi[g, nu].
    for (std::size_t g = 0; g < count; ++g) {
      const double* pg = tile_phi + g * nbf;
      double* xg = d_phi.data() + g * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double* drow = density.data() + mu * nbf;
        double acc = 0.0;
        for (std::size_t nu = 0; nu < nbf; ++nu) acc += drow[nu] * pg[nu];
        xg[mu] = acc;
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
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double xm = xg[mu];
        rho += xm * pg[mu];
        grx += xm * gx[mu];
        gry += xm * gy[mu];
        grz += xm * gz[mu];
      }
      grx *= 2.0;
      gry *= 2.0;
      grz *= 2.0;

      // Guard tiny numerical negative density residue from finite precision.
      if (rho < 0.0 && rho > -1.0e-12) {
        rho = 0.0;
        grx = gry = grz = 0.0;
      }
      if (rho < 0.0 || !std::isfinite(rho)) {
        error = "periodic PBE quadrature encountered negative or non-finite density";
        return false;
      }
      electrons_out += wg * rho;
      if (rho == 0.0) continue;

      const double rho_spin[2]{0.5 * rho, 0.5 * rho};
      const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                   {0.5 * grx, 0.5 * gry, 0.5 * grz}};
      // Shared compiler-owned PBE XC evaluator (zero functional duplication).
      const auto val = point::evaluate(true, rho_spin, grad_spin);
      if (!val.valid) {
        error = "shared PBE XC point evaluator rejected periodic density feature";
        return false;
      }
      exc_out += wg * val.energy;

      const double v_r = wg * val.rho[0];
      const double v_gx = wg * val.gradient[0][0];
      const double v_gy = wg * val.gradient[0][1];
      const double v_gz = wg * val.gradient[0][2];

      // Symmetric Vxc accumulation: v_r * phi_mu * phi_nu + v_g . (phi_mu grad_nu + grad_mu
      // phi_nu).
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double pm = pg[mu];
        const double gm = v_gx * gx[mu] + v_gy * gy[mu] + v_gz * gz[mu];
        const double c_phi = v_r * pm + gm;
        double* vrow = vxc_out.data() + mu * nbf;
        for (std::size_t nu = 0; nu <= mu; ++nu) {
          const double gn = v_gx * gx[nu] + v_gy * gy[nu] + v_gz * gz[nu];
          vrow[nu] += c_phi * pg[nu] + pm * gn;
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

/** Build canonical Lowdin orthogonalizer X [nbf x nmo] keeping overlap
 * eigenvalues > lindep_threshold. */
bool build_canonical_orthogonalizer(const std::vector<double>& overlap, std::size_t nbf,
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
  if (!build_canonical_orthogonalizer(one_e.overlap, nbf, options.overlap_lindep_threshold, x_mat,
                                      nmo, error)) {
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
  if (!build_periodic_becke_grid(cell, normalized_orb, options.grid_spec, options.grid_level, grid,
                                 error)) {
    return false;
  }

  std::size_t grid_nbf = 0;
  const auto grid_shells =
      prepare_grid_shells(normalized_orb, options.screening_tolerance, grid_nbf);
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
    if (!integrate_periodic_pbe_rks(cell, grid_shells, ao_trans, grid, nbf, ao_cache, density, exc,
                                    quad_e, vxc_mat, error)) {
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
  if (!integrate_periodic_pbe_rks(cell, grid_shells, ao_trans, grid, nbf, ao_cache, density, exc,
                                  quad_e, vxc_mat, error)) {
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
