#include "dft/dispersion/periodic_dispersion.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "dft/dispersion/d3_atm.hpp"
#include "dft/dispersion/d3_bj.hpp"
#include "dft/dispersion/d3_zero.hpp"
#include "dft/dispersion/d4_eeq.hpp"
#include "dft/dispersion/d4_reference.hpp"
#include "dft/dispersion/periodic_dispersion_common.hpp"
#include "runtime/web_threads.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::dft::dispersion {
namespace {

using periodic_detail::build_recip_vectors;
using periodic_detail::compute_periodic_ewald_parameters;
using periodic_detail::DispersionMemoryTracker;
using periodic_detail::enumerate_periodic_neighbors;
using periodic_detail::extract_system_arrays;
using periodic_detail::finalize_result;
using periodic_detail::kDefaultPeriodicAtmCutoff;
using periodic_detail::kDefaultPeriodicCnCutoff;
using periodic_detail::kDefaultPeriodicPairCutoff;
using periodic_detail::kPi;
using periodic_detail::kTwoOverSqrtPi;
using periodic_detail::PeriodicRecipVec;
using periodic_detail::release_tracked_vector;
using periodic_detail::tracked_vector_ensure_capacity;

struct PeriodicNeighbor {
  std::size_t atom{};
  std::array<double, 3> vec{};  // r_i - (r_j + T)
  double r2{};
  double r{};
};

// Enumerate all periodic neighbors (j, T) != (i, 0) within `cutoff` of atom `i`.
bool build_periodic_neighbors(const core::PeriodicCell& cell, const std::vector<double>& xyz,
                              std::size_t nat, double cutoff, DispersionMemoryTracker& tracker,
                              std::vector<std::vector<PeriodicNeighbor>>& neighbors,
                              std::uint64_t& tracked_bytes, std::string& error) {
  tracked_bytes = 0u;
  std::uint64_t outer_bytes = 0u;
  if (!tracker.reserve_array(nat, sizeof(std::vector<PeriodicNeighbor>), &outer_bytes)) {
    return false;
  }
  tracked_bytes += outer_bytes;
  neighbors.assign(nat, {});
  return enumerate_periodic_neighbors(
      cell, xyz, nat, cutoff, tracker, [](std::size_t) {},
      [&](std::size_t i, std::size_t j, double dx, double dy, double dz, double r2, double r) {
        auto& list = neighbors[i];
        if (!tracked_vector_ensure_capacity(list, 8u, tracker, tracked_bytes)) return false;
        list.push_back(PeriodicNeighbor{j, {dx, dy, dz}, r2, r});
        return true;
      },
      error);
}

inline void scatter_sym_virial6(const std::array<double, 6>& sym6,
                                std::array<double, 9>& virial) noexcept {
  virial[0] += sym6[0];
  virial[1] += sym6[1];
  virial[3] += sym6[1];
  virial[2] += sym6[2];
  virial[6] += sym6[2];
  virial[4] += sym6[3];
  virial[5] += sym6[4];
  virial[7] += sym6[4];
  virial[8] += sym6[5];
}

// Execute ATM neighbor-row work `process_row(i, p, energy, adj, grad, vir6)` across
// the host thread pool (respecting the workspace memory budget) or serially.
template <typename ProcessRow>
void run_periodic_atm_rows(std::size_t nat,
                           const std::vector<std::vector<PeriodicNeighbor>>& atm_nbrs,
                           const std::vector<std::size_t>& p_offsets, bool need_deriv,
                           bool compute_forces, bool compute_stress,
                           const DispersionMemoryTracker& tracker, ProcessRow&& process_row,
                           double& total_energy, std::vector<double>& adjoints,
                           std::vector<double>& grad, std::array<double, 9>& virial) {
  const std::size_t total_p = p_offsets[nat];
  constexpr std::size_t kAtmChunk = 16u;
  unsigned nthreads = 1u;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t num_chunks = (total_p + kAtmChunk - 1u) / kAtmChunk;
  if (total_p >= 64u) {
    nthreads = runtime::web_threads::worker_count(num_chunks);
    const std::uint64_t per_worker_bytes =
        (need_deriv ? static_cast<std::uint64_t>(nat) * sizeof(double) : 0u) +
        (compute_forces ? static_cast<std::uint64_t>(3u * nat) * sizeof(double) : 0u) + 64u;
    const std::uint64_t max_workers_budget =
        (per_worker_bytes > 0u) ? (tracker.remaining_bytes() / 2u) / per_worker_bytes : nthreads;
    nthreads = static_cast<unsigned>(
        std::min<std::uint64_t>(nthreads, std::max<std::uint64_t>(1u, max_workers_budget)));
  }
#else
  (void)tracker;
#endif

  if (nthreads > 1u) {
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    struct WorkerAccum {
      double energy{0.0};
      std::vector<double> adj;
      std::vector<double> grad;
      std::array<double, 6> vir{};
    };
    std::vector<WorkerAccum> workers(nthreads);
    for (auto& w : workers) {
      if (need_deriv) w.adj.assign(nat, 0.0);
      if (compute_forces) w.grad.assign(3u * nat, 0.0);
    }
    std::atomic<std::size_t> next_p{0u};
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned) {
      auto& w = workers[tid];
      while (true) {
        const std::size_t begin = next_p.fetch_add(kAtmChunk, std::memory_order_relaxed);
        if (begin >= total_p) break;
        const std::size_t end = std::min(begin + kAtmChunk, total_p);
        std::size_t i =
            static_cast<std::size_t>(std::upper_bound(p_offsets.begin(), p_offsets.end(), begin) -
                                     p_offsets.begin()) -
            1u;
        for (std::size_t idx = begin; idx < end; ++idx) {
          while (idx >= p_offsets[i + 1u]) ++i;
          process_row(i, idx - p_offsets[i], w.energy, w.adj, w.grad, w.vir);
        }
      }
    });
    for (const auto& w : workers) {
      total_energy += w.energy;
      if (need_deriv) {
        for (std::size_t a = 0; a < nat; ++a) adjoints[a] += w.adj[a];
        if (compute_forces) {
          for (std::size_t a = 0; a < 3u * nat; ++a) grad[a] += w.grad[a];
        }
        if (compute_stress) scatter_sym_virial6(w.vir, virial);
      }
    }
#endif
  } else {
    std::array<double, 6> local_vir{};
    for (std::size_t i = 0; i < nat; ++i) {
      for (std::size_t p = 0; p < atm_nbrs[i].size(); ++p) {
        process_row(i, p, total_energy, adjoints, grad, local_vir);
      }
    }
    if (need_deriv && compute_stress) scatter_sym_virial6(local_vir, virial);
  }
}

inline void accumulate_pair_deriv(std::size_t i, std::size_t j, const std::array<double, 3>& d,
                                  double scale, std::vector<double>* grad,
                                  std::array<double, 9>* virial) noexcept {
  if (grad) {
    for (int a = 0; a < 3; ++a) {
      (*grad)[3u * i + static_cast<std::size_t>(a)] += scale * d[a];
      (*grad)[3u * j + static_cast<std::size_t>(a)] -= scale * d[a];
    }
  }
  if (virial) {
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        (*virial)[static_cast<std::size_t>(3 * a + b)] += scale * d[a] * d[b];
      }
    }
  }
}

bool evaluate_periodic_d3(const core::PeriodicCell& cell, const std::vector<std::int32_t>& z,
                          const std::vector<double>& xyz, const methods::named_ks::Dispersion& disp,
                          bool compute_forces, bool compute_stress,
                          DispersionMemoryTracker& tracker, PeriodicDispersionResult& out,
                          std::string& error) {
  const std::size_t nat = z.size();
  const bool is_bj = (disp.kind == 1u);
  const auto tables = d3_host_tables();
  for (std::size_t i = 0; i < nat; ++i) {
    if (z[i] < 1 || z[i] > 86) {
      error = "periodic D3 supports elements Z = 1..86";
      return false;
    }
  }

  const double cn_cutoff = (disp.cn_cutoff > 0.0) ? disp.cn_cutoff : kDefaultPeriodicCnCutoff;
  const double pair_cutoff =
      (disp.pair_cutoff > 0.0) ? disp.pair_cutoff : kDefaultPeriodicPairCutoff;
  const double atm_cutoff = (disp.atm_cutoff > 0.0) ? disp.atm_cutoff : kDefaultPeriodicAtmCutoff;
  const double pair_switch = (disp.pair_cutoff > 0.0) ? disp.pair_switch_width : 0.0;
  const double atm_switch = (disp.atm_cutoff > 0.0) ? disp.atm_switch_width : 0.0;
  const double alpha6 = (disp.alp > 0.0) ? disp.alp : 14.0;
  const double alpha8 = alpha6 + 2.0;

  const bool need_deriv = compute_forces || compute_stress;
  // Reserve atom-scale workspace (grad, cn, weights, dweights, adjoints, output forces).
  if (!tracker.reserve_array(
          (need_deriv ? 3u * nat : 0u) + (compute_forces ? 3u * nat : 0u) + 16u * nat,
          sizeof(double))) {
    return false;
  }
  std::vector<double> grad(need_deriv ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  std::vector<double>* grad_ptr = compute_forces ? &grad : nullptr;
  std::array<double, 9>* virial_ptr = compute_stress ? &virial : nullptr;

  std::vector<std::vector<PeriodicNeighbor>> cn_nbrs;
  std::uint64_t cn_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, cn_cutoff, tracker, cn_nbrs, cn_nbrs_bytes,
                                error)) {
    return false;
  }

  std::vector<double> cn(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    for (const auto& nbr : cn_nbrs[i]) {
      const double radius = tables.elements[z[i] - 1].covalent_radius +
                            tables.elements[z[nbr.atom] - 1].covalent_radius;
      const double arg = 16.0 * (radius / nbr.r - 1.0);
      cn[i] += d3_detail::logistic(arg);
    }
  }

  std::vector<double> weights(7u * nat, 0.0);
  std::vector<double> dweights(7u * nat, 0.0);
  if (!d3_detail::prepare_weights(nat, z.data(), cn.data(), tables, weights.data(),
                                  dweights.data())) {
    error = "periodic D3 weight preparation failed";
    return false;
  }

  std::vector<double> adjoints(nat, 0.0);
  double total_energy = 0.0;

  // Optionally precompute symmetric nat x nat D3 C6 and ATM r0 pair tables
  // within a bounded budget (<= 16 MiB and <= half remaining budget) to turn
  // O(nnz_pair + nat * N_nbr^2) 7x7 Gaussian-weight contractions into O(nat^2)
  // table lookups, with an explicit on-the-fly fallback under tight budgets.
  constexpr std::uint64_t kMaxOptionalPairTableBytes = 16u * 1024u * 1024u;
  std::vector<d3_detail::Coefficient> c6_table;
  std::vector<double> r0_atm_table;
  std::uint64_t c6_table_bytes = 0u;
  if (nat > 0u && nat <= 4096u) {
    const std::size_t n2 = nat * nat;
    const std::uint64_t need_bytes =
        static_cast<std::uint64_t>(n2) *
        (sizeof(d3_detail::Coefficient) + (disp.s9 != 0.0 ? sizeof(double) : 0u));
    const std::uint64_t budget_cap =
        std::min(kMaxOptionalPairTableBytes, tracker.remaining_bytes() / 2u);
    if (need_bytes <= budget_cap && tracker.reserve_bytes(need_bytes)) {
      c6_table_bytes = need_bytes;
      c6_table.resize(n2);
      if (disp.s9 != 0.0) r0_atm_table.resize(n2);
      for (std::size_t i = 0; i < nat; ++i) {
        for (std::size_t j = i; j < nat; ++j) {
          const auto cij =
              d3_detail::coefficient(i, j, z.data(), tables, weights.data(), dweights.data());
          c6_table[i * nat + j] = cij;
          if (i != j) {
            c6_table[j * nat + i] = d3_detail::Coefficient{cij.c6, cij.second_cn, cij.first_cn};
          }
          if (!r0_atm_table.empty()) {
            const double r0 =
                kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i], z[j])].vdw_radius;
            r0_atm_table[i * nat + j] = r0;
            r0_atm_table[j * nat + i] = r0;
          }
        }
      }
    }
  }
  const auto lookup_d3_c6 = [&](std::size_t a, std::size_t b) {
    return !c6_table.empty()
               ? c6_table[a * nat + b]
               : d3_detail::coefficient(a, b, z.data(), tables, weights.data(), dweights.data());
  };
  const auto lookup_d3_r0 = [&](std::size_t a, std::size_t b) {
    return !r0_atm_table.empty()
               ? r0_atm_table[a * nat + b]
               : (kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[a], z[b])].vdw_radius);
  };

  // Two-body lattice sum: ordered pairs (i, (j, T)) weighted by 1/2.
  {
    std::vector<std::vector<PeriodicNeighbor>> pair_nbrs;
    std::uint64_t pair_nbrs_bytes = 0u;
    if (!build_periodic_neighbors(cell, xyz, nat, pair_cutoff, tracker, pair_nbrs, pair_nbrs_bytes,
                                  error)) {
      if (c6_table_bytes > 0u) tracker.release(c6_table_bytes);
      return false;
    }

    for (std::size_t i = 0; i < nat; ++i) {
      for (const auto& nbr : pair_nbrs[i]) {
        const std::size_t j = nbr.atom;
        const auto c = lookup_d3_c6(i, j);
        if (!std::isfinite(c.c6) || !std::isfinite(c.first_cn) || !std::isfinite(c.second_cn)) {
          if (c6_table_bytes > 0u) tracker.release(c6_table_bytes);
          error = "periodic D3 encountered non-finite C6 coefficient";
          return false;
        }
        const double rr = 3.0 * tables.elements[z[i] - 1].r4r2 * tables.elements[z[j] - 1].r4r2;
        double phi = 0.0;
        double dphi_over_r = 0.0;
        if (is_bj) {
          const double rd = disp.a1 * std::sqrt(rr) + disp.a2;
          if (!(rr > 0.0) || !(rd > 0.0)) {
            if (c6_table_bytes > 0u) tracker.release(c6_table_bytes);
            error = "periodic D3(BJ) invalid damping parameters";
            return false;
          }
          double pair_val[2];
          ::generativeqc::generated::dispersion::bj_damping(nbr.r2, rr, rd, disp.s6, disp.s8,
                                                            pair_val);
          phi = pair_val[0];
          dphi_over_r = pair_val[1];
        } else {
          const double r0 = tables.pairs[d3_detail::pair_index(z[i], z[j])].vdw_radius;
          if (!(rr > 0.0) || !(r0 > 0.0) || !(disp.rs6 > 0.0) || !(disp.rs8 > 0.0)) {
            if (c6_table_bytes > 0u) tracker.release(c6_table_bytes);
            error = "periodic D3(0) invalid damping parameters";
            return false;
          }
          const auto t6 = d3_zero_detail::damped_inverse_power<6>(nbr.r, disp.rs6 * r0, alpha6);
          const auto t8 = d3_zero_detail::damped_inverse_power<8>(nbr.r, disp.rs8 * r0, alpha8);
          phi = disp.s6 * t6.value + disp.s8 * rr * t8.value;
          dphi_over_r =
              disp.s6 * t6.derivative_over_distance + disp.s8 * rr * t8.derivative_over_distance;
        }

        double dcut = 0.0;
        const double cut = d3_detail::smooth_cutoff(nbr.r, pair_cutoff, pair_switch, dcut);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, dcut, projected);
        double damped[2];
        ::generativeqc::generated::dispersion::product_response(phi, cut, dphi_over_r, projected[0],
                                                                damped);
        const double de = -0.5 * c.c6 * damped[0];
        total_energy += de;
        adjoints[i] += -0.5 * c.first_cn * damped[0];
        adjoints[j] += -0.5 * c.second_cn * damped[0];
        if (need_deriv) {
          accumulate_pair_deriv(i, j, nbr.vec, -0.5 * c.c6 * damped[1], grad_ptr, virial_ptr);
        }
      }
    }
    pair_nbrs.clear();
    pair_nbrs.shrink_to_fit();
    tracker.release(pair_nbrs_bytes);
  }

  // Optional three-body ATM term (s9 > 0).
  if (disp.s9 != 0.0) {
    const bool reuse_cn_for_atm = (cn_cutoff == atm_cutoff);
    std::vector<std::vector<PeriodicNeighbor>> owned_atm_nbrs;
    std::uint64_t atm_nbrs_bytes = 0u;
    if (!reuse_cn_for_atm) {
      if (!build_periodic_neighbors(cell, xyz, nat, atm_cutoff, tracker, owned_atm_nbrs,
                                    atm_nbrs_bytes, error)) {
        if (c6_table_bytes > 0u) tracker.release(c6_table_bytes);
        return false;
      }
    }
    const auto& atm_nbrs = reuse_cn_for_atm ? cn_nbrs : owned_atm_nbrs;
    const double atm_cut2 = atm_cutoff * atm_cutoff;
    constexpr double kOneThird = 1.0 / 3.0;

    // Build a tiny prefix-sum index so dynamic work chunks parallelize smoothly
    // even for small primitive unit cells (e.g. nat = 1..4) with triangular loops.
    std::vector<std::size_t> p_offsets(nat + 1u, 0u);
    for (std::size_t i = 0; i < nat; ++i) {
      p_offsets[i + 1u] = p_offsets[i] + atm_nbrs[i].size();
    }
    const std::size_t total_p = p_offsets[nat];
    std::vector<double> cut_s;
    std::vector<double> cut_ds;
    std::uint64_t cut_cache_bytes = 0u;
    const std::uint64_t need_cut_bytes = 2u * static_cast<std::uint64_t>(total_p) * sizeof(double);
    if (total_p > 0u && need_cut_bytes <= tracker.remaining_bytes() / 2u &&
        tracker.reserve_bytes(need_cut_bytes)) {
      cut_cache_bytes = need_cut_bytes;
      cut_s.resize(total_p);
      cut_ds.resize(total_p);
      for (std::size_t i = 0; i < nat; ++i) {
        const auto& list = atm_nbrs[i];
        const std::size_t base = p_offsets[i];
        for (std::size_t q = 0; q < list.size(); ++q) {
          double ds = 0.0;
          cut_s[base + q] = d3_detail::smooth_cutoff(list[q].r, atm_cutoff, atm_switch, ds);
          cut_ds[base + q] = ds;
        }
      }
    }

    auto process_d3_atm_p = [&](std::size_t i, std::size_t p, double& out_e,
                                std::vector<double>& out_adj, std::vector<double>& out_grad,
                                std::array<double, 6>& out_vir) {
      const auto& list = atm_nbrs[i];
      const std::size_t nlist = list.size();
      const std::size_t base = p_offsets[i];
      const auto& nj = list[p];
      const std::size_t j = nj.atom;
      double dsij = 0.0;
      const double sij = !cut_s.empty()
                             ? (dsij = cut_ds[base + p], cut_s[base + p])
                             : d3_detail::smooth_cutoff(nj.r, atm_cutoff, atm_switch, dsij);
      const auto cij = lookup_d3_c6(i, j);
      if (!(cij.c6 > 0.0)) return;
      const double r0ij = lookup_d3_r0(i, j);

      double local_adj_i = 0.0;
      double local_adj_j = 0.0;
      double sum_s0 = 0.0;
      double gi_x = 0.0, gi_y = 0.0, gi_z = 0.0;
      double gj_x = 0.0, gj_y = 0.0, gj_z = 0.0;

      for (std::size_t q = p + 1u; q < nlist; ++q) {
        const auto& nk = list[q];
        const std::size_t k = nk.atom;
        const double djk_x = nk.vec[0] - nj.vec[0];
        const double djk_y = nk.vec[1] - nj.vec[1];
        const double djk_z = nk.vec[2] - nj.vec[2];
        const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
        if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

        const auto cik = lookup_d3_c6(i, k);
        const auto cjk = lookup_d3_c6(j, k);
        if (!(cik.c6 > 0.0 && cjk.c6 > 0.0)) continue;

        const double rjk = std::sqrt(c2);
        double dsik = 0.0;
        const double sik = !cut_s.empty()
                               ? (dsik = cut_ds[base + q], cut_s[base + q])
                               : d3_detail::smooth_cutoff(nk.r, atm_cutoff, atm_switch, dsik);
        double dsjk = 0.0;
        const double sjk = d3_detail::smooth_cutoff(rjk, atm_cutoff, atm_switch, dsjk);
        const double sw = sij * sik * sjk;
        const double r0 = r0ij * lookup_d3_r0(i, k) * lookup_d3_r0(j, k);

        double atm_val[7]{};
        if (need_deriv) {
          ::generativeqc::generated::dispersion::atm(nj.r2, nk.r2, c2, r0, cij.c6, cik.c6, cjk.c6,
                                                     disp.s9, kD3BjAtmAlpha, atm_val);
        } else {
          ::generativeqc::generated::dispersion::atm<false>(
              nj.r2, nk.r2, c2, r0, cij.c6, cik.c6, cjk.c6, disp.s9, kD3BjAtmAlpha, atm_val);
        }
        out_e += kOneThird * atm_val[0] * sw;

        if (need_deriv) {
          local_adj_i += kOneThird * sw * (atm_val[4] * cij.first_cn + atm_val[5] * cik.first_cn);
          local_adj_j += kOneThird * sw * (atm_val[4] * cij.second_cn + atm_val[6] * cjk.first_cn);
          out_adj[k] += kOneThird * sw * (atm_val[5] * cik.second_cn + atm_val[6] * cjk.second_cn);
          double switched[4];
          ::generativeqc::generated::dispersion::atm_switch(atm_val[0], atm_val[1], atm_val[2],
                                                            atm_val[3], sij, sik, sjk, dsij, dsik,
                                                            dsjk, nj.r, nk.r, rjk, switched);
          const double s0 = kOneThird * switched[1];
          const double s1 = kOneThird * switched[2];
          const double s2 = kOneThird * switched[3];
          sum_s0 += s0;
          if (compute_forces) {
            gi_x += s1 * nk.vec[0];
            gi_y += s1 * nk.vec[1];
            gi_z += s1 * nk.vec[2];
            gj_x += s2 * djk_x;
            gj_y += s2 * djk_y;
            gj_z += s2 * djk_z;
            out_grad[3u * k + 0u] -= s1 * nk.vec[0] + s2 * djk_x;
            out_grad[3u * k + 1u] -= s1 * nk.vec[1] + s2 * djk_y;
            out_grad[3u * k + 2u] -= s1 * nk.vec[2] + s2 * djk_z;
          }
          if (compute_stress) {
            out_vir[0] += s1 * nk.vec[0] * nk.vec[0] + s2 * djk_x * djk_x;
            out_vir[1] += s1 * nk.vec[0] * nk.vec[1] + s2 * djk_x * djk_y;
            out_vir[2] += s1 * nk.vec[0] * nk.vec[2] + s2 * djk_x * djk_z;
            out_vir[3] += s1 * nk.vec[1] * nk.vec[1] + s2 * djk_y * djk_y;
            out_vir[4] += s1 * nk.vec[1] * nk.vec[2] + s2 * djk_y * djk_z;
            out_vir[5] += s1 * nk.vec[2] * nk.vec[2] + s2 * djk_z * djk_z;
          }
        }
      }
      if (need_deriv) {
        out_adj[i] += local_adj_i;
        out_adj[j] += local_adj_j;
        if (compute_forces) {
          out_grad[3u * i + 0u] += gi_x + sum_s0 * nj.vec[0];
          out_grad[3u * i + 1u] += gi_y + sum_s0 * nj.vec[1];
          out_grad[3u * i + 2u] += gi_z + sum_s0 * nj.vec[2];
          out_grad[3u * j + 0u] += gj_x - sum_s0 * nj.vec[0];
          out_grad[3u * j + 1u] += gj_y - sum_s0 * nj.vec[1];
          out_grad[3u * j + 2u] += gj_z - sum_s0 * nj.vec[2];
        }
        if (compute_stress && sum_s0 != 0.0) {
          out_vir[0] += sum_s0 * nj.vec[0] * nj.vec[0];
          out_vir[1] += sum_s0 * nj.vec[0] * nj.vec[1];
          out_vir[2] += sum_s0 * nj.vec[0] * nj.vec[2];
          out_vir[3] += sum_s0 * nj.vec[1] * nj.vec[1];
          out_vir[4] += sum_s0 * nj.vec[1] * nj.vec[2];
          out_vir[5] += sum_s0 * nj.vec[2] * nj.vec[2];
        }
      }
    };

    run_periodic_atm_rows(nat, atm_nbrs, p_offsets, need_deriv, compute_forces, compute_stress,
                          tracker, process_d3_atm_p, total_energy, adjoints, grad, virial);
    if (cut_cache_bytes > 0u) {
      release_tracked_vector(cut_s);
      release_tracked_vector(cut_ds);
      tracker.release(cut_cache_bytes);
    }
    if (!reuse_cn_for_atm) {
      release_tracked_vector(owned_atm_nbrs);
      tracker.release(atm_nbrs_bytes);
    }
  }
  if (c6_table_bytes > 0u) {
    c6_table.clear();
    c6_table.shrink_to_fit();
    r0_atm_table.clear();
    r0_atm_table.shrink_to_fit();
    tracker.release(c6_table_bytes);
  }

  // Backpropagate CN adjoints into forces and virial stress.
  if (need_deriv) {
    for (std::size_t i = 0; i < nat; ++i) {
      if (adjoints[i] == 0.0) continue;
      for (const auto& nbr : cn_nbrs[i]) {
        const double radius = tables.elements[z[i] - 1].covalent_radius +
                              tables.elements[z[nbr.atom] - 1].covalent_radius;
        double coord[2];
        ::generativeqc::generated::dispersion::d3_coordination(nbr.r, radius, coord);
        accumulate_pair_deriv(i, nbr.atom, nbr.vec, adjoints[i] * coord[1], grad_ptr, virial_ptr);
      }
    }
  }

  if (!std::isfinite(total_energy)) {
    error = "periodic D3 produced non-finite energy";
    return false;
  }
  finalize_result(total_energy, cell.volume(), nat, compute_forces, compute_stress, grad, virial,
                  out);
  return true;
}

bool evaluate_periodic_d4_eeq(const core::PeriodicCell& cell, const std::vector<std::int32_t>& z,
                              const std::vector<double>& xyz, double total_charge,
                              const methods::named_ks::Dispersion& disp, bool compute_forces,
                              bool compute_stress, DispersionMemoryTracker& tracker,
                              PeriodicDispersionResult& out, std::string& error) {
  if (disp.composite_profile != 0u) {
    error = "periodic composite D4+gCP profiles are not yet admitted";
    return false;
  }
  const std::size_t nat = z.size();
  const auto eeq_tables = eeq2019_host_tables();
  const auto d4_tables = eeq_d4_host_tables(D4EEQProfile::standard);

  for (std::size_t i = 0; i < nat; ++i) {
    if (z[i] < 1 || z[i] > static_cast<int>(kD4TableElementCount)) {
      error = "periodic D4-EEQ supports elements Z = 1..86";
      return false;
    }
  }

  D4Parameters p{};
  p.reference_model = D4ReferenceModel::eeq;
  p.s6 = disp.s6;
  p.s8 = disp.s8;
  p.s9 = disp.s9;
  p.a1 = disp.a1;
  p.a2 = disp.a2;
  p.cn_cutoff = (disp.cn_cutoff > 0.0) ? disp.cn_cutoff : kDefaultPeriodicCnCutoff;
  p.pair_cutoff = (disp.pair_cutoff > 0.0) ? disp.pair_cutoff : kDefaultPeriodicPairCutoff;
  p.atm_cutoff = (disp.atm_cutoff > 0.0) ? disp.atm_cutoff : kDefaultPeriodicAtmCutoff;
  p.ga = (disp.ga > 0.0) ? disp.ga : 3.0;
  p.gc = (disp.gc > 0.0) ? disp.gc : 2.0;
  const double charge_cn_cutoff =
      (disp.charge_cn_cutoff > 0.0) ? disp.charge_cn_cutoff : kEEQCutoff;

  const bool need_deriv = compute_forces || compute_stress;
  const std::size_t m_sz = nat + 1u;
  if (m_sz > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      m_sz > std::numeric_limits<std::size_t>::max() / m_sz) {
    error = "periodic D4-EEQ matrix dimensions overflowed";
    return false;
  }
  // Reserve atom-scale arrays, dense EEQ matrix (m*m), LU pivots, and output forces.
  if (!tracker.reserve_array((need_deriv ? 3u * nat : 0u) + (compute_forces ? 3u * nat : 0u) +
                                 m_sz * m_sz + (need_deriv ? 3u : 2u) * m_sz + 29u * nat,
                             sizeof(double)) ||
      !tracker.reserve_array(m_sz, sizeof(int))) {
    return false;
  }
  std::vector<double> grad(need_deriv ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  std::vector<double>* grad_ptr = compute_forces ? &grad : nullptr;
  std::array<double, 9>* virial_ptr = compute_stress ? &virial : nullptr;

  // 1. Periodic EEQ2019 charges via 3-D Ewald summation.
  std::vector<std::vector<PeriodicNeighbor>> eeq_cn_nbrs;
  std::uint64_t eeq_cn_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, charge_cn_cutoff, tracker, eeq_cn_nbrs,
                                eeq_cn_nbrs_bytes, error)) {
    return false;
  }

  std::vector<double> eeq_raw_cn(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    for (const auto& nbr : eeq_cn_nbrs[i]) {
      double count = 0.0, dcount = 0.0;
      eeq_detail::eeq_cn_pair(eeq_tables.elements[z[i] - 1], eeq_tables.elements[z[nbr.atom] - 1],
                              nbr.r, count, dcount);
      eeq_raw_cn[i] += count;
    }
  }

  const double vol = cell.volume();
  const auto ewald = compute_periodic_ewald_parameters(
      vol, nat, [&](std::size_t i) { return eeq_tables.charge_elements[z[i] - 1].radius; });
  const double eta_ew = ewald.eta_ew;
  const double inv_4eta2 = ewald.inv_4eta2;
  const double ewald_r_cut = ewald.r_cut;
  const double ewald_g_cut = ewald.g_cut;

  std::vector<std::vector<PeriodicNeighbor>> ewald_nbrs;
  std::uint64_t ewald_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, ewald_r_cut, tracker, ewald_nbrs, ewald_nbrs_bytes,
                                error)) {
    return false;
  }
  std::vector<PeriodicRecipVec> gvecs;
  std::uint64_t gvecs_bytes = 0u;
  if (!build_recip_vectors(cell, ewald_g_cut, tracker, gvecs, gvecs_bytes)) {
    return false;
  }

  const int m = static_cast<int>(m_sz);
  std::vector<double> a_mat(m_sz * m_sz, 0.0);
  std::vector<double> rhs_vec(m_sz, 0.0);
  std::vector<double> rhs_cn_slope(nat, 0.0);
  const double bg_const = ewald.bg_const;

  for (std::size_t i = 0; i < nat; ++i) {
    const auto qpar = eeq_tables.charge_elements[z[i] - 1];
    double rhs_pair[2];
    ::generativeqc::generated::dispersion::eeq_rhs(eeq_raw_cn[i], qpar.chi, qpar.kcnchi, rhs_pair);
    rhs_vec[i] = rhs_pair[0];
    rhs_cn_slope[i] = rhs_pair[1];
    a_mat[i * m + i] = qpar.eta + kSqrtTwoOverPi / qpar.radius - kTwoOverSqrtPi * eta_ew + bg_const;
    a_mat[i * m + nat] = 1.0;
    a_mat[nat * m + i] = 1.0;
    for (std::size_t j = 0; j < nat; ++j) {
      if (i != j) a_mat[i * m + j] = bg_const;
    }
  }
  rhs_vec[nat] = total_charge;

  // Real-space Ewald + Gaussian charge screening contribution to A_{ij}.
  for (std::size_t i = 0; i < nat; ++i) {
    const double ri = eeq_tables.charge_elements[z[i] - 1].radius;
    for (const auto& nbr : ewald_nbrs[i]) {
      const std::size_t j = nbr.atom;
      const double rj = eeq_tables.charge_elements[z[j] - 1].radius;
      const double gamma = 1.0 / std::sqrt(ri * ri + rj * rj);
      // (erf(gamma*r) - erf(eta*r)) / r == (erfc(eta*r) - erfc(gamma*r)) / r.
      const double val = (std::erfc(eta_ew * nbr.r) - std::erfc(gamma * nbr.r)) / nbr.r;
      a_mat[i * m + j] += val;
    }
  }

  // Reciprocal-space Ewald contribution to A_{ij} over canonical half-space (+/-G factor 2).
  const double eight_pi_over_v = 8.0 * kPi / vol;
  std::vector<double> cos_gr(nat), sin_gr(nat);
  if (!gvecs.empty()) {
    constexpr std::uint64_t kTargetRecipTileBytes = 4u * 1024u * 1024u;
    const std::uint64_t per_g_bytes =
        2u * static_cast<std::uint64_t>(m_sz) * static_cast<std::uint64_t>(sizeof(double));
    const std::uint64_t avail_bytes = std::min(tracker.remaining_bytes(), kTargetRecipTileBytes);
    const std::size_t g_tile =
        (per_g_bytes > 0u) ? std::min<std::size_t>(
                                 gvecs.size(), static_cast<std::size_t>(avail_bytes / per_g_bytes))
                           : 0u;
    if (g_tile >= 4u && nat >= 8u) {
      std::uint64_t tile_bytes = 0u;
      if (!tracker.reserve_array(2u * g_tile * m_sz, sizeof(double), &tile_bytes)) return false;
      std::vector<double> c_tile(g_tile * m_sz, 0.0);
      std::vector<double> s_tile(g_tile * m_sz, 0.0);
      for (std::size_t g_off = 0; g_off < gvecs.size(); g_off += g_tile) {
        const std::size_t tile_len = std::min(g_tile, gvecs.size() - g_off);
        for (std::size_t lt = 0; lt < tile_len; ++lt) {
          const auto& gv = gvecs[g_off + lt];
          const double coeff = eight_pi_over_v * std::exp(-gv.g2 * inv_4eta2) / gv.g2;
          const double w = std::sqrt(coeff);
          double* c_row = c_tile.data() + lt * m_sz;
          double* s_row = s_tile.data() + lt * m_sz;
          for (std::size_t i = 0; i < nat; ++i) {
            const double gr =
                gv.gx * xyz[3u * i] + gv.gy * xyz[3u * i + 1u] + gv.gz * xyz[3u * i + 2u];
            c_row[i] = w * std::cos(gr);
            s_row[i] = w * std::sin(gr);
          }
          c_row[nat] = 0.0;
          s_row[nat] = 0.0;
        }
        tensor::cpu_gemm('T', 'N', m_sz, m_sz, tile_len, c_tile.data(), c_tile.data(), a_mat.data(),
                         1.0, 1.0);
        tensor::cpu_gemm('T', 'N', m_sz, m_sz, tile_len, s_tile.data(), s_tile.data(), a_mat.data(),
                         1.0, 1.0);
      }
      c_tile.clear();
      c_tile.shrink_to_fit();
      s_tile.clear();
      s_tile.shrink_to_fit();
      tracker.release(tile_bytes);
    } else {
      for (const auto& gv : gvecs) {
        const double coeff = eight_pi_over_v * std::exp(-gv.g2 * inv_4eta2) / gv.g2;
        for (std::size_t i = 0; i < nat; ++i) {
          const double gr =
              gv.gx * xyz[3u * i] + gv.gy * xyz[3u * i + 1u] + gv.gz * xyz[3u * i + 2u];
          cos_gr[i] = std::cos(gr);
          sin_gr[i] = std::sin(gr);
        }
        for (std::size_t i = 0; i < nat; ++i) {
          const double ci = coeff * cos_gr[i];
          const double si = coeff * sin_gr[i];
          a_mat[i * m + i] += ci * cos_gr[i] + si * sin_gr[i];
          for (std::size_t j = i + 1u; j < nat; ++j) {
            const double v = ci * cos_gr[j] + si * sin_gr[j];
            a_mat[i * m + j] += v;
            a_mat[j * m + i] += v;
          }
        }
      }
    }
  }

  std::vector<int> pivots(m_sz, 0);
  std::vector<double> q_sol = rhs_vec;
  if (!eeq_detail::lu_factor(a_mat.data(), m, pivots.data()) ||
      !eeq_detail::lu_solve(a_mat.data(), m, pivots.data(), q_sol.data())) {
    error = "periodic D4-EEQ linear system failed to solve";
    return false;
  }

  if (!need_deriv) {
    eeq_cn_nbrs.clear();
    eeq_cn_nbrs.shrink_to_fit();
    tracker.release(eeq_cn_nbrs_bytes);
    ewald_nbrs.clear();
    ewald_nbrs.shrink_to_fit();
    tracker.release(ewald_nbrs_bytes);
    gvecs.clear();
    gvecs.shrink_to_fit();
    tracker.release(gvecs_bytes);
  }

  // 2. Periodic D4 coordination numbers & weights.
  std::vector<std::vector<PeriodicNeighbor>> d4_cn_nbrs;
  std::uint64_t d4_cn_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, p.cn_cutoff, tracker, d4_cn_nbrs, d4_cn_nbrs_bytes,
                                error)) {
    return false;
  }

  std::vector<double> d4_cn(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    for (const auto& nbr : d4_cn_nbrs[i]) {
      double cv = 0.0, dc = 0.0;
      d4_detail::cn_pair(static_cast<int>(i), static_cast<int>(nbr.atom), z.data(), d4_tables,
                         nbr.r, cv, dc);
      d4_cn[i] += cv;
    }
  }

  std::vector<double> w(7u * nat, 0.0);
  std::vector<double> wc(7u * nat, 0.0);
  std::vector<double> wq(7u * nat, 0.0);
  d4_detail::weights(static_cast<int>(nat), z.data(), d4_cn.data(), q_sol.data(), p, d4_tables,
                     w.data(), wc.data(), wq.data());

  std::vector<double> cn_adj(nat, 0.0);
  std::vector<double> q_adj(nat, 0.0);
  double total_energy = 0.0;

  // 3. Periodic D4 two-body lattice sum.
  constexpr std::uint64_t kMaxOptionalD4PairTableBytes = 16u * 1024u * 1024u;
  {
    std::vector<d4_detail::Coefficient> pair_c6_table;
    std::uint64_t pair_c6_bytes = 0u;
    if (nat > 0u && nat <= 4096u) {
      const std::size_t n2 = nat * nat;
      const std::uint64_t need_bytes =
          static_cast<std::uint64_t>(n2) * sizeof(d4_detail::Coefficient);
      const std::uint64_t budget_cap =
          std::min(kMaxOptionalD4PairTableBytes, tracker.remaining_bytes() / 2u);
      if (need_bytes <= budget_cap && tracker.reserve_bytes(need_bytes)) {
        pair_c6_bytes = need_bytes;
        pair_c6_table.resize(n2);
        for (std::size_t i = 0; i < nat; ++i) {
          for (std::size_t j = i; j < nat; ++j) {
            const auto cij =
                d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z.data(),
                                       d4_tables, w.data(), wc.data(), wq.data());
            pair_c6_table[i * nat + j] = cij;
            if (i != j) {
              pair_c6_table[j * nat + i] =
                  d4_detail::Coefficient{cij.c6, cij.cj, cij.ci, cij.qj, cij.qi};
            }
          }
        }
      }
    }
    std::vector<std::vector<PeriodicNeighbor>> pair_nbrs;
    std::uint64_t pair_nbrs_bytes = 0u;
    if (!build_periodic_neighbors(cell, xyz, nat, p.pair_cutoff, tracker, pair_nbrs,
                                  pair_nbrs_bytes, error)) {
      if (pair_c6_bytes > 0u) tracker.release(pair_c6_bytes);
      return false;
    }

    for (std::size_t i = 0; i < nat; ++i) {
      for (const auto& nbr : pair_nbrs[i]) {
        const std::size_t j = nbr.atom;
        const auto c =
            !pair_c6_table.empty()
                ? pair_c6_table[i * nat + j]
                : d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z.data(),
                                         d4_tables, w.data(), wc.data(), wq.data());
        const auto damping =
            math::pair_damping(d4_tables.elements[z[i] - 1], d4_tables.elements[z[j] - 1], nbr.r2,
                               p.s6, p.s8, p.a1, p.a2);
        total_energy += -0.5 * c.c6 * damping.value;
        q_adj[i] += -0.5 * c.qi * damping.value;
        q_adj[j] += -0.5 * c.qj * damping.value;
        cn_adj[i] += -0.5 * c.ci * damping.value;
        cn_adj[j] += -0.5 * c.cj * damping.value;
        if (need_deriv) {
          accumulate_pair_deriv(i, j, nbr.vec, -0.5 * c.c6 * damping.derivative, grad_ptr,
                                virial_ptr);
        }
      }
    }
    pair_nbrs.clear();
    pair_nbrs.shrink_to_fit();
    tracker.release(pair_nbrs_bytes);
    if (pair_c6_bytes > 0u) {
      pair_c6_table.clear();
      pair_c6_table.shrink_to_fit();
      tracker.release(pair_c6_bytes);
    }
  }

  // 4. Periodic D4 zero-charge ATM three-body sum (s9 != 0).
  if (p.s9 != 0.0) {
    std::uint64_t atm_weights_bytes = 0u;
    if (!tracker.reserve_array(21u * nat, sizeof(double), &atm_weights_bytes)) return false;
    std::vector<double> w0(7u * nat, 0.0);
    std::vector<double> wc0(7u * nat, 0.0);
    std::vector<double> wq0(7u * nat, 0.0);
    d4_detail::weights(static_cast<int>(nat), z.data(), d4_cn.data(), nullptr, p, d4_tables,
                       w0.data(), wc0.data(), wq0.data());

    const bool reuse_cn_for_atm = (p.cn_cutoff == p.atm_cutoff);
    std::vector<std::vector<PeriodicNeighbor>> owned_atm_nbrs;
    std::uint64_t atm_nbrs_bytes = 0u;
    if (!reuse_cn_for_atm) {
      if (!build_periodic_neighbors(cell, xyz, nat, p.atm_cutoff, tracker, owned_atm_nbrs,
                                    atm_nbrs_bytes, error)) {
        tracker.release(atm_weights_bytes);
        return false;
      }
    }
    const auto& atm_nbrs = reuse_cn_for_atm ? d4_cn_nbrs : owned_atm_nbrs;

    // Optionally precompute symmetric nat x nat zero-charge D4 C6 and radius
    // tables within bounded budget to eliminate O(nat * N_nbr^2) 7x7 contractions.
    std::vector<d4_detail::Coefficient> atm_c6_table;
    std::vector<double> atm_rad_table;
    std::uint64_t atm_table_bytes = 0u;
    if (nat > 0u && nat <= 4096u) {
      const std::size_t n2 = nat * nat;
      const std::uint64_t need_bytes =
          static_cast<std::uint64_t>(n2) * (sizeof(d4_detail::Coefficient) + sizeof(double));
      const std::uint64_t budget_cap =
          std::min(kMaxOptionalD4PairTableBytes, tracker.remaining_bytes() / 2u);
      if (need_bytes <= budget_cap && tracker.reserve_bytes(need_bytes)) {
        atm_table_bytes = need_bytes;
        atm_c6_table.resize(n2);
        atm_rad_table.resize(n2);
        for (std::size_t i = 0; i < nat; ++i) {
          for (std::size_t j = i; j < nat; ++j) {
            const auto cij =
                d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z.data(),
                                       d4_tables, w0.data(), wc0.data(), wq0.data());
            atm_c6_table[i * nat + j] = cij;
            const double rad =
                d4_detail::radius(static_cast<int>(i), static_cast<int>(j), z.data(), d4_tables, p);
            atm_rad_table[i * nat + j] = rad;
            if (i != j) {
              atm_c6_table[j * nat + i] =
                  d4_detail::Coefficient{cij.c6, cij.cj, cij.ci, cij.qj, cij.qi};
              atm_rad_table[j * nat + i] = rad;
            }
          }
        }
      }
    }
    const auto lookup_atm_c6 = [&](std::size_t a, std::size_t b) {
      return !atm_c6_table.empty()
                 ? atm_c6_table[a * nat + b]
                 : d4_detail::coefficient(static_cast<int>(a), static_cast<int>(b), z.data(),
                                          d4_tables, w0.data(), wc0.data(), wq0.data());
    };
    const auto lookup_atm_rad = [&](std::size_t a, std::size_t b) {
      return !atm_rad_table.empty() ? atm_rad_table[a * nat + b]
                                    : d4_detail::radius(static_cast<int>(a), static_cast<int>(b),
                                                        z.data(), d4_tables, p);
    };

    const double atm_cut2 = p.atm_cutoff * p.atm_cutoff;
    constexpr double kOneThird = 1.0 / 3.0;

    std::vector<std::size_t> p_offsets(nat + 1u, 0u);
    for (std::size_t i = 0; i < nat; ++i) {
      p_offsets[i + 1u] = p_offsets[i] + atm_nbrs[i].size();
    }

    auto process_d4_atm_p = [&](std::size_t i, std::size_t ip, double& out_e,
                                std::vector<double>& out_cn_adj, std::vector<double>& out_grad,
                                std::array<double, 6>& out_vir) {
      const auto& list = atm_nbrs[i];
      const std::size_t nlist = list.size();
      const auto& nj = list[ip];
      const std::size_t j = nj.atom;
      const auto cij = lookup_atm_c6(i, j);
      if (!(cij.c6 > 0.0)) return;
      const double rij_rad = lookup_atm_rad(i, j);

      double local_cn_i = 0.0;
      double local_cn_j = 0.0;
      double sum_s0 = 0.0;
      double gi_x = 0.0, gi_y = 0.0, gi_z = 0.0;
      double gj_x = 0.0, gj_y = 0.0, gj_z = 0.0;

      for (std::size_t iq = ip + 1u; iq < nlist; ++iq) {
        const auto& nk = list[iq];
        const std::size_t k = nk.atom;
        const double djk_x = nk.vec[0] - nj.vec[0];
        const double djk_y = nk.vec[1] - nj.vec[1];
        const double djk_z = nk.vec[2] - nj.vec[2];
        const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
        if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

        const auto cik = lookup_atm_c6(i, k);
        const auto cjk = lookup_atm_c6(j, k);
        if (!(cik.c6 > 0.0 && cjk.c6 > 0.0)) continue;
        const double rik_rad = lookup_atm_rad(i, k);
        const double rjk_rad = lookup_atm_rad(j, k);
        const auto atm = math::atm_response(nj.r2, nk.r2, c2, rij_rad, rik_rad, rjk_rad, cij.c6,
                                            cik.c6, cjk.c6, p.s9);
        out_e += kOneThird * atm.energy;
        if (need_deriv) {
          const double s0 = kOneThird * atm.radial[0];
          const double s1 = kOneThird * atm.radial[1];
          const double s2 = kOneThird * atm.radial[2];
          sum_s0 += s0;
          if (compute_forces) {
            gi_x += s1 * nk.vec[0];
            gi_y += s1 * nk.vec[1];
            gi_z += s1 * nk.vec[2];
            gj_x += s2 * djk_x;
            gj_y += s2 * djk_y;
            gj_z += s2 * djk_z;
            out_grad[3u * k + 0u] -= s1 * nk.vec[0] + s2 * djk_x;
            out_grad[3u * k + 1u] -= s1 * nk.vec[1] + s2 * djk_y;
            out_grad[3u * k + 2u] -= s1 * nk.vec[2] + s2 * djk_z;
          }
          if (compute_stress) {
            out_vir[0] += s1 * nk.vec[0] * nk.vec[0] + s2 * djk_x * djk_x;
            out_vir[1] += s1 * nk.vec[0] * nk.vec[1] + s2 * djk_x * djk_y;
            out_vir[2] += s1 * nk.vec[0] * nk.vec[2] + s2 * djk_x * djk_z;
            out_vir[3] += s1 * nk.vec[1] * nk.vec[1] + s2 * djk_y * djk_y;
            out_vir[4] += s1 * nk.vec[1] * nk.vec[2] + s2 * djk_y * djk_z;
            out_vir[5] += s1 * nk.vec[2] * nk.vec[2] + s2 * djk_z * djk_z;
          }
          local_cn_i += kOneThird * (atm.coefficient[0] * cij.ci + atm.coefficient[1] * cik.ci);
          local_cn_j += kOneThird * (atm.coefficient[0] * cij.cj + atm.coefficient[2] * cjk.ci);
          out_cn_adj[k] += kOneThird * (atm.coefficient[1] * cik.cj + atm.coefficient[2] * cjk.cj);
        }
      }
      if (need_deriv) {
        out_cn_adj[i] += local_cn_i;
        out_cn_adj[j] += local_cn_j;
        if (compute_forces) {
          out_grad[3u * i + 0u] += gi_x + sum_s0 * nj.vec[0];
          out_grad[3u * i + 1u] += gi_y + sum_s0 * nj.vec[1];
          out_grad[3u * i + 2u] += gi_z + sum_s0 * nj.vec[2];
          out_grad[3u * j + 0u] += gj_x - sum_s0 * nj.vec[0];
          out_grad[3u * j + 1u] += gj_y - sum_s0 * nj.vec[1];
          out_grad[3u * j + 2u] += gj_z - sum_s0 * nj.vec[2];
        }
        if (compute_stress && sum_s0 != 0.0) {
          out_vir[0] += sum_s0 * nj.vec[0] * nj.vec[0];
          out_vir[1] += sum_s0 * nj.vec[0] * nj.vec[1];
          out_vir[2] += sum_s0 * nj.vec[0] * nj.vec[2];
          out_vir[3] += sum_s0 * nj.vec[1] * nj.vec[1];
          out_vir[4] += sum_s0 * nj.vec[1] * nj.vec[2];
          out_vir[5] += sum_s0 * nj.vec[2] * nj.vec[2];
        }
      }
    };

    run_periodic_atm_rows(nat, atm_nbrs, p_offsets, need_deriv, compute_forces, compute_stress,
                          tracker, process_d4_atm_p, total_energy, cn_adj, grad, virial);
    if (atm_table_bytes > 0u) {
      release_tracked_vector(atm_c6_table);
      release_tracked_vector(atm_rad_table);
      tracker.release(atm_table_bytes);
    }
    if (!reuse_cn_for_atm) {
      release_tracked_vector(owned_atm_nbrs);
      tracker.release(atm_nbrs_bytes);
    }
    tracker.release(atm_weights_bytes);
  }

  // 5. Backpropagate D4 CN adjoints and periodic EEQ charge-response adjoint.
  if (need_deriv) {
    // 5a. D4 CN adjoints.
    for (std::size_t i = 0; i < nat; ++i) {
      if (cn_adj[i] == 0.0) continue;
      for (const auto& nbr : d4_cn_nbrs[i]) {
        double cv = 0.0, dc = 0.0;
        d4_detail::cn_pair(static_cast<int>(i), static_cast<int>(nbr.atom), z.data(), d4_tables,
                           nbr.r, cv, dc);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, dc * cn_adj[i], projected);
        accumulate_pair_deriv(i, nbr.atom, nbr.vec, projected[0], grad_ptr, virial_ptr);
      }
    }

    // 5b. Adjoint EEQ solve: A^T u = [dE/dq; 0] (A is symmetric, reuse LU).
    std::vector<double> u_sol(static_cast<std::size_t>(m), 0.0);
    for (std::size_t i = 0; i < nat; ++i) u_sol[i] = q_adj[i];
    if (!eeq_detail::lu_solve(a_mat.data(), m, pivots.data(), u_sol.data())) {
      error = "periodic D4-EEQ adjoint solve failed";
      return false;
    }

    // +u^T (db/dlambda) via EEQ CN response.
    for (std::size_t i = 0; i < nat; ++i) {
      const double u_slope = u_sol[i] * rhs_cn_slope[i];
      if (u_slope == 0.0) continue;
      for (const auto& nbr : eeq_cn_nbrs[i]) {
        double count = 0.0, dcount = 0.0;
        eeq_detail::eeq_cn_pair(eeq_tables.elements[z[i] - 1], eeq_tables.elements[z[nbr.atom] - 1],
                                nbr.r, count, dcount);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, u_slope * dcount, projected);
        accumulate_pair_deriv(i, nbr.atom, nbr.vec, projected[0], grad_ptr, virial_ptr);
      }
    }

    // -u^T (dA_real/dlambda) q.
    for (std::size_t i = 0; i < nat; ++i) {
      const double ri = eeq_tables.charge_elements[z[i] - 1].radius;
      for (const auto& nbr : ewald_nbrs[i]) {
        const std::size_t j = nbr.atom;
        const double rj = eeq_tables.charge_elements[z[j] - 1].radius;
        const double gamma = 1.0 / std::sqrt(ri * ri + rj * rj);
        const double er = eta_ew * nbr.r;
        const double gr = gamma * nbr.r;
        const double d_eta = -(std::erfc(er) + kTwoOverSqrtPi * er * std::exp(-er * er));
        const double d_gam = -(std::erfc(gr) + kTwoOverSqrtPi * gr * std::exp(-gr * gr));
        const double dA_over_r = (d_eta - d_gam) / (nbr.r2 * nbr.r);
        accumulate_pair_deriv(i, j, nbr.vec, -u_sol[i] * q_sol[j] * dA_over_r, grad_ptr,
                              virial_ptr);
      }
    }

    // -u^T (dA_recip/dlambda) q over canonical half-space (+/-G factor 2).
    for (const auto& gv : gvecs) {
      const double g[3] = {gv.gx, gv.gy, gv.gz};
      const double coeff = eight_pi_over_v * std::exp(-gv.g2 * inv_4eta2) / gv.g2;
      double sq_re = 0.0, sq_im = 0.0, su_re = 0.0, su_im = 0.0;
      for (std::size_t i = 0; i < nat; ++i) {
        const double gr = g[0] * xyz[3u * i] + g[1] * xyz[3u * i + 1u] + g[2] * xyz[3u * i + 2u];
        const double c = std::cos(gr);
        const double s = std::sin(gr);
        cos_gr[i] = c;
        sin_gr[i] = s;
        sq_re += q_sol[i] * c;
        sq_im += q_sol[i] * s;
        su_re += u_sol[i] * c;
        su_im += u_sol[i] * s;
      }
      if (grad_ptr) {
        for (std::size_t k = 0; k < nat; ++k) {
          const double c = cos_gr[k];
          const double s = sin_gr[k];
          const double dphi =
              q_sol[k] * (-su_re * s + su_im * c) + u_sol[k] * (-sq_re * s + sq_im * c);
          const double fac = -coeff * dphi;
          for (int a = 0; a < 3; ++a) {
            (*grad_ptr)[3u * k + static_cast<std::size_t>(a)] += fac * g[a];
          }
        }
      }
      if (virial_ptr) {
        const double e_g = -coeff * (su_re * sq_re + su_im * sq_im);
        const double k_g = 2.0 * (1.0 / gv.g2 + inv_4eta2);
        for (int a = 0; a < 3; ++a) {
          (*virial_ptr)[static_cast<std::size_t>(3 * a + a)] -= e_g;
          for (int b = 0; b < 3; ++b) {
            (*virial_ptr)[static_cast<std::size_t>(3 * a + b)] += e_g * k_g * g[a] * g[b];
          }
        }
      }
    }

    // -u^T (dA_bg/d(eps)) q (vanishes for neutral cells since sum q == 0).
    if (virial_ptr && total_charge != 0.0) {
      double sum_u = 0.0;
      for (std::size_t i = 0; i < nat; ++i) sum_u += u_sol[i];
      const double diag_bg = -(-bg_const) * sum_u * total_charge;
      (*virial_ptr)[0] += diag_bg;
      (*virial_ptr)[4] += diag_bg;
      (*virial_ptr)[8] += diag_bg;
    }
  }

  if (!std::isfinite(total_energy)) {
    error = "periodic D4-EEQ produced non-finite energy";
    return false;
  }
  finalize_result(total_energy, vol, nat, compute_forces, compute_stress, grad, virial, out);
  return true;
}

}  // namespace

bool evaluate_periodic_dispersion(const core::PeriodicCell& cell, const core::System& system,
                                  const methods::named_ks::Dispersion& dispersion,
                                  bool compute_forces, bool compute_stress,
                                  PeriodicDispersionResult& out, std::string& error,
                                  std::uint64_t maximum_bytes, bool* budget_exceeded) {
  if (budget_exceeded != nullptr) *budget_exceeded = false;
  if (dispersion.kind == 0u) {
    out = PeriodicDispersionResult{};
    out.has_forces = compute_forces;
    out.has_stress = compute_stress;
    if (compute_forces) out.forces.assign(3u * system.atoms.size(), 0.0);
    return true;
  }
  DispersionMemoryTracker tracker(maximum_bytes, budget_exceeded, error);
  std::vector<std::int32_t> z;
  std::vector<double> xyz;
  if (!extract_system_arrays(system, tracker, z, xyz)) return false;
  if (dispersion.kind == 1u || dispersion.kind == 2u) {
    return evaluate_periodic_d3(cell, z, xyz, dispersion, compute_forces, compute_stress, tracker,
                                out, error);
  }
  if (dispersion.kind == 3u) {
    return evaluate_periodic_d4_eeq(cell, z, xyz, static_cast<double>(system.charge), dispersion,
                                    compute_forces, compute_stress, tracker, out, error);
  }
  error = "periodic dispersion currently admits only D3(BJ), D3(0), and D4-EEQ";
  return false;
}

}  // namespace generativeqc::dft::dispersion
