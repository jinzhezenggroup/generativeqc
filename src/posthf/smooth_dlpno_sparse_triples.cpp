#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_sparse_internal.hpp"

namespace generativeqc::local_cc::sparse_detail {
namespace {

using namespace detail;
using Clock = SparseClock;

/** Apply 3-leg symmetric matrix M [r, r] to a 3D tensor X [r, r, r]:
 *    Y[a, b, c] = sum_{p, q, s} M[a, p] M[b, q] M[c, s] X[p, q, s].
 */
void apply_3leg_matrix(const std::vector<double>& m_mat, const std::vector<double>& src,
                       std::vector<double>& dst, std::size_t r, const tensor::CpuLinalgPlan& plan,
                       std::size_t& flops_acc) {
  const std::size_t rr = r * r;
  std::vector<double> tmp1(rr * r, 0.0);
  std::vector<double> tmp2(rr * r, 0.0);
  // Leg 0: tmp1[a, q, s] = sum_p M[a, p] * src[p, q, s]
  tensor::cpu_gemm('N', 'N', r, rr, r, m_mat.data(), src.data(), tmp1.data(), 1.0, 0.0, plan);
  // Leg 1: for each a, tmp2[a, b, s] = sum_q M[b, q] * tmp1[a, q, s]
  for (std::size_t a = 0; a < r; ++a) {
    tensor::cpu_gemm('N', 'N', r, r, r, m_mat.data(), tmp1.data() + a * rr, tmp2.data() + a * rr,
                     1.0, 0.0, plan);
  }
  // Leg 2: dst[a, b, c] = sum_s tmp2[a, b, s] * M[c, s] = tmp2 * M^T
  dst.assign(rr * r, 0.0);
  tensor::cpu_gemm('N', 'T', rr, r, r, tmp2.data(), m_mat.data(), dst.data(), 1.0, 0.0, plan);
  flops_acc += 6 * rr * rr;
}

/** Apply 3-leg rectangular basis transformation S [r_out, r_in] to src [r_in, r_in, r_in],
 *  accumulating alpha * Y into dst [r_out, r_out, r_out] with optional axis permutation perm:
 *    src_perm[p, q, s] = src[idx_by_perm(p, q, s)] where perm maps output axis -> input axis.
 */
void add_transformed_t3(const std::vector<double>& s_mat, std::size_t r_out, std::size_t r_in,
                        const std::vector<double>& src, const int perm[3], double alpha,
                        std::vector<double>& dst, const tensor::CpuLinalgPlan& plan,
                        std::size_t& flops_acc) {
  if (r_out == 0 || r_in == 0 || std::abs(alpha) <= 1.0e-16) return;
  const std::size_t r_in2 = r_in * r_in;
  const std::size_t r_out2 = r_out * r_out;

  // Permute source axes first so perm[0..2] aligns with target (a, b, c).
  const double* src_ptr = src.data();
  std::vector<double> src_perm;
  if (!(perm[0] == 0 && perm[1] == 1 && perm[2] == 2)) {
    src_perm.assign(r_in2 * r_in, 0.0);
    std::size_t idx_in[3];
    for (std::size_t a = 0; a < r_in; ++a) {
      for (std::size_t b = 0; b < r_in; ++b) {
        for (std::size_t c = 0; c < r_in; ++c) {
          idx_in[perm[0]] = a;
          idx_in[perm[1]] = b;
          idx_in[perm[2]] = c;
          src_perm[(a * r_in + b) * r_in + c] =
              src[(idx_in[0] * r_in + idx_in[1]) * r_in + idx_in[2]];
        }
      }
    }
    src_ptr = src_perm.data();
  }

  // Leg 0: tmp1 [r_out, r_in, r_in] = S * src_perm
  std::vector<double> tmp1(r_out * r_in2, 0.0);
  tensor::cpu_gemm('N', 'N', r_out, r_in2, r_in, s_mat.data(), src_ptr, tmp1.data(), 1.0, 0.0,
                   plan);
  // Leg 1: for each a in [0, r_out): tmp2[a] [r_out, r_in] = S * tmp1[a]
  std::vector<double> tmp2(r_out2 * r_in, 0.0);
  for (std::size_t a = 0; a < r_out; ++a) {
    tensor::cpu_gemm('N', 'N', r_out, r_in, r_in, s_mat.data(), tmp1.data() + a * r_in2,
                     tmp2.data() + a * r_out * r_in, 1.0, 0.0, plan);
  }
  // Leg 2: dst [r_out*r_out, r_out] += alpha * tmp2 * S^T
  tensor::cpu_gemm('N', 'T', r_out2, r_out, r_in, tmp2.data(), s_mat.data(), dst.data(), alpha, 1.0,
                   plan);
  flops_acc += 2 * (r_out * r_in2 * r_in + r_out2 * r_in2 + r_out2 * r_out * r_in);
}

/** Closed-shell spin-adapted (T) energy contribution for one triple in any orthonormal TNO basis:
 *    E = (1/3) sum_{a,b,c} (4 T_abc - 2(T_acb + T_bac + T_cba) + T_bca + T_cab) V_abc.
 */
double spin_adapted_triple_energy(const std::vector<double>& t3, const std::vector<double>& v3,
                                  std::size_t r) noexcept {
  double acc = 0.0;
  for (std::size_t a = 0; a < r; ++a) {
    for (std::size_t b = 0; b < r; ++b) {
      const double* v_ab = v3.data() + (a * r + b) * r;
      for (std::size_t c = 0; c < r; ++c) {
        const double t_abc = t3[(a * r + b) * r + c];
        const double t_acb = t3[(a * r + c) * r + b];
        const double t_bac = t3[(b * r + a) * r + c];
        const double t_cba = t3[(c * r + b) * r + a];
        const double t_bca = t3[(b * r + c) * r + a];
        const double t_cab = t3[(c * r + a) * r + b];
        const double z = 4.0 * t_abc - 2.0 * (t_acb + t_bac + t_cba) + (t_bca + t_cab);
        acc += z * v_ab[c];
      }
    }
  }
  return acc / 3.0;
}

}  // namespace

void run_sparse_dlpno_triples_stage(SparseTriplesStageContext& ctx) {
  const auto& options = ctx.options;
  const auto& plan = ctx.plan;
  const auto& ref = ctx.ref;
  const std::size_t nbf = ctx.nbf;
  const std::size_t n_occ = ctx.n_occ;
  const std::size_t n_vir = ctx.n_vir;
  const std::size_t n_mo = ctx.n_mo;
  const std::size_t naux = ctx.naux;
  const std::size_t n_atoms = ctx.n_atoms;
  const std::size_t oo = ctx.oo;
  const std::size_t vv = ctx.vv;
  const auto& c_vir = ctx.c_vir;
  const auto& eps_vir = ctx.eps_vir;
  const auto& f_loc = ctx.f_loc;
  const auto& d_atom = ctx.d_atom;
  const auto& aux_atoms = ctx.aux_atoms;
  const auto& w_fit_atom = ctx.w_fit_atom;
  const auto& retained_sub = ctx.retained_sub;
  const auto& pairs = ctx.pairs;
  const std::size_t n_pairs = pairs.size();
  const auto& pair_lookup = ctx.pair_lookup;
  const auto& cc_pair_lookup = ctx.cc_pair_lookup;
  const auto& cc_neighbors = ctx.cc_neighbors;
  const bool need_global_b_mo = ctx.need_global_b_mo;
  const bool use_cc_lfit = ctx.use_cc_lfit;
  const auto& b_oo = ctx.b_oo;
  const auto& b_vv = ctx.b_vv;
  const auto& b_ov_by_occ = ctx.b_ov_by_occ;
  const auto& t1 = ctx.t1;
  auto& local_3c = ctx.local_3c;
  const auto& local_cc_ctx = ctx.local_cc_ctx;
  auto& base_df_bytes = ctx.base_df_bytes;
  const std::size_t pno_state_bytes = ctx.pno_state_bytes;
  const std::size_t bvv_pno_bytes = ctx.bvv_pno_bytes;
  const std::size_t diag_retained_bytes = ctx.diag_retained_bytes;
  const std::size_t persistent_force_bytes = ctx.persistent_force_bytes;
  const std::size_t ref_live_bytes = ctx.ref_live_bytes;
  const std::size_t global_setup_bytes = ctx.global_setup_bytes;
  auto& triples = ctx.triples;
  auto& triple_lookup = ctx.triple_lookup;
  auto& use_trip_lfit = ctx.use_trip_lfit;
  auto& c_pno_ao_t = ctx.c_pno_ao_t;
  auto& ao_pno_t = ctx.ao_pno_t;
  auto& result = ctx.result;
  auto& stats = result.stats;
  auto& timing = result.timing;
#if GENERATIVEQC_HAS_CUDA
  SparseCudaContext* ccsd_cuda_ctx = ctx.ccsd_cuda_ctx;
  SparseCudaTelemetry& fwd_cuda_tel = *ctx.fwd_cuda_tel;
#endif
  (void)oo;
  (void)vv;
  (void)ref_live_bytes;
  (void)global_setup_bytes;

  auto pair_cc_weight = [&](const SparsePair& sp) noexcept -> double {
    return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
  };
  auto build_coupled_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
    const std::size_t r = sp.r_pno;
    out.assign(r * r, 0.0);
    const double w_p = pair_cc_weight(sp);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = w_p * sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
        }
      }
    } else {
      for (std::size_t idx = 0; idx < r * r; ++idx) out[idx] = w_p * sp.t2_pno[idx];
    }
  };

  if (options.triples_model != SmoothTriplesModel::None) {
    const auto t_trip_start = Clock::now();

    // 5.1: Enumerate active unique triples (i <= j <= k) without O^3 full enumeration when
    //      triple screening is enabled.

    auto consider_triple = [&](std::size_t i, std::size_t j, std::size_t k) {
      ++stats.candidate_unique_triples;
      double s_ijk = 0.0;
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        s_ijk +=
            d_atom[i * n_atoms + atom] * d_atom[j * n_atoms + atom] * d_atom[k * n_atoms + atom];
      }
      const double w_ijk =
          options.enable_triple_screening
              ? (options.hard_spatial_domain
                     ? (s_ijk >= options.triple_hi ? 1.0 : 0.0)
                     : quintic_smoothstep(s_ijk, options.triple_lo, options.triple_hi))
              : 1.0;
      if (w_ijk <= 0.0) return;

      // Smooth C2 connected-subgraph topology weight: probabilistic OR of the 3 spanning stars
      // centered at i, j, k so dropping a triple when its last bridging pair leaves cc_neighbors
      // is strictly C2-continuous (equals 1.0 whenever any two pairs have unit strong weight).
      double w_topo = 1.0;
      if (options.enable_triple_screening && options.mode != SmoothPnoMode::FullCanonical) {
        auto pair_w = [&](std::size_t a, std::size_t b) -> double {
          const std::size_t pid = cc_pair_lookup[a * n_occ + b];
          return (pid != kInvalidPair && pairs[pid].r_pno > 0) ? pair_cc_weight(pairs[pid]) : 0.0;
        };
        const double wij = pair_w(i, j);
        const double wik = pair_w(i, k);
        const double wjk = pair_w(j, k);
        const double s_i = wij * wik;
        const double s_j = wij * wjk;
        const double s_k = wik * wjk;
        w_topo = 1.0 - (1.0 - s_i) * (1.0 - s_j) * (1.0 - s_k);
        if (w_topo <= 0.0) return;
      }

      SparseTriple tr{};
      tr.i = i;
      tr.j = j;
      tr.k = k;
      tr.s_ijk = s_ijk;
      tr.w_ijk = w_ijk;
      tr.w_topo = w_topo;
      tr.w_trip = w_ijk * w_topo;
      if (i == j && j == k) {
        tr.mult = 1.0;
      } else if (i == j || j == k) {
        tr.mult = 3.0;
      } else {
        tr.mult = 6.0;
      }
      triple_lookup[{i, j, k}] = triples.size();
      triples.push_back(std::move(tr));
    };

    if (!options.enable_triple_screening) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = i; j < n_occ; ++j) {
          for (std::size_t k = j; k < n_occ; ++k) {
            consider_triple(i, j, k);
          }
        }
      }
    } else {
      // Index-order-invariant connected-subgraph enumeration:
      // A triple {a, b, c} is admitted iff some center orbital in {a, b, c} is a strong-pair
      // neighbor of both remaining orbitals (so the induced strong-pair subgraph is connected).
      // Enumerating over every center orbital and unordered neighbor pair (u, v) visits every
      // qualifying triple in O(sum_c deg(c)^2) = O(N) time, independent of orbital index order.
      std::set<std::tuple<std::size_t, std::size_t, std::size_t>> seen_triples;
      for (std::size_t center = 0; center < n_occ; ++center) {
        const auto& nbrs = cc_neighbors[center];
        const std::size_t deg = nbrs.size();
        for (std::size_t a_idx = 0; a_idx < deg; ++a_idx) {
          const std::size_t u = nbrs[a_idx];
          for (std::size_t b_idx = a_idx; b_idx < deg; ++b_idx) {
            const std::size_t v = nbrs[b_idx];
            std::size_t tri[3] = {center, u, v};
            std::sort(tri, tri + 3);
            if (seen_triples.emplace(tri[0], tri[1], tri[2]).second) {
              consider_triple(tri[0], tri[1], tri[2]);
            }
          }
        }
      }
    }

    const std::size_t n_triples = triples.size();
    stats.active_unique_triples = n_triples;

    // 5.2: Preflight worst-case TNO basis + Gram/eigensolver workspace BEFORE allocating TNO
    //      bases for all enumerated triples, then build compressed semicanonical Q_t [V, r_t].
    if (options.host_memory_budget_bytes > 0 && n_triples > 0) {
      std::size_t worst_tno_basis_bytes = 0;
      std::size_t max_gram_ws_bytes = 0;
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        const auto& tr = triples[tid];
        if (!options.enable_tno_filter || options.mode == SmoothPnoMode::FullCanonical) {
          worst_tno_basis_bytes =
              checked_add_size(worst_tno_basis_bytes,
                               checked_mul_size(vv, sizeof(double), "TNO canonical basis bytes"),
                               "TNO worst-case basis bytes");
        } else {
          const std::size_t pids[3] = {pair_lookup[tr.i * n_occ + tr.j],
                                       pair_lookup[tr.i * n_occ + tr.k],
                                       pair_lookup[tr.j * n_occ + tr.k]};
          std::size_t r_sum = 0;
          for (std::size_t pid : pids) {
            if (pid != kInvalidPair) r_sum += pairs[pid].r_pno;
          }
          const std::size_t rt_max = std::min(r_sum, n_vir);
          worst_tno_basis_bytes =
              checked_add_size(worst_tno_basis_bytes,
                               checked_mul_size(n_vir * rt_max + rt_max * rt_max, sizeof(double),
                                                "TNO filtered basis bytes"),
                               "TNO worst-case basis bytes");
          const std::size_t gram_ws =
              (n_vir * r_sum + 4 * r_sum * r_sum + 6 * r_sum + 1) * sizeof(double) +
              (5 * r_sum + 3) * sizeof(int);
          max_gram_ws_bytes = std::max(max_gram_ws_bytes, gram_ws);
        }
      }
      std::size_t worst_tdiag_bytes = 0;
      if (options.export_pair_diagnostics) {
        for (std::size_t tid = 0; tid < n_triples; ++tid) {
          const auto& tr = triples[tid];
          std::size_t extra_vecs = 0;
          if (options.enable_tno_filter && options.mode != SmoothPnoMode::FullCanonical) {
            const std::size_t pids[3] = {pair_lookup[tr.i * n_occ + tr.j],
                                         pair_lookup[tr.i * n_occ + tr.k],
                                         pair_lookup[tr.j * n_occ + tr.k]};
            std::size_t r_sum = 0;
            for (std::size_t pid : pids) {
              if (pid != kInvalidPair) r_sum += pairs[pid].r_pno;
            }
            extra_vecs = checked_mul_size(2 * r_sum, sizeof(double), "TNO diagnostic spectra");
          }
          worst_tdiag_bytes = checked_add_size(
              worst_tdiag_bytes,
              checked_add_size(sizeof(SparseTripleDiagnostic), extra_vecs, "triple diagnostic"),
              "TNO diagnostic total");
        }
      }
      check_host_budget(
          checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes,
                           checked_add_size(checked_add_size(worst_tno_basis_bytes,
                                                             worst_tdiag_bytes, "TNO bases+diags"),
                                            max_gram_ws_bytes, "TNO bases+diags+gram"),
                           "TNO preflight live set"),
          options.host_memory_budget_bytes, "TNO basis construction");
    }

    std::size_t tno_rank_sum = 0;
    std::size_t tno_basis_bytes = 0;
    std::size_t triple_diag_bytes = 0;
    if (options.export_pair_diagnostics) {
      result.triple_diagnostics.reserve(n_triples);
    }
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      auto& tr = triples[tid];
      if (!options.enable_tno_filter || options.mode == SmoothPnoMode::FullCanonical) {
        tr.canonical_tno = true;
        tr.r_tno = n_vir;
        tr.q_tno.assign(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) tr.q_tno[a * n_vir + a] = 1.0;
        tr.eps_tno = eps_vir;
        tr.use_smooth_w_tno = false;
        if (options.export_pair_diagnostics) {
          const std::size_t this_tdiag_bytes = sizeof(SparseTripleDiagnostic);
          check_host_budget(
              checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes + tno_basis_bytes,
                               checked_add_size(triple_diag_bytes, this_tdiag_bytes,
                                                "canonical triple diagnostics"),
                               "canonical triple diagnostic export"),
              options.host_memory_budget_bytes, "triple diagnostics export");
          SparseTripleDiagnostic tdiag{};
          tdiag.i = tr.i;
          tdiag.j = tr.j;
          tdiag.k = tr.k;
          tdiag.s_ijk = tr.s_ijk;
          tdiag.w_ijk = tr.w_ijk;
          tdiag.w_topo = tr.w_topo;
          tdiag.w_trip = tr.w_trip;
          tdiag.r_tno = n_vir;
          result.triple_diagnostics.push_back(std::move(tdiag));
          triple_diag_bytes =
              checked_add_size(triple_diag_bytes, this_tdiag_bytes, "retained triple diagnostics");
        }
      } else {
        tr.canonical_tno = false;
        const std::size_t pids[3] = {pair_lookup[tr.i * n_occ + tr.j],
                                     pair_lookup[tr.i * n_occ + tr.k],
                                     pair_lookup[tr.j * n_occ + tr.k]};
        tr.pids[0] = pids[0];
        tr.pids[1] = pids[1];
        tr.pids[2] = pids[2];
        std::size_t r_sum = 0;
        for (std::size_t pid : pids) {
          if (pid != kInvalidPair) r_sum += pairs[pid].r_pno;
        }
        tr.r_sum = r_sum;
        if (r_sum == 0) {
          tr.r_tno = 0;
          if (options.export_pair_diagnostics) {
            const std::size_t this_tdiag_bytes = sizeof(SparseTripleDiagnostic);
            check_host_budget(
                checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes + tno_basis_bytes,
                                 checked_add_size(triple_diag_bytes, this_tdiag_bytes,
                                                  "zero-rank triple diagnostics"),
                                 "zero-rank triple diagnostic export"),
                options.host_memory_budget_bytes, "triple diagnostics export");
            SparseTripleDiagnostic tdiag{};
            tdiag.i = tr.i;
            tdiag.j = tr.j;
            tdiag.k = tr.k;
            tdiag.s_ijk = tr.s_ijk;
            tdiag.w_ijk = tr.w_ijk;
            tdiag.w_topo = tr.w_topo;
            tdiag.w_trip = tr.w_trip;
            tdiag.r_tno = 0;
            result.triple_diagnostics.push_back(std::move(tdiag));
            triple_diag_bytes = checked_add_size(triple_diag_bytes, this_tdiag_bytes,
                                                 "retained triple diagnostics");
          }
          continue;
        }
        // Stack X_t [V, r_sum] = (1/sqrt(3)) [Q_ij sqrt(w_ij n_ij) w_pno, ...] weighted by
        // pair_cc_weight(sp) and (in SmoothQuintic) sp.w_pno[col] so the TNO density
        // D_t = X_t X_t^T stays C2-continuous across both pair_energy_lo and pno_lo!
        const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
        std::vector<double> sn_vec(r_sum, 0.0);
        std::vector<double> x_t(n_vir * r_sum, 0.0);
        std::size_t col_off = 0;
        for (std::size_t pid : pids) {
          if (pid == kInvalidPair) continue;
          const auto& sp = pairs[pid];
          const double w_cc_sqrt = std::sqrt(std::max(0.0, pair_cc_weight(sp)));
          for (std::size_t col = 0; col < sp.r_pno; ++col) {
            const double wp = (options.mode == SmoothPnoMode::SmoothQuintic) ? sp.w_pno[col] : 1.0;
            const double sn =
                inv_sqrt3 * w_cc_sqrt * wp * std::sqrt(std::max(0.0, sp.pno_occ[col]));
            sn_vec[col_off + col] = sn;
            for (std::size_t a = 0; a < n_vir; ++a) {
              x_t[a * r_sum + (col_off + col)] = sp.q_pno[a * sp.r_pno + col] * sn;
            }
          }
          col_off += sp.r_pno;
        }

        // Eigendecompose compact Gram G_t = X_t^T X_t [r_sum, r_sum] -> exact nonzero spectrum of
        // D_t = (D_ij + D_ik + D_jk)/3!
        std::vector<double> gram(r_sum * r_sum, 0.0);
        tensor::cpu_gemm('T', 'N', r_sum, r_sum, n_vir, x_t.data(), x_t.data(), gram.data(), 1.0,
                         0.0, plan);
        stats.contraction_flops += 2 * r_sum * r_sum * n_vir;
        for (std::size_t a = 0; a < r_sum; ++a) {
          for (std::size_t b = a + 1; b < r_sum; ++b) {
            const double s = 0.5 * (gram[a * r_sum + b] + gram[b * r_sum + a]);
            gram[a * r_sum + b] = s;
            gram[b * r_sum + a] = s;
          }
        }
        const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), r_sum, plan);

        std::vector<std::size_t> kept;
        std::vector<double> w_kept;
        kept.reserve(r_sum);
        w_kept.reserve(r_sum);
        bool any_partial = false;
        const double tno_eval_floor =
            (options.mode == SmoothPnoMode::SmoothQuintic && options.tno_lo > 0.0)
                ? std::min(1.0e-14, 0.5 * options.tno_lo)
                : (options.tno_hi > 0.0 ? std::min(1.0e-14, 0.5 * options.tno_hi) : 0.0);
        for (std::size_t m = 0; m < r_sum; ++m) {
          const double occ_n = eig.values[m];
          if (occ_n <= 0.0 || occ_n <= tno_eval_floor) continue;
          const double w = (options.mode == SmoothPnoMode::SmoothQuintic)
                               ? quintic_smoothstep(occ_n, options.tno_lo, options.tno_hi)
                               : (occ_n >= options.tno_hi ? 1.0 : 0.0);
          if (w > options.zero_weight_threshold) {
            kept.push_back(m);
            w_kept.push_back(w);
            if (w < 1.0 - 1.0e-14) any_partial = true;
          }
        }
        const std::size_t rt = kept.size();
        tr.r_tno = rt;
        if (options.export_pair_diagnostics) {
          const std::size_t this_tdiag_bytes =
              checked_add_size(sizeof(SparseTripleDiagnostic),
                               checked_mul_size(eig.values.size() + w_kept.size(), sizeof(double),
                                                "filtered triple diagnostic spectra"),
                               "filtered triple diagnostic total");
          check_host_budget(
              checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes + tno_basis_bytes,
                               checked_add_size(triple_diag_bytes, this_tdiag_bytes,
                                                "filtered triple diagnostics"),
                               "filtered triple diagnostic export"),
              options.host_memory_budget_bytes, "triple diagnostics export");
          SparseTripleDiagnostic tdiag{};
          tdiag.i = tr.i;
          tdiag.j = tr.j;
          tdiag.k = tr.k;
          tdiag.s_ijk = tr.s_ijk;
          tdiag.w_ijk = tr.w_ijk;
          tdiag.w_topo = tr.w_topo;
          tdiag.w_trip = tr.w_trip;
          tdiag.r_tno = rt;
          tdiag.tno_gram_eigenvalues = eig.values;
          tdiag.tno_w_kept = w_kept;
          result.triple_diagnostics.push_back(std::move(tdiag));
          triple_diag_bytes =
              checked_add_size(triple_diag_bytes, this_tdiag_bytes, "retained triple diagnostics");
        }
        if (rt == 0) continue;

        // Orthonormal TNOs Q_raw [V, rt] = X_t * Z_kept * diag(sigma^{-1/2}).
        std::vector<double> z_scaled(r_sum * rt, 0.0);
        for (std::size_t col = 0; col < rt; ++col) {
          const std::size_t m = kept[col];
          const double inv_s = 1.0 / std::sqrt(eig.values[m]);
          for (std::size_t r = 0; r < r_sum; ++r) {
            z_scaled[r * rt + col] = eig.vectors[r * r_sum + m] * inv_s;
          }
        }
        std::vector<double> q_raw(n_vir * rt, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, rt, r_sum, x_t.data(), z_scaled.data(), q_raw.data(), 1.0,
                         0.0, plan);
        stats.contraction_flops += 2 * n_vir * rt * r_sum;

        // Semicanonicalize F_vv inside Q_raw [rt, rt]. When SmoothQuintic has partial TNO
        // weights, use the attenuated Fock matrix
        //   F_tno = (Q_raw W)^T diag(eps_vir) (Q_raw W) + diag((1 - w_m^2) * kSmoothExitFockShift)
        // so exiting TNO modes decouple C2-smoothly at tno_lo with zero Schur-complement jump
        // while keeping Q_tno = Q_raw * V_f strictly orthonormal!
        const bool use_att_f_tno = (options.mode == SmoothPnoMode::SmoothQuintic) && any_partial;
        std::vector<double> q_raw_att;
        const std::vector<double>& q_for_fock = use_att_f_tno ? q_raw_att : q_raw;
        if (use_att_f_tno) {
          q_raw_att.assign(n_vir * rt, 0.0);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t col = 0; col < rt; ++col) {
              q_raw_att[a * rt + col] = w_kept[col] * q_raw[a * rt + col];
            }
          }
        }
        std::vector<double> fq(n_vir * rt, 0.0), f_tno(rt * rt, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t col = 0; col < rt; ++col)
            fq[a * rt + col] = eps_vir[a] * q_for_fock[a * rt + col];
        }
        tensor::cpu_gemm('T', 'N', rt, rt, n_vir, q_for_fock.data(), fq.data(), f_tno.data(), 1.0,
                         0.0, plan);
        if (use_att_f_tno) {
          for (std::size_t col = 0; col < rt; ++col) {
            const double wk = w_kept[col];
            f_tno[col * rt + col] += (1.0 - wk * wk) * kSmoothExitFockShift;
          }
        }
        for (std::size_t a = 0; a < rt; ++a) {
          for (std::size_t b = a + 1; b < rt; ++b) {
            const double s = 0.5 * (f_tno[a * rt + b] + f_tno[b * rt + a]);
            f_tno[a * rt + b] = s;
            f_tno[b * rt + a] = s;
          }
        }
        const auto f_eig = tensor::cpu_symmetric_eigen(std::move(f_tno), rt, plan);
        tr.q_tno.assign(n_vir * rt, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, rt, rt, q_raw.data(), f_eig.vectors.data(),
                         tr.q_tno.data(), 1.0, 0.0, plan);
        tr.eps_tno = f_eig.values;
        stats.contraction_flops += 2 * (rt * rt * n_vir + n_vir * rt * rt);

        // Save exact O(1) parent-PNO -> TNO coefficient matrix so C_t_ao = sum_m C_pno[m] * U_m
        // avoids O(nbf * n_vir * rt) dense MO->AO transforms per triple in build_triple_wv!
        tr.pids[0] = pids[0];
        tr.pids[1] = pids[1];
        tr.pids[2] = pids[2];
        tr.r_sum = r_sum;
        tr.tno_pno_coeff.assign(r_sum * rt, 0.0);
        tensor::cpu_gemm('N', 'N', r_sum, rt, rt, z_scaled.data(), f_eig.vectors.data(),
                         tr.tno_pno_coeff.data(), 1.0, 0.0, plan);
        for (std::size_t r = 0; r < r_sum; ++r) {
          const double sn = sn_vec[r];
          for (std::size_t c = 0; c < rt; ++c) tr.tno_pno_coeff[r * rt + c] *= sn;
        }

        if (use_att_f_tno) {
          tr.use_smooth_w_tno = true;
          tr.w_tno_semi.assign(rt * rt, 0.0);
          std::vector<double> vw(rt * rt, 0.0);
          for (std::size_t m = 0; m < rt; ++m) {
            for (std::size_t a = 0; a < rt; ++a) {
              vw[m * rt + a] = w_kept[m] * f_eig.vectors[m * rt + a];
            }
          }
          tensor::cpu_gemm('T', 'N', rt, rt, rt, f_eig.vectors.data(), vw.data(),
                           tr.w_tno_semi.data(), 1.0, 0.0, plan);
        }
        if (options.compute_forces) {
          tr.x_t = std::move(x_t);
          tr.gram_eig = eig;
          tr.kept_tno = std::move(kept);
          tr.w_kept = std::move(w_kept);
          tr.q_raw = std::move(q_raw);
          tr.f_eig = f_eig;
        }
      }

      tno_rank_sum += tr.r_tno;
      stats.max_tno_rank = std::max(stats.max_tno_rank, tr.r_tno);
      tno_basis_bytes += (n_vir * tr.r_tno + tr.r_tno * tr.r_tno) * sizeof(double);
    }
    stats.mean_tno_rank =
        n_triples > 0 ? static_cast<double>(tno_rank_sum) / static_cast<double>(n_triples) : 0.0;

    // Precompute localized AO representations C_pno_ao[pid] = C_vir * Q_pno for local-DF +
    // local-AO contractions whenever any active triple has non-unit auxiliary fitting weights
    // (w_p < 1). Read directly from ref.df.three_center (already budgeted in base_df_bytes)
    // instead of duplicating an O(N_aux N_bf^2) transpose buffer. Always preflight against
    // host_memory_budget_bytes BEFORE allocation.
    bool any_non_unit_triple_fit = false;
    bool any_nonempty_non_unit_triple_fit = false;
    bool any_global_triple_fit = false;
    std::size_t max_trip_active_aux = 0;
    std::vector<std::vector<std::size_t>> stage5_req_aux(options.enable_local_fitting ? n_occ : 0);
    std::vector<unsigned char> stage5_seen(options.enable_local_fitting ? n_occ * naux : 0, 0);
    if (options.enable_local_fitting) {
      std::vector<std::size_t> trip_act_aux;
      trip_act_aux.reserve(naux);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        const auto& tr = triples[tid];
        if (tr.r_tno == 0) continue;
        std::size_t nz_t = 0;
        bool all_unit_t = true;
        trip_act_aux.clear();
        for (std::size_t p = 0; p < naux; ++p) {
          const std::size_t at = static_cast<std::size_t>(aux_atoms[p]);
          const double wi = w_fit_atom[tr.i * n_atoms + at];
          const double wj = w_fit_atom[tr.j * n_atoms + at];
          const double wk = w_fit_atom[tr.k * n_atoms + at];
          const double w = 1.0 - (1.0 - wi) * (1.0 - wj) * (1.0 - wk);
          if (w > 0.0) {
            ++nz_t;
            trip_act_aux.push_back(p);
            if (w < 1.0 - 1.0e-14) all_unit_t = false;
          } else {
            all_unit_t = false;
          }
        }
        if (!all_unit_t || !need_global_b_mo) {
          // Keep empty fitting domains (nz_t == 0) AND all local-fitting runs (!need_global_b_mo)
          // on the local-fitting path so they never touch absent global DF factors!
          any_non_unit_triple_fit = true;
          if (nz_t > 0) {
            any_nonempty_non_unit_triple_fit = true;
            max_trip_active_aux = std::max(max_trip_active_aux, nz_t);
            // Pre-register every (aux, occ) slice needed by bov_t and Term-2 eoo_sub ONCE in a
            // single batched pass before the triple loop so ao_slice[s] is gathered at most once!
            auto mark_orb = [&](std::size_t o) {
              unsigned char* row = stage5_seen.data() + o * naux;
              auto& dst = stage5_req_aux[o];
              for (std::size_t p : trip_act_aux) {
                if (!row[p]) {
                  row[p] = 1;
                  dst.push_back(p);
                }
              }
            };
            const std::size_t occ3_pre[3] = {tr.i, tr.j, tr.k};
            for (std::size_t o : occ3_pre) {
              mark_orb(o);
              for (std::size_t l : cc_neighbors[o]) mark_orb(l);
            }
          }
        } else if (nz_t > 0) {
          any_global_triple_fit = true;
        }
      }
      if (any_nonempty_non_unit_triple_fit) {
        const std::size_t old_3c_bytes = local_3c.storage_bytes;
        local_3c.ensure_orb_aux_map(stage5_req_aux,
                                    ref_live_bytes + global_setup_bytes + diag_retained_bytes +
                                        persistent_force_bytes + pno_state_bytes + bvv_pno_bytes +
                                        tno_basis_bytes,
                                    stats.contraction_flops);
        base_df_bytes += (local_3c.storage_bytes - old_3c_bytes);
      }
    } else if (n_triples > 0) {
      any_global_triple_fit = true;
    }
    use_trip_lfit = options.enable_local_fitting && any_non_unit_triple_fit;
    const bool build_trip_ao_cache =
        options.enable_local_fitting && any_nonempty_non_unit_triple_fit;
    c_pno_ao_t.assign(build_trip_ao_cache ? n_pairs : 0, {});
    ao_pno_t.assign(build_trip_ao_cache ? n_pairs : 0, {});
    // Exact AO-pair overlap adjacency: (mu, nu) is included iff max_s |(mu nu | s)| > 1e-15.
    // On saturated 1D chains each AO overlaps only O(1) neighbors regardless of chain length.
    std::vector<std::vector<std::size_t>> ao_ovlp_nbrs(build_trip_ao_cache ? nbf : 0);
    std::size_t trip_lfit_bytes = 0;
    std::size_t trip_wv_local_ws_bytes = 0;
    if (build_trip_ao_cache) {
      if (use_cc_lfit && !local_cc_ctx.ao_ovlp_nbrs.empty()) {
        ao_ovlp_nbrs = local_cc_ctx.ao_ovlp_nbrs;
      } else {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = mu; nu < nbf; ++nu) {
            const double* ptr = ref.df.three_center.data() + (mu * nbf + nu) * naux;
            double mmax = 0.0;
            for (std::size_t s = 0; s < naux; ++s) mmax = std::max(mmax, std::abs(ptr[s]));
            if (mmax > 1.0e-15) {
              ao_ovlp_nbrs[mu].push_back(nu);
              if (nu != mu) ao_ovlp_nbrs[nu].push_back(mu);
            }
          }
        }
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          std::sort(ao_ovlp_nbrs[mu].begin(), ao_ovlp_nbrs[mu].end());
        }
      }
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        if (pairs[pid].r_pno == 0) continue;
        trip_lfit_bytes = checked_add_size(
            trip_lfit_bytes,
            checked_mul_size(nbf * pairs[pid].r_pno, sizeof(double), "c_pno_ao_t bytes"),
            "triple local-fit AO bytes");
      }
      // Peak transient workspace inside build_triple_wv for local-fit triples:
      //   local metric + factor workspace (3 * m^2 full-rank or 8 * m^2 truncated)
      //   + bov_t (3 * m * rt) + e3_sub (m * V) + c_t_ao (nbf * rt)
      //   + shared tmp_half (nbf * m * rt) + e3_ab_t & bvv_ab_t (2 * m * r_pno * rt)
      //   + g_dbc_split (3 * r_pno * rt^2) + local AO gather scratch.
      const std::size_t m_max = max_trip_active_aux;
      const std::size_t max_rt_est = stats.max_tno_rank;
      const std::size_t max_rp_est = stats.max_pno_rank;
      const std::size_t local_ws_elems =
          (retained_sub.truncated ? 8 : 3) * m_max * m_max + 3 * m_max * max_rt_est +
          m_max * n_vir + nbf * m_max * max_rt_est + 2 * m_max * max_rp_est * max_rt_est +
          3 * max_rp_est * max_rt_est * max_rt_est + nbf * (max_rp_est + 2 * max_rt_est + m_max);
      trip_wv_local_ws_bytes =
          checked_mul_size(local_ws_elems, sizeof(double), "triple local-fit numerator workspace");
      check_host_budget(checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes +
                                             tno_basis_bytes + triple_diag_bytes,
                                         checked_add_size(trip_lfit_bytes, trip_wv_local_ws_bytes,
                                                          "triple local-fit AO + workspace"),
                                         "triple local-fit preflight"),
                        options.host_memory_budget_bytes,
                        "triple local-fit AO intermediates and workspace");
      if (use_cc_lfit && local_cc_ctx.c_pno_ao.size() == n_pairs) {
        c_pno_ao_t = local_cc_ctx.c_pno_ao;
        ao_pno_t = local_cc_ctx.ao_pno;
      } else {
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = pairs[pid];
          if (sp.r_pno == 0) continue;
          c_pno_ao_t[pid].assign(nbf * sp.r_pno, 0.0);
          tensor::cpu_gemm('N', 'N', nbf, sp.r_pno, n_vir, c_vir.data(), sp.q_pno.data(),
                           c_pno_ao_t[pid].data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            double rmax = 0.0;
            for (std::size_t a = 0; a < sp.r_pno; ++a)
              rmax = std::max(rmax, std::abs(c_pno_ao_t[pid][mu * sp.r_pno + a]));
            if (rmax > 1.0e-13) ao_pno_t[pid].push_back(mu);
          }
          stats.contraction_flops += 2 * nbf * sp.r_pno * n_vir;
        }
      }
    }

    // Helper: assemble compressed W_bar[rt, rt, rt] and V_bar[rt, rt, rt] for a chunk of active
    // triples in O(chunk * r_t^3) scratch memory, batching CUDA Term-1 GEMMs across the entire
    // chunk by (r_pad, r_pair_pad) bucket to eliminate per-triple GPU synchronization (#3621 §5).
    static constexpr int kPerms[6][4] = {
        {0, 1, 2, 0}, {1, 0, 2, 0}, {0, 2, 1, 1}, {2, 0, 1, 1}, {1, 2, 0, 2}, {2, 1, 0, 2},
    };
    struct TripleWvPrep {
      std::size_t tid{0};
      std::size_t rt{0};
      std::size_t m_aux_t{0};
      LocalFitFactor t_fit{};
      bool use_lfit{false};
      bool active{false};
      std::vector<double> bov_t[3];
      std::vector<double> g_ov_t[3];
      std::vector<std::size_t> ao_t;
      std::vector<double> c_t_ao_sub;
      std::vector<double> s_split[3];
      std::vector<double> g_dbc_split[3];
      std::size_t pid_split[3] = {kInvalidPair, kInvalidPair, kInvalidPair};
      std::vector<double> t_proj[6];
      std::size_t r01[6] = {0, 0, 0, 0, 0, 0};
      bool has_term1[6] = {false, false, false, false, false, false};
      std::vector<double> cuda_wr_term1[6];
      bool used_cuda_term1{false};
    };

    auto prep_triple_wv = [&](std::size_t tid, TripleWvPrep& out) {
      out = TripleWvPrep{};
      out.tid = tid;
      const auto& tr = triples[tid];
      const std::size_t rt = tr.r_tno;
      out.rt = rt;
      if (rt == 0) return;
      const std::size_t rt2 = rt * rt;

      const std::size_t occ3[3] = {tr.i, tr.j, tr.k};
      std::size_t m_aux_t = naux;
      LocalFitFactor& t_fit = out.t_fit;
      bool use_lfit_this_triple = false;
      if (use_trip_lfit) {
        std::vector<double> w_aux_t(naux, 0.0);
        std::size_t nz_aux = 0;
        bool all_unit = true;
        for (std::size_t p = 0; p < naux; ++p) {
          const std::size_t at = static_cast<std::size_t>(aux_atoms[p]);
          const double wi = w_fit_atom[tr.i * n_atoms + at];
          const double wj = w_fit_atom[tr.j * n_atoms + at];
          const double wk = w_fit_atom[tr.k * n_atoms + at];
          const double w = 1.0 - (1.0 - wi) * (1.0 - wj) * (1.0 - wk);
          w_aux_t[p] = w;
          if (w > 0.0) {
            ++nz_aux;
            if (w < 1.0 - 1.0e-14) all_unit = false;
          } else {
            all_unit = false;
          }
        }
        // Only reuse global DF when every auxiliary weight is strictly 1.0; any non-unit weight
        // uses build_local_fit_factor so the energy remains C^2-continuous across all support
        // fractions without a branch jump.
        if (nz_aux == 0) return;
        if (!all_unit || !need_global_b_mo) {
          t_fit = build_local_fit_factor(ref.df.metric, naux, w_aux_t, options.fit_gamma, true,
                                         retained_sub, plan,
                                         /*allow_global_df_shortcut=*/need_global_b_mo);
          if (!t_fit.use_global_df) {
            use_lfit_this_triple = true;
            m_aux_t = t_fit.active_aux.size();
            if (m_aux_t == 0) return;
          }
        }
      }
      out.m_aux_t = m_aux_t;
      out.use_lfit = use_lfit_this_triple;
      out.active = true;
      std::vector<double>(&bov_t)[3] = out.bov_t;
      std::vector<double> bvv_qt;
      std::vector<double> c_t_ao;
      std::vector<std::size_t> ao_t;

      if (use_lfit_this_triple) {
        // Build localized AO representation C_t_ao = C_vir * Q_t in O(1) directly from the 3
        // parent pairs C_pno_ao_t[pids[m]] * U_m (zero O(nbf * n_vir * rt) MO->AO GEMMs!).
        c_t_ao.assign(nbf * rt, 0.0);
        if (!tr.canonical_tno && !tr.tno_pno_coeff.empty()) {
          std::size_t row_off = 0;
          for (int m = 0; m < 3; ++m) {
            const std::size_t pid = tr.pids[m];
            if (pid == kInvalidPair) continue;
            const std::size_t rp = pairs[pid].r_pno;
            if (rp == 0) continue;
            const auto& ao_p = ao_pno_t[pid];
            const std::size_t dp = ao_p.size();
            if (dp > 0) {
              std::vector<double> cp_sub(dp * rp, 0.0), ct_add(dp * rt, 0.0);
              for (std::size_t u = 0; u < dp; ++u) {
                std::copy_n(c_pno_ao_t[pid].data() + ao_p[u] * rp, rp, cp_sub.data() + u * rp);
              }
              tensor::cpu_gemm('N', 'N', dp, rt, rp, cp_sub.data(),
                               tr.tno_pno_coeff.data() + row_off * rt, ct_add.data(), 1.0, 0.0,
                               plan);
              for (std::size_t u = 0; u < dp; ++u) {
                double* dst = c_t_ao.data() + ao_p[u] * rt;
                const double* src = ct_add.data() + u * rt;
                for (std::size_t a = 0; a < rt; ++a) dst[a] += src[a];
              }
              stats.contraction_flops += 2 * dp * rp * rt;
            }
            row_off += rp;
          }
        } else {
          tensor::cpu_gemm('N', 'N', nbf, rt, n_vir, c_vir.data(), tr.q_tno.data(), c_t_ao.data(),
                           1.0, 0.0, plan);
          stats.contraction_flops += 2 * nbf * rt * n_vir;
        }
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          double rmax = 0.0;
          for (std::size_t a = 0; a < rt; ++a) rmax = std::max(rmax, std::abs(c_t_ao[mu * rt + a]));
          if (rmax > 1.0e-13) ao_t.push_back(mu);
        }

        const double* l_ptr_t = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
        std::vector<double> eov_q;
        for (int m = 0; m < 3; ++m) {
          local_3c.project_ov(occ3[m], t_fit.active_aux, c_t_ao, rt, eov_q,
                              stats.contraction_flops);
          bov_t[m].assign(m_aux_t * rt, 0.0);
          tensor::cpu_gemm('N', 'N', m_aux_t, rt, m_aux_t, l_ptr_t, eov_q.data(), bov_t[m].data(),
                           1.0, 0.0, plan);
          stats.contraction_flops += 2 * m_aux_t * m_aux_t * rt;
        }
      } else {
        for (int m = 0; m < 3; ++m) {
          bov_t[m].assign(naux * rt, 0.0);
          tensor::cpu_gemm('N', 'N', naux, rt, n_vir, b_ov_by_occ[occ3[m]].data(), tr.q_tno.data(),
                           bov_t[m].data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * naux * rt * n_vir;
        }
        // Pre-project b_vv_qt [naux, V(d), rt(b)] = b_vv * Q_t in ONE single BLAS-3 DGEMM!
        bvv_qt.assign(naux * n_vir * rt, 0.0);
        tensor::cpu_gemm('N', 'N', naux * n_vir, rt, n_vir, b_vv.data(), tr.q_tno.data(),
                         bvv_qt.data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * naux * vv * rt;
      }

      // Precompute the 3 unordered pair splits {(0,1)|2, (0,2)|1, (1,2)|0} ONCE each!
      static constexpr int kSplits[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};
      std::vector<double>(&s_split)[3] = out.s_split;
      std::vector<double>(&g_dbc_split)[3] = out.g_dbc_split;
      std::size_t (&pid_split)[3] = out.pid_split;

      // Precompute g_ov_t[m] = L_t^T * bov_t[m] ONCE per triple; reused for BOTH g_dbc_split
      // (contracting auxiliary index q FIRST on symmetric mu <= nu AO pairs!) AND Term-2 v_c
      // (eliminating repeated O(m_aux_t^2) L_t * eoo_sub GEMVs in finish_triple_wv).
      std::vector<double>(&g_ov_t)[3] = out.g_ov_t;
      if (use_lfit_this_triple) {
        const double* l_ptr_t = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
        for (int m = 0; m < 3; ++m) {
          g_ov_t[m].assign(m_aux_t * rt, 0.0);
          tensor::cpu_gemm('T', 'N', m_aux_t, rt, m_aux_t, l_ptr_t, bov_t[m].data(),
                           g_ov_t[m].data(), 1.0, 0.0, plan);
        }
        stats.contraction_flops += 6 * m_aux_t * m_aux_t * rt;
      }

      // For local-fit triples, build the half-transformed AO-TNO tensor
      //   tmp_half[u, q * rt + b] = sum_{nu in ao_ovlp_nbrs[ao_u[u]] ∩ ao_t} (ao_u[u] nu | s_q)
      //   C_t[nu, b]
      // ONCE per triple (shared across all 3 pair splits!) using exact shell-pair overlap sparsity
      // and contiguous active_aux runs for vectorized gathering.
      std::vector<std::size_t> ao_u;
      std::vector<double> tmp_half;
      std::vector<double> ct_sub;
      const std::size_t m_t = ao_t.size();
      const std::size_t m_rt = m_aux_t * rt;
      if (use_lfit_this_triple && m_t > 0) {
        out.ao_t = ao_t;
        ct_sub.assign(m_t * rt, 0.0);
        std::vector<unsigned char> is_ao_t(nbf, 0);
        for (std::size_t t = 0; t < m_t; ++t) {
          is_ao_t[ao_t[t]] = 1;
          std::copy_n(c_t_ao.data() + ao_t[t] * rt, rt, ct_sub.data() + t * rt);
        }
        out.c_t_ao_sub = ct_sub;
        std::vector<unsigned char> mark_u(nbf, 0);
        for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
          const std::size_t pid_ab =
              pair_lookup[occ3[kSplits[sp_idx][0]] * n_occ + occ3[kSplits[sp_idx][1]]];
          if (pid_ab == kInvalidPair || pairs[pid_ab].r_pno == 0) continue;
          for (std::size_t mu : ao_pno_t[pid_ab]) mark_u[mu] = 1;
        }
        ao_u.reserve(nbf);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          if (mark_u[mu]) ao_u.push_back(mu);
        }
        const std::size_t m_u = ao_u.size();
        if (m_u > 0) {
          std::vector<std::pair<std::size_t, std::size_t>> aux_runs;
          aux_runs.reserve(n_atoms);
          for (std::size_t q = 0; q < m_aux_t;) {
            const std::size_t start = t_fit.active_aux[q];
            std::size_t len = 1;
            while (q + len < m_aux_t && t_fit.active_aux[q + len] == start + len) ++len;
            aux_runs.emplace_back(start, len);
            q += len;
          }
          tmp_half.assign(m_u * m_rt, 0.0);
          std::vector<std::size_t> active_nbrs;
          std::vector<double> g_mat, ct_mat;
          active_nbrs.reserve(nbf);
          for (std::size_t u = 0; u < m_u; ++u) {
            const std::size_t mu = ao_u[u];
            active_nbrs.clear();
            for (std::size_t nu : ao_ovlp_nbrs[mu]) {
              if (is_ao_t[nu]) active_nbrs.push_back(nu);
            }
            const std::size_t deg = active_nbrs.size();
            if (deg == 0) continue;
            g_mat.resize(deg * m_aux_t);
            ct_mat.resize(deg * rt);
            const std::size_t row_off = mu * nbf;
            for (std::size_t d = 0; d < deg; ++d) {
              const std::size_t nu = active_nbrs[d];
              const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
              double* gd = g_mat.data() + d * m_aux_t;
              std::size_t off = 0;
              for (const auto& [start, len] : aux_runs) {
                std::copy_n(src + start, len, gd + off);
                off += len;
              }
              std::copy_n(c_t_ao.data() + nu * rt, rt, ct_mat.data() + d * rt);
            }
            tensor::cpu_gemm('T', 'N', m_aux_t, rt, deg, g_mat.data(), ct_mat.data(),
                             tmp_half.data() + u * m_rt, 1.0, 0.0, plan);
            stats.contraction_flops += 2 * deg * m_aux_t * rt;
          }
        }
      }

      for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
        const std::size_t o_a = occ3[kSplits[sp_idx][0]];
        const std::size_t o_b = occ3[kSplits[sp_idx][1]];
        const int m_c = kSplits[sp_idx][2];
        const std::size_t pid_ab = pair_lookup[o_a * n_occ + o_b];
        pid_split[sp_idx] = pid_ab;
        if (pid_ab == kInvalidPair || pairs[pid_ab].r_pno == 0) continue;
        const auto& sp_ab = pairs[pid_ab];
        const std::size_t rab = sp_ab.r_pno;

        s_split[sp_idx].assign(rt * rab, 0.0);
        if (use_lfit_this_triple && use_cc_lfit && !ao_t.empty() && ao_t.size() < n_vir &&
            pid_ab < local_cc_ctx.s_c_pno.size() && !local_cc_ctx.s_c_pno[pid_ab].empty()) {
          std::vector<double> sc_sub(m_t * rab, 0.0);
          for (std::size_t u = 0; u < m_t; ++u) {
            std::copy_n(local_cc_ctx.s_c_pno[pid_ab].data() + ao_t[u] * rab, rab,
                        sc_sub.data() + u * rab);
          }
          tensor::cpu_gemm('T', 'N', rt, rab, m_t, ct_sub.data(), sc_sub.data(),
                           s_split[sp_idx].data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * m_t * rt * rab;
        } else {
          tensor::cpu_gemm('T', 'N', rt, rab, n_vir, tr.q_tno.data(), sp_ab.q_pno.data(),
                           s_split[sp_idx].data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * rt * rab * n_vir;
        }

        g_dbc_split[sp_idx].assign(rab * rt2, 0.0);
        if (use_lfit_this_triple) {
          const std::size_t m_u = ao_u.size();
          if (m_u > 0 && !tmp_half.empty()) {
            std::vector<double> c_ab_u(m_u * rab, 0.0);
            for (std::size_t u = 0; u < m_u; ++u) {
              std::copy_n(c_pno_ao_t[pid_ab].data() + ao_u[u] * rab, rab, c_ab_u.data() + u * rab);
            }
            // ONE BLAS-3 DGEMM: e3_rab_qt [rab, m_aux_t * rt] = c_ab_u^T * tmp_half!
            std::vector<double> e3_rab_qt(rab * m_rt, 0.0);
            tensor::cpu_gemm('T', 'N', rab, m_rt, m_u, c_ab_u.data(), tmp_half.data(),
                             e3_rab_qt.data(), 1.0, 0.0, plan);
            std::vector<double> e3_ab_t(m_aux_t * rab * rt, 0.0);
            for (std::size_t a = 0; a < rab; ++a) {
              const double* src_a = e3_rab_qt.data() + a * m_rt;
              for (std::size_t q = 0; q < m_aux_t; ++q) {
                std::copy_n(src_a + q * rt, rt, e3_ab_t.data() + (q * rab + a) * rt);
              }
            }
            tensor::cpu_gemm('T', 'N', rab * rt, rt, m_aux_t, e3_ab_t.data(), g_ov_t[m_c].data(),
                             g_dbc_split[sp_idx].data(), 1.0, 0.0, plan);
            stats.contraction_flops +=
                2 * (m_u * rab * m_rt + rt * rab * n_vir + m_aux_t * rab * rt2);
          }
        } else {
          std::vector<double> bvv_ab_t(m_aux_t * rab * rt, 0.0);
          for (std::size_t p = 0; p < naux; ++p) {
            tensor::cpu_gemm('T', 'N', rab, rt, n_vir, sp_ab.q_pno.data(),
                             bvv_qt.data() + p * n_vir * rt, bvv_ab_t.data() + p * rab * rt, 1.0,
                             0.0, plan);
          }
          tensor::cpu_gemm('T', 'N', rab * rt, rt, m_aux_t, bvv_ab_t.data(), bov_t[m_c].data(),
                           g_dbc_split[sp_idx].data(), 1.0, 0.0, plan);
          stats.contraction_flops +=
              2 * (naux * rab * rt * n_vir + rt * rab * n_vir + m_aux_t * rab * rt2);
        }
      }

#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda && rt > 0) {
        for (int s = 0; s < 6; ++s) {
          const int p0 = kPerms[s][0];
          const int p1 = kPerms[s][1];
          const int sp_idx = kPerms[s][3];
          const std::size_t o0 = occ3[p0];
          const std::size_t o1 = occ3[p1];
          const std::size_t pid01 = pid_split[sp_idx];
          if (pid01 == kInvalidPair || pairs[pid01].r_pno == 0) continue;
          const auto& sp01 = pairs[pid01];
          if (pair_cc_weight(sp01) <= 0.0) continue;
          const std::size_t r01 = sp01.r_pno;
          std::vector<double> tc01;
          build_coupled_t2(sp01, tc01);
          out.t_proj[s].assign(rt * r01, 0.0);
          const char tr_t = (o0 <= o1) ? 'N' : 'T';
          tensor::cpu_gemm('N', tr_t, rt, r01, r01, s_split[sp_idx].data(), tc01.data(),
                           out.t_proj[s].data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * rt * r01 * r01;
          out.r01[s] = r01;
          out.has_term1[s] = true;
        }
      }
#endif
    };

    auto finish_triple_wv = [&](const TripleWvPrep& prep, std::vector<double>& w_out,
                                std::vector<double>& v_out) {
      const auto& tr = triples[prep.tid];
      const std::size_t rt = prep.rt;
      const std::size_t rt2 = rt * rt;
      const std::size_t rt3 = rt2 * rt;
      w_out.assign(rt3, 0.0);
      v_out.assign(rt3, 0.0);
      if (!prep.active || rt == 0) return;

      const std::size_t occ3[3] = {tr.i, tr.j, tr.k};
      const std::size_t m_aux_t = prep.m_aux_t;
      const auto& t_fit = prep.t_fit;
      const bool use_lfit_this_triple = prep.use_lfit;
      const auto& bov_t = prep.bov_t;
      const auto& s_split = prep.s_split;
      const auto& g_dbc_split = prep.g_dbc_split;
      const auto& pid_split = prep.pid_split;

      // Cache T_ab[p0][l_idx] across the two permutations sharing the same p0 orbital!
      std::vector<std::vector<double>> tab_cache[3];
      std::vector<unsigned char> tab_ready[3];
      for (int m = 0; m < 3; ++m) {
        const std::size_t nl = cc_neighbors[occ3[m]].size();
        tab_cache[m].resize(nl);
        tab_ready[m].assign(nl, 0);
      }
      const bool use_compact_s_t0l = !options.compute_forces && use_lfit_this_triple &&
                                     use_cc_lfit && !prep.ao_t.empty() && prep.ao_t.size() < n_vir;
      std::vector<double> sc_sub_t0l;

      std::vector<double> wr(rt3, 0.0);
      for (int s = 0; s < 6; ++s) {
        const int p0 = kPerms[s][0];
        const int p1 = kPerms[s][1];
        const int p2 = kPerms[s][2];
        const int sp_idx = kPerms[s][3];
        const std::size_t o0 = occ3[p0];
        const std::size_t o1 = occ3[p1];
        std::fill(wr.begin(), wr.end(), 0.0);

        // Term 1: +sum_d T2[o0, o1, a, d] * g_vvov[b, d, o2, c] reusing split cache!
#if GENERATIVEQC_HAS_CUDA
        if (prep.used_cuda_term1) {
          if (!prep.cuda_wr_term1[s].empty()) wr = prep.cuda_wr_term1[s];
        } else
#endif
        {
          const std::size_t pid01 = pid_split[sp_idx];
          if (pid01 != kInvalidPair && pairs[pid01].r_pno > 0) {
            const auto& sp01 = pairs[pid01];
            if (pair_cc_weight(sp01) > 0.0) {
              const std::size_t r01 = sp01.r_pno;
              std::vector<double> tc01;
              build_coupled_t2(sp01, tc01);
              std::vector<double> t_proj(rt * r01, 0.0);
              const char tr_t = (o0 <= o1) ? 'N' : 'T';
              tensor::cpu_gemm('N', tr_t, rt, r01, r01, s_split[sp_idx].data(), tc01.data(),
                               t_proj.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'N', rt, rt2, r01, t_proj.data(), g_dbc_split[sp_idx].data(),
                               wr.data(), 1.0, 0.0, plan);
              stats.contraction_flops += 2 * (rt * r01 * r01 + rt * rt2 * r01);
            }
          }
        }

        // Term 2: -sum_{l in cc_neighbors[o0]} T2[o0, l, a, b] * g_ooov[l, o1, o2, c]
        const auto& nbrs_o0 = cc_neighbors[o0];
        for (std::size_t l_idx = 0; l_idx < nbrs_o0.size(); ++l_idx) {
          const std::size_t l = nbrs_o0[l_idx];
          const std::size_t pid0l = cc_pair_lookup[o0 * n_occ + l];
          if (pid0l == kInvalidPair || pairs[pid0l].r_pno == 0) continue;
          const auto& sp0l = pairs[pid0l];
          if (pair_cc_weight(sp0l) <= 0.0) continue;
          const std::size_t r0l = sp0l.r_pno;

          // v_c[c] = sum_P b_oo[P, l, o1] * bov_t[p2][P, c] = g_ov_t[p2]^T * eoo_sub (local fit).
          std::vector<double> v_c(rt, 0.0);
          if (use_lfit_this_triple) {
            std::vector<double> eoo_sub;
            local_3c.project_oo_elem(l, o1, t_fit.active_aux, eoo_sub, stats.contraction_flops);
            tensor::cpu_gemv('T', m_aux_t, rt, prep.g_ov_t[p2].data(), eoo_sub.data(), v_c.data(),
                             1.0, 0.0, plan);
          } else {
            std::vector<double> boo_lo1(m_aux_t, 0.0);
            for (std::size_t p = 0; p < naux; ++p) boo_lo1[p] = b_oo[p * oo + l * n_occ + o1];
            tensor::cpu_gemv('T', m_aux_t, rt, bov_t[p2].data(), boo_lo1.data(), v_c.data(), 1.0,
                             0.0, plan);
          }
          double vc_max = 0.0;
          for (double v : v_c) vc_max = std::max(vc_max, std::abs(v));
          if (vc_max <= 1.0e-15) continue;

          // T_t [rt, rt] = S_{t, 0l} * T_dir(o0, l) * S_{t, 0l}^T (cached per (p0, l_idx)!).
          if (!tab_ready[p0][l_idx]) {
            std::vector<double> tc0l;
            build_coupled_t2(sp0l, tc0l);
            std::vector<double> s_t0l(rt * r0l, 0.0), tmp(rt * r0l, 0.0);
            if (use_compact_s_t0l && pid0l < local_cc_ctx.s_c_pno.size() &&
                !local_cc_ctx.s_c_pno[pid0l].empty()) {
              const std::size_t m_t = prep.ao_t.size();
              sc_sub_t0l.resize(m_t * r0l);
              for (std::size_t u = 0; u < m_t; ++u) {
                std::copy_n(local_cc_ctx.s_c_pno[pid0l].data() + prep.ao_t[u] * r0l, r0l,
                            sc_sub_t0l.data() + u * r0l);
              }
              tensor::cpu_gemm('T', 'N', rt, r0l, m_t, prep.c_t_ao_sub.data(), sc_sub_t0l.data(),
                               s_t0l.data(), 1.0, 0.0, plan);
              stats.contraction_flops += 2 * m_t * rt * r0l;
            } else {
              tensor::cpu_gemm('T', 'N', rt, r0l, n_vir, tr.q_tno.data(), sp0l.q_pno.data(),
                               s_t0l.data(), 1.0, 0.0, plan);
              stats.contraction_flops += 2 * rt * r0l * n_vir;
            }
            const char tr_t = (o0 <= l) ? 'N' : 'T';
            tensor::cpu_gemm('N', tr_t, rt, r0l, r0l, s_t0l.data(), tc0l.data(), tmp.data(), 1.0,
                             0.0, plan);
            tab_cache[p0][l_idx].assign(rt2, 0.0);
            tensor::cpu_gemm('N', 'T', rt, rt, r0l, tmp.data(), s_t0l.data(),
                             tab_cache[p0][l_idx].data(), 1.0, 0.0, plan);
            tab_ready[p0][l_idx] = 1;
            stats.contraction_flops += 2 * (rt * r0l * r0l + rt2 * r0l);
          }
          const auto& t_ab = tab_cache[p0][l_idx];
          for (std::size_t ab = 0; ab < rt2; ++ab) {
            const double tab = t_ab[ab];
            double* dst = wr.data() + ab * rt;
            for (std::size_t c = 0; c < rt; ++c) dst[c] -= tab * v_c[c];
          }
          stats.contraction_flops += 2 * (m_aux_t * rt + rt3);
        }

        // Accumulate wr(a, b, c) into w_out at canonical positions (p0->a, p1->b, p2->c).
        std::size_t dst_idx[3];
        for (std::size_t a = 0; a < rt; ++a) {
          dst_idx[p0] = a;
          for (std::size_t b = 0; b < rt; ++b) {
            dst_idx[p1] = b;
            const double* wr_ab = wr.data() + (a * rt + b) * rt;
            for (std::size_t c = 0; c < rt; ++c) {
              dst_idx[p2] = c;
              w_out[(dst_idx[0] * rt + dst_idx[1]) * rt + dst_idx[2]] += wr_ab[c];
            }
          }
        }
      }

      // Disconnected T1 contribution: V = W + g_iajb t1_kc + g_iakc t1_jb + g_jbkc t1_ia.
      v_out = w_out;
      std::vector<double> t1_t[3];
      for (int m = 0; m < 3; ++m) {
        t1_t[m].assign(rt, 0.0);
        tensor::cpu_gemv('T', n_vir, rt, tr.q_tno.data(), t1.data() + occ3[m] * n_vir,
                         t1_t[m].data(), 1.0, 0.0, plan);
      }
      std::vector<double> g_ij(rt2, 0.0), g_ik(rt2, 0.0), g_jk(rt2, 0.0);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[0].data(), bov_t[1].data(), g_ij.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[0].data(), bov_t[2].data(), g_ik.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[1].data(), bov_t[2].data(), g_jk.data(),
                       1.0, 0.0, plan);
      stats.contraction_flops += 6 * m_aux_t * rt2;

      for (std::size_t a = 0; a < rt; ++a) {
        const double t1_ia = t1_t[0][a];
        for (std::size_t b = 0; b < rt; ++b) {
          const double t1_jb = t1_t[1][b];
          const double g_ab = g_ij[a * rt + b];
          double* v_ab = v_out.data() + (a * rt + b) * rt;
          for (std::size_t c = 0; c < rt; ++c) {
            v_ab[c] += g_ab * t1_t[2][c] + g_ik[a * rt + c] * t1_jb + g_jk[b * rt + c] * t1_ia;
          }
        }
      }

      if (tr.use_smooth_w_tno) {
        std::vector<double> w_filt, v_filt;
        apply_3leg_matrix(tr.w_tno_semi, w_out, w_filt, rt, plan, stats.contraction_flops);
        apply_3leg_matrix(tr.w_tno_semi, v_out, v_filt, rt, plan, stats.contraction_flops);
        w_out.swap(w_filt);
        v_out.swap(v_filt);
      }
    };

    auto local_fit_factor_bytes = [](const LocalFitFactor& lf) -> std::size_t {
      std::size_t b = lf.active_aux.size() * sizeof(std::size_t);
      const std::size_t d_elems = lf.l_fit.size() + lf.w_act.size() + lf.j_act.size() +
                                  lf.chol_l.size() + lf.g_sub.size() + lf.g_sqrt.size() +
                                  lf.g_eig.values.size() + lf.g_eig.vectors.size() +
                                  lf.h_or_m_eig.values.size() + lf.h_or_m_eig.vectors.size();
      b += d_elems * sizeof(double);
      return b;
    };
    auto triple_wv_prep_bytes = [&](const TripleWvPrep& p) -> std::size_t {
      std::size_t b = local_fit_factor_bytes(p.t_fit);
      b += p.ao_t.size() * sizeof(std::size_t);
      std::size_t d_elems = p.c_t_ao_sub.size();
      for (int sp_i = 0; sp_i < 3; ++sp_i) {
        d_elems += p.bov_t[sp_i].size() + p.g_ov_t[sp_i].size() + p.s_split[sp_i].size() +
                   p.g_dbc_split[sp_i].size();
      }
      for (int s = 0; s < 6; ++s) {
        d_elems += p.t_proj[s].size() + p.cuda_wr_term1[s].size();
      }
      b += d_elems * sizeof(double);
      return b;
    };

    auto build_triples_wv_chunk = [&](const std::vector<std::size_t>& chunk_tids,
                                      std::vector<std::vector<double>>& w_outs,
                                      std::vector<std::vector<double>>& v_outs,
                                      std::size_t live_host_base_bytes) {
      const std::size_t nc = chunk_tids.size();
      w_outs.resize(nc);
      v_outs.resize(nc);

      auto run_prepared_subchunk = [&](std::size_t sub_off, std::vector<TripleWvPrep>& preps,
                                       std::size_t prep_live_bytes,
                                       std::size_t extra_live_host_bytes) {
        const std::size_t sub_nc = preps.size();
        std::size_t max_sub_rt = 0;
        bool any_smooth_filter = false;
        for (std::size_t c = 0; c < sub_nc; ++c) {
          max_sub_rt = std::max(max_sub_rt, preps[c].rt);
          if (preps[c].rt > 0 && triples[preps[c].tid].use_smooth_w_tno) any_smooth_filter = true;
        }
        const std::size_t finish_filter_ws_bytes =
            any_smooth_filter
                ? checked_mul_size(4 * max_sub_rt * max_sub_rt * max_sub_rt, sizeof(double),
                                   "triples smooth TNO filter scratch")
                : 0;
        const std::size_t sub_base_host = checked_add_size(
            live_host_base_bytes, extra_live_host_bytes, "triples subchunk base+extra host");
#if GENERATIVEQC_HAS_CUDA
        if (options.use_cuda) {
          const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
          std::map<std::pair<std::size_t, std::size_t>, std::vector<std::pair<std::size_t, int>>>
              buckets;
          for (std::size_t c = 0; c < sub_nc; ++c) {
            if (!preps[c].active || preps[c].rt == 0) continue;
            const std::size_t r_pad = checked_ceil_align(preps[c].rt, align);
            for (int s = 0; s < 6; ++s) {
              if (!preps[c].has_term1[s] || preps[c].r01[s] == 0) continue;
              const std::size_t r_pair_pad = checked_ceil_align(preps[c].r01[s], align);
              buckets[{r_pad, r_pair_pad}].emplace_back(c, s);
              preps[c].used_cuda_term1 = true;
            }
          }
          // Account for ALL live host prep buffers + accumulated cuda_wr_term1 outputs + any live
          // `next_prep` and split each padded bucket before allocating tbatch.{lhs,rhs,out} so
          // neither host nor device budgets are exceeded (#3621 §5).
          std::size_t wr_live_bytes = 0;
          for (const auto& [dims, entries] : buckets) {
            const std::size_t r_pad = dims.first;
            const std::size_t r_pair_pad = dims.second;
            const std::size_t m_dim = checked_mul_size(r_pad, r_pad, "CUDA triples r_pad^2");
            const std::size_t lhs_stride = checked_mul_size(m_dim, r_pair_pad, "CUDA triples lhs");
            const std::size_t rhs_stride = checked_mul_size(r_pair_pad, r_pad, "CUDA triples rhs");
            const std::size_t out_stride = checked_mul_size(m_dim, r_pad, "CUDA triples out");
            const std::size_t slot_elems = checked_add_size(
                checked_add_size(lhs_stride, rhs_stride, "CUDA triples slot lhs+rhs"), out_stride,
                "CUDA triples slot total");
            const std::size_t slot_bytes =
                checked_mul_size(slot_elems, sizeof(double), "CUDA triples slot bytes");
            const std::size_t min_dev_bytes =
                checked_add_size(slot_bytes, sizeof(int), "CUDA triples min dev bytes");
            if (options.device_memory_budget_bytes > 0 &&
                min_dev_bytes > options.device_memory_budget_bytes) {
              throw std::runtime_error(
                  "SparseDlpno CUDA device_memory_budget_bytes too small for a single padded "
                  "triples slot: needed=" +
                  std::to_string(min_dev_bytes) + " bytes > budget=" +
                  std::to_string(options.device_memory_budget_bytes) + " bytes");
            }
            std::size_t max_dev_slots = entries.size();
            if (options.device_memory_budget_bytes > 0) {
              // Bounded SparseCudaContext uses zero optional workspace and
              // `run_sparse_dlpno_triples_gemm_batch_cuda` reuses/reclaims GEMM buffers via
              // group-aware budget accounting, so only the fixed audit flag (`sizeof(int)`) reduces
              // per-launch device capacity.
              const std::size_t avail_dev = (options.device_memory_budget_bytes > sizeof(int))
                                                ? (options.device_memory_budget_bytes - sizeof(int))
                                                : 0;
              max_dev_slots = std::min(
                  max_dev_slots,
                  std::max<std::size_t>(1, avail_dev / std::max<std::size_t>(1, slot_bytes)));
            }

            for (std::size_t slot_off = 0; slot_off < entries.size();) {
              // Recompute remaining host budget per sub-batch using each slot's exact unpadded
              // `rt^3` output size, because `wr_live_bytes` grows across sub-batches and overlaps
              // with `tbatch.out` while unpacking (#3621 §5).
              const std::size_t max_rem = std::min(max_dev_slots, entries.size() - slot_off);
              const std::size_t cur_host_live = checked_add_size(
                  sub_base_host, prep_live_bytes + wr_live_bytes, "CUDA triples live host bytes");
              auto slot_wr_bytes = [&](std::size_t idx) -> std::size_t {
                const std::size_t rt = preps[entries[idx].first].rt;
                return rt * rt * rt * sizeof(double);
              };
              std::size_t sub_n = max_rem;
              if (options.host_memory_budget_bytes > 0) {
                const std::size_t first_need = checked_add_size(slot_bytes, slot_wr_bytes(slot_off),
                                                                "CUDA triples first slot + wr_s");
                check_host_budget(checked_add_size(cur_host_live, first_need,
                                                   "CUDA triples single padded slot + output"),
                                  options.host_memory_budget_bytes,
                                  "CUDA triples padded batch host payload");
                const std::size_t avail_host = options.host_memory_budget_bytes - cur_host_live;
                std::size_t acc_host = 0;
                sub_n = 0;
                while (sub_n < max_rem) {
                  const std::size_t add_b = checked_add_size(
                      slot_bytes, slot_wr_bytes(slot_off + sub_n), "CUDA triples slot + wr_s");
                  if (sub_n > 0 && acc_host + add_b > avail_host) break;
                  acc_host += add_b;
                  ++sub_n;
                }
              } else {
                // Even when unbounded, cap packed host staging per CUDA launch to <= 128 MiB (at
                // least 1 slot) so large padded ranks never trigger multi-GiB host spikes.
                constexpr std::size_t kAutoHostCapBytes = 128ULL << 20;
                sub_n = std::min(sub_n, std::max<std::size_t>(1, kAutoHostCapBytes / slot_bytes));
              }
              SparseCudaTriplesContractionBatch tbatch{};
              tbatch.n_triples = sub_n;
              tbatch.r_pad = r_pad;
              tbatch.r_pair_pad = r_pair_pad;
              tbatch.lhs.assign(checked_mul_size(sub_n, lhs_stride, "tbatch lhs"), 0.0);
              tbatch.rhs.assign(checked_mul_size(sub_n, rhs_stride, "tbatch rhs"), 0.0);
              for (std::size_t local = 0; local < sub_n; ++local) {
                const std::size_t c = entries[slot_off + local].first;
                const int s = entries[slot_off + local].second;
                const auto& prep = preps[c];
                const std::size_t rt = prep.rt;
                const std::size_t rt2 = rt * rt;
                const int sp_idx = kPerms[s][3];
                const std::size_t r01 = prep.r01[s];
                const auto& g_dbc = prep.g_dbc_split[sp_idx];
                const auto& t_proj = prep.t_proj[s];
                double* dst_lhs = tbatch.lhs.data() + local * lhs_stride;
                for (std::size_t bc = 0; bc < rt2; ++bc) {
                  for (std::size_t d = 0; d < r01; ++d) {
                    dst_lhs[bc * r_pair_pad + d] = g_dbc[d * rt2 + bc];
                  }
                }
                double* dst_rhs = tbatch.rhs.data() + local * rhs_stride;
                for (std::size_t d = 0; d < r01; ++d) {
                  for (std::size_t a = 0; a < rt; ++a) {
                    dst_rhs[d * r_pad + a] = t_proj[a * r01 + d];
                  }
                }
              }
              stats.contraction_flops += run_sparse_dlpno_triples_gemm_batch_cuda(
                  tbatch, options.device_memory_budget_bytes, ccsd_cuda_ctx, &fwd_cuda_tel);
              ++stats.gpu_triples_batches;
              std::size_t batch_wr_bytes = 0;
              for (std::size_t local = 0; local < sub_n; ++local) {
                const std::size_t c = entries[slot_off + local].first;
                const int s = entries[slot_off + local].second;
                const std::size_t rt = preps[c].rt;
                const std::size_t rt2 = rt * rt;
                auto& wr_s = preps[c].cuda_wr_term1[s];
                wr_s.assign(rt * rt2, 0.0);
                batch_wr_bytes += wr_s.size() * sizeof(double);
                const double* src_out = tbatch.out.data() + local * out_stride;
                for (std::size_t a = 0; a < rt; ++a) {
                  for (std::size_t bc = 0; bc < rt2; ++bc) {
                    wr_s[a * rt2 + bc] = src_out[bc * r_pad + a];
                  }
                }
              }
              wr_live_bytes += batch_wr_bytes;
              // Record actual CUDA triples host staging peak (prep + wr + packed launch buffers).
              const std::size_t staging_bytes =
                  prep_live_bytes + wr_live_bytes + sub_n * slot_bytes;
              stats.peak_triples_bytes = std::max(
                  stats.peak_triples_bytes, tno_basis_bytes + trip_lfit_bytes + staging_bytes);
              slot_off += sub_n;
            }
          }
          if (options.host_memory_budget_bytes > 0 && finish_filter_ws_bytes > 0) {
            check_host_budget(
                checked_add_size(sub_base_host,
                                 prep_live_bytes + wr_live_bytes + finish_filter_ws_bytes,
                                 "triples smooth TNO filter live host"),
                options.host_memory_budget_bytes, "triples smooth TNO filter workspace");
          }
        }
#endif
        (void)sub_base_host;
        (void)prep_live_bytes;
        (void)finish_filter_ws_bytes;
        for (std::size_t c = 0; c < sub_nc; ++c) {
          finish_triple_wv(preps[c], w_outs[sub_off + c], v_outs[sub_off + c]);
          // Release finished triple's preparation and CUDA Term-1 buffers immediately.
          preps[c] = TripleWvPrep{};
        }
      };

      // Dynamically bound live preparation + batch storage + smooth TNO filter overlap against
      // host_memory_budget_bytes by flushing earlier prepared triples before preparing the next
      // triple whenever the conservative estimate would exceed budget (#3621 §5).
      auto estimate_next_prep_upper_bytes = [&](std::size_t tid) -> std::size_t {
        const auto& tr = triples[tid];
        const std::size_t rt = tr.r_tno;
        if (rt == 0) return 0;
        const std::size_t rt2 = rt * rt;
        const std::size_t m_est = naux;
        const std::size_t pno_est = stats.max_pno_rank;
        const std::size_t elems = 3 * m_est * rt + 3 * rt2 + nbf * rt + 3 * pno_est * rt +
                                  3 * pno_est * rt2 + 6 * rt * pno_est +
                                  (use_trip_lfit ? m_est * m_est : 0);
        return elems * sizeof(double) + (nbf + m_est) * sizeof(std::size_t);
      };
      std::size_t sub_off = 0;
      std::vector<TripleWvPrep> preps;
      std::size_t prep_live_bytes = 0;
      std::size_t max_slot_bytes_in_sub = 0;
      std::size_t wr_est_in_sub = 0;
      std::size_t filter_ws_in_sub = 0;
      for (std::size_t c = 0; c < nc; ++c) {
        if (options.host_memory_budget_bytes > 0 && !preps.empty()) {
          const std::size_t est_next = estimate_next_prep_upper_bytes(chunk_tids[c]);
          const std::size_t pre_cand =
              checked_add_size(live_host_base_bytes,
                               prep_live_bytes + wr_est_in_sub +
                                   std::max(max_slot_bytes_in_sub, filter_ws_in_sub) + est_next,
                               "CUDA triples pre-prep subchunk estimate");
          if (pre_cand > options.host_memory_budget_bytes) {
            // Flush before allocating `next_prep` so zero uncounted preparation overlaps the flush.
            run_prepared_subchunk(sub_off, preps, prep_live_bytes, /*extra_live_host_bytes=*/0);
            sub_off += preps.size();
            preps.clear();
            prep_live_bytes = 0;
            max_slot_bytes_in_sub = 0;
            wr_est_in_sub = 0;
            filter_ws_in_sub = 0;
          }
        }
        TripleWvPrep next_prep{};
        prep_triple_wv(chunk_tids[c], next_prep);
        const std::size_t next_prep_bytes = triple_wv_prep_bytes(next_prep);
        const std::size_t next_filter_ws =
            (next_prep.rt > 0 && triples[chunk_tids[c]].use_smooth_w_tno)
                ? (4 * next_prep.rt * next_prep.rt * next_prep.rt * sizeof(double))
                : 0;
        std::size_t next_slot_bytes = 0;
        std::size_t next_wr_bytes = 0;
#if GENERATIVEQC_HAS_CUDA
        if (options.use_cuda && next_prep.active && next_prep.rt > 0) {
          const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
          const std::size_t r_pad = checked_ceil_align(next_prep.rt, align);
          const std::size_t m_dim = checked_mul_size(r_pad, r_pad, "CUDA triples prep r_pad^2");
          const std::size_t out_stride = checked_mul_size(m_dim, r_pad, "CUDA triples prep out");
          const std::size_t rt3_bytes = next_prep.rt * next_prep.rt * next_prep.rt * sizeof(double);
          for (int s = 0; s < 6; ++s) {
            if (!next_prep.has_term1[s] || next_prep.r01[s] == 0) continue;
            const std::size_t r_pair_pad = checked_ceil_align(next_prep.r01[s], align);
            const std::size_t lhs_s = checked_mul_size(m_dim, r_pair_pad, "CUDA triples prep lhs");
            const std::size_t rhs_s = checked_mul_size(r_pair_pad, r_pad, "CUDA triples prep rhs");
            const std::size_t slot_b = checked_mul_size(
                checked_add_size(checked_add_size(lhs_s, rhs_s, "CUDA triples prep lhs+rhs"),
                                 out_stride, "CUDA triples prep slot"),
                sizeof(double), "CUDA triples prep slot bytes");
            next_slot_bytes = std::max(next_slot_bytes, slot_b);
            next_wr_bytes += rt3_bytes;
          }
        }
#endif
        if (options.host_memory_budget_bytes > 0 && !preps.empty()) {
          const std::size_t cand_prep = prep_live_bytes + next_prep_bytes;
          const std::size_t cand_wr = wr_est_in_sub + next_wr_bytes;
          const std::size_t cand_slot = std::max(max_slot_bytes_in_sub, next_slot_bytes);
          const std::size_t cand_filt = std::max(filter_ws_in_sub, next_filter_ws);
          const std::size_t cand_total = checked_add_size(
              live_host_base_bytes, cand_prep + cand_wr + std::max(cand_slot, cand_filt),
              "CUDA triples subchunk total live bytes");
          if (cand_total > options.host_memory_budget_bytes) {
            // Pass `next_prep_bytes` as extra live host memory because `next_prep` stays live on
            // the stack during this fallback flush.
            run_prepared_subchunk(sub_off, preps, prep_live_bytes, next_prep_bytes);
            sub_off += preps.size();
            preps.clear();
            prep_live_bytes = 0;
            max_slot_bytes_in_sub = 0;
            wr_est_in_sub = 0;
            filter_ws_in_sub = 0;
          }
        }
        prep_live_bytes += next_prep_bytes;
        max_slot_bytes_in_sub = std::max(max_slot_bytes_in_sub, next_slot_bytes);
        wr_est_in_sub += next_wr_bytes;
        filter_ws_in_sub = std::max(filter_ws_in_sub, next_filter_ws);
        preps.push_back(std::move(next_prep));
      }
      if (!preps.empty()) {
        run_prepared_subchunk(sub_off, preps, prep_live_bytes, /*extra_live_host_bytes=*/0);
      }
    };

    if (options.triples_model == SmoothTriplesModel::LocalT0) {
      // Streaming (T0): O(r_tno^3) scratch memory, ZERO persistent T3 storage!
      const std::size_t max_rt = stats.max_tno_rank;
      const std::size_t max_rt3 = max_rt * max_rt * max_rt;
      const std::size_t global_wv_ws_bytes =
          any_global_triple_fit ? checked_mul_size(naux * n_vir * max_rt + 3 * naux * max_rt +
                                                       naux * stats.max_pno_rank * max_rt +
                                                       3 * stats.max_pno_rank * max_rt * max_rt,
                                                   sizeof(double), "(T0) global numerator scratch")
                                : 0;
      const std::size_t wv_ws_bytes = std::max(trip_wv_local_ws_bytes, global_wv_ws_bytes);
      // When compute_forces is enabled, (T0) retains w_block/v_block/t3_block per positive-rank
      // triple for exact reverse differentiation; leave the energy-only path strictly streaming.
      std::size_t retained_t0_bytes = 0;
      if (options.compute_forces) {
        std::size_t sum_rt3 = 0;
        for (const auto& tr : triples) {
          const std::size_t rt = tr.r_tno;
          if (rt == 0) continue;
          const std::size_t rt2 = checked_mul_size(rt, rt, "(T0) rt^2");
          sum_rt3 =
              checked_add_size(sum_rt3, checked_mul_size(rt2, rt, "(T0) rt^3"), "(T0) sum rt^3");
        }
        retained_t0_bytes = checked_mul_size(checked_mul_size(3, sum_rt3, "(T0) 3*sum_rt3"),
                                             sizeof(double), "(T0) retained force blocks");
      }
      const std::size_t stream_bytes = checked_add_size(
          checked_add_size(tno_basis_bytes + trip_lfit_bytes, retained_t0_bytes,
                           "(T0) basis + retained force blocks"),
          checked_add_size(3 * max_rt3 * sizeof(double), wv_ws_bytes, "(T0) stream+wv"),
          "(T0) streaming live bytes");
      stats.peak_triples_bytes = stream_bytes;
      check_host_budget(
          base_df_bytes + pno_state_bytes + bvv_pno_bytes + triple_diag_bytes + stream_bytes,
          options.host_memory_budget_bytes, "streaming (T0) triples");

      double e_t0 = 0.0;
      const std::size_t t0_live_base =
          base_df_bytes + pno_state_bytes + bvv_pno_bytes + triple_diag_bytes + stream_bytes;
      std::size_t t0_chunk_sz = 1;
#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda) {
        const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
        const std::size_t r_pad_max = checked_ceil_align(max_rt, align);
        const std::size_t r_pno_pad_max = checked_ceil_align(stats.max_pno_rank, align);
        const std::size_t padded_per_trip =
            6 * (r_pad_max * r_pad_max * (r_pno_pad_max + r_pad_max) + r_pno_pad_max * r_pad_max) *
                sizeof(double) +
            (3 * stats.max_pno_rank * max_rt * max_rt + 9 * max_rt3) * sizeof(double);
        // Sum preparation and padded batch storage because both remain simultaneously live.
        const std::size_t per_trip_est = std::max<std::size_t>(
            1, checked_add_size(padded_per_trip, 3 * max_rt3 * sizeof(double) + wv_ws_bytes,
                                "(T0) per-triple prep+batch bytes"));
        const std::size_t target_cap =
            (options.host_memory_budget_bytes > 0)
                ? ((options.host_memory_budget_bytes > t0_live_base)
                       ? (options.host_memory_budget_bytes - t0_live_base)
                       : 0)
                : (128ULL << 20);
        t0_chunk_sz =
            std::max<std::size_t>(1, std::min<std::size_t>(64, target_cap / per_trip_est));
      }
#endif
      std::vector<double> t3_buf;
      std::vector<std::size_t> active_tids;
      active_tids.reserve(n_triples);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        if (triples[tid].r_tno > 0) active_tids.push_back(tid);
      }
      for (std::size_t off = 0; off < active_tids.size(); off += t0_chunk_sz) {
        const std::size_t cnt = std::min(t0_chunk_sz, active_tids.size() - off);
        std::vector<std::size_t> chunk_tids(
            active_tids.begin() + static_cast<std::ptrdiff_t>(off),
            active_tids.begin() + static_cast<std::ptrdiff_t>(off + cnt));
        std::vector<std::vector<double>> w_chunk, v_chunk;
        build_triples_wv_chunk(chunk_tids, w_chunk, v_chunk, t0_live_base);
        for (std::size_t c = 0; c < cnt; ++c) {
          auto& tr = triples[chunk_tids[c]];
          const std::size_t rt = tr.r_tno;
          const auto& w_bar = w_chunk[c];
          const auto& v_bar = v_chunk[c];
          t3_buf.assign(rt * rt * rt, 0.0);
          const double f_occ =
              f_loc[tr.i * n_mo + tr.i] + f_loc[tr.j * n_mo + tr.j] + f_loc[tr.k * n_mo + tr.k];
          for (std::size_t a = 0; a < rt; ++a) {
            const double ea = tr.eps_tno[a];
            for (std::size_t b = 0; b < rt; ++b) {
              const double eb = tr.eps_tno[b];
              for (std::size_t c_idx = 0; c_idx < rt; ++c_idx) {
                const std::size_t idx = (a * rt + b) * rt + c_idx;
                t3_buf[idx] = w_bar[idx] / (f_occ - ea - eb - tr.eps_tno[c_idx]);
              }
            }
          }
          e_t0 += tr.mult * tr.w_trip * spin_adapted_triple_energy(t3_buf, v_bar, rt);
          if (options.compute_forces) {
            tr.w_block = std::move(w_chunk[c]);
            tr.v_block = std::move(v_chunk[c]);
            tr.t3_block = t3_buf;
          }
        }
      }
      result.triples_energy = e_t0;
      result.triples_iterations = 1;
    } else if (options.triples_model == SmoothTriplesModel::LocalT1) {
      // Iterative (T1) over compressed active r_tno^3 blocks with explicit host budget preflight!
      std::size_t t3_packed_len = 0;
      std::vector<std::size_t> t3_offsets(n_triples, 0);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        t3_offsets[tid] = t3_packed_len;
        const std::size_t rt = triples[tid].r_tno;
        t3_packed_len += rt * rt * rt;
      }
      // Persistent buffers (t3_blocks + w_blocks + v_blocks) + iterative workspace
      // (t3_next + dt3_packed + coup + add_transformed_t3 temporaries) + DIIS history,
      // bounded against live host set before allocation (CCSD scratch/DIIS already released).
      const std::size_t max_rt = stats.max_tno_rank;
      const std::size_t max_rt3 = max_rt * max_rt * max_rt;
      const std::size_t t3_vec_bytes =
          checked_mul_size(t3_packed_len, sizeof(double), "(T1) packed vector bytes");
      const std::size_t persistent_t1_bytes = checked_add_size(
          tno_basis_bytes + trip_lfit_bytes,
          checked_mul_size(3, t3_vec_bytes, "(T1) 3 packed blocks"), "(T1) persistent bytes");
      // coup (1) + coup_f (1) + add_transformed_t3 intermediates (3) + build_triple_wv scratch
      // (both global-factor and local-fit numerator workspace).
      const std::size_t wv_scratch_elems = naux * n_vir * max_rt + 3 * naux * max_rt +
                                           naux * stats.max_pno_rank * max_rt +
                                           3 * stats.max_pno_rank * max_rt * max_rt;
      const std::size_t t1_transform_ws_bytes =
          std::max(checked_mul_size(std::max(5 * max_rt3, wv_scratch_elems), sizeof(double),
                                    "(T1) transform and numerator scratch"),
                   trip_wv_local_ws_bytes);
      const std::size_t t1_iter_ws_bytes =
          checked_add_size(checked_mul_size(2, t3_vec_bytes, "(T1) t3_next + dt3_packed"),
                           t1_transform_ws_bytes, "(T1) iterative workspace");
      const std::size_t t1_base_live = checked_add_size(
          checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes + triple_diag_bytes,
                           persistent_t1_bytes, "(T1) base+persistent"),
          t1_iter_ws_bytes, "(T1) base+workspace");
      check_host_budget(t1_base_live, options.host_memory_budget_bytes,
                        "iterative (T1) compressed T3 blocks and workspace");
      std::size_t max_t1_diis = 6;
      if (options.host_memory_budget_bytes > 0 && t3_vec_bytes > 0) {
        const std::size_t avail = options.host_memory_budget_bytes - t1_base_live;
        max_t1_diis = std::min<std::size_t>(max_t1_diis, avail / (2 * t3_vec_bytes));
      }
      const std::size_t t1_init_live =
          checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes + triple_diag_bytes,
                           persistent_t1_bytes, "(T1) init live bytes");
      const std::size_t t1_live_with_diis = t1_base_live + 2 * max_t1_diis * t3_vec_bytes;
      stats.peak_triples_bytes =
          persistent_t1_bytes + t1_iter_ws_bytes + 2 * max_t1_diis * t3_vec_bytes;

      std::vector<std::vector<double>> w_blocks(n_triples), v_blocks(n_triples),
          t3_blocks(n_triples);
      std::size_t t1_chunk_sz = 1;
#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda) {
        const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
        const std::size_t r_pad_max = checked_ceil_align(max_rt, align);
        const std::size_t r_pno_pad_max = checked_ceil_align(stats.max_pno_rank, align);
        const std::size_t padded_per_trip =
            6 * (r_pad_max * r_pad_max * (r_pno_pad_max + r_pad_max) + r_pno_pad_max * r_pad_max) *
                sizeof(double) +
            (3 * stats.max_pno_rank * max_rt * max_rt + 9 * max_rt3) * sizeof(double);
        // Sum preparation and padded batch storage because both remain simultaneously live.
        const std::size_t per_trip_est =
            std::max<std::size_t>(1, checked_add_size(padded_per_trip, t1_transform_ws_bytes,
                                                      "(T1) per-triple prep+batch bytes"));
        const std::size_t target_cap =
            (options.host_memory_budget_bytes > 0)
                ? ((options.host_memory_budget_bytes > t1_init_live)
                       ? (options.host_memory_budget_bytes - t1_init_live)
                       : 0)
                : (128ULL << 20);
        t1_chunk_sz =
            std::max<std::size_t>(1, std::min<std::size_t>(64, target_cap / per_trip_est));
      }
#endif
      std::vector<std::size_t> active_t1_tids;
      active_t1_tids.reserve(n_triples);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        if (triples[tid].r_tno > 0) active_t1_tids.push_back(tid);
      }
      for (std::size_t off = 0; off < active_t1_tids.size(); off += t1_chunk_sz) {
        const std::size_t cnt = std::min(t1_chunk_sz, active_t1_tids.size() - off);
        std::vector<std::size_t> chunk_tids(
            active_t1_tids.begin() + static_cast<std::ptrdiff_t>(off),
            active_t1_tids.begin() + static_cast<std::ptrdiff_t>(off + cnt));
        std::vector<std::vector<double>> w_chunk, v_chunk;
        build_triples_wv_chunk(chunk_tids, w_chunk, v_chunk, t1_init_live);
        for (std::size_t c = 0; c < cnt; ++c) {
          const std::size_t tid = chunk_tids[c];
          const auto& tr = triples[tid];
          const std::size_t rt = tr.r_tno;
          w_blocks[tid] = std::move(w_chunk[c]);
          v_blocks[tid] = std::move(v_chunk[c]);
          t3_blocks[tid].assign(rt * rt * rt, 0.0);
          const double f_occ =
              f_loc[tr.i * n_mo + tr.i] + f_loc[tr.j * n_mo + tr.j] + f_loc[tr.k * n_mo + tr.k];
          for (std::size_t a = 0; a < rt; ++a) {
            for (std::size_t b = 0; b < rt; ++b) {
              for (std::size_t c_idx = 0; c_idx < rt; ++c_idx) {
                const std::size_t idx = (a * rt + b) * rt + c_idx;
                t3_blocks[tid][idx] = w_blocks[tid][idx] /
                                      (f_occ - tr.eps_tno[a] - tr.eps_tno[b] - tr.eps_tno[c_idx]);
              }
            }
          }
        }
      }

      // Cache TNO overlaps S_{t1, t2} = Q_{t1}^T Q_{t2} on demand, bounded by remaining host
      // budget.
      std::map<std::pair<std::size_t, std::size_t>, std::vector<double>> tno_overlaps;
      std::size_t tno_overlap_cache_bytes = 0;
      auto get_tno_overlap = [&](std::size_t t1_id, std::size_t t2_id) -> std::vector<double> {
        auto key = std::make_pair(t1_id, t2_id);
        auto it = tno_overlaps.find(key);
        if (it != tno_overlaps.end()) return it->second;
        const std::size_t r1 = triples[t1_id].r_tno;
        const std::size_t r2 = triples[t2_id].r_tno;
        std::vector<double> s(r1 * r2, 0.0);
        if (r1 > 0 && r2 > 0) {
          if (t1_id == t2_id) {
            for (std::size_t a = 0; a < r1; ++a) s[a * r1 + a] = 1.0;
          } else {
            tensor::cpu_gemm('T', 'N', r1, r2, n_vir, triples[t1_id].q_tno.data(),
                             triples[t2_id].q_tno.data(), s.data(), 1.0, 0.0, plan);
            stats.contraction_flops += 2 * r1 * r2 * n_vir;
          }
        }
        const std::size_t entry_bytes = s.size() * sizeof(double);
        if (options.host_memory_budget_bytes == 0 ||
            t1_live_with_diis + tno_overlap_cache_bytes + entry_bytes <=
                options.host_memory_budget_bytes) {
          tno_overlap_cache_bytes += entry_bytes;
          return tno_overlaps.emplace(key, std::move(s)).first->second;
        }
        return s;
      };

      // Lookup canonical sorted triple + axis permutation for any ordered triple (u0, u1, u2).
      auto add_neighbor_triple = [&](std::size_t tid, std::size_t u0, std::size_t u1,
                                     std::size_t u2, double f_val, std::vector<double>& coup) {
        if (std::abs(f_val) <= 1.0e-15) return;
        std::pair<std::size_t, int> ord[3] = {{u0, 0}, {u1, 1}, {u2, 2}};
        std::sort(ord, ord + 3, [](const auto& a, const auto& b) { return a.first < b.first; });
        auto it = triple_lookup.find({ord[0].first, ord[1].first, ord[2].first});
        if (it == triple_lookup.end()) return;
        const std::size_t qid = it->second;
        if (triples[qid].r_tno == 0) return;
        // perm[target_axis] = source_axis_in_sorted_triple:
        // ord[s].second is which target axis (0, 1, or 2) maps to sorted axis s.
        int perm[3] = {0, 1, 2};
        for (int s = 0; s < 3; ++s) perm[ord[s].second] = s;
        const double f_eff = f_val * triples[qid].w_trip;
        if (std::abs(f_eff) <= 1.0e-15) return;
        const auto s_mat = get_tno_overlap(tid, qid);
        add_transformed_t3(s_mat, triples[tid].r_tno, triples[qid].r_tno, t3_blocks[qid], perm,
                           f_eff, coup, plan, stats.contraction_flops);
      };

      std::vector<std::vector<double>> t1_diis_vecs, t1_diis_errs;
      std::vector<double> empty_v;
      bool t1_ok = (t3_packed_len == 0);

      for (std::size_t iter = 1; iter <= options.t1_max_iterations && !t1_ok; ++iter) {
        double rsq = 0.0;
        std::vector<double> t3_next(t3_packed_len, 0.0);
        std::vector<double> dt3_packed(t3_packed_len, 0.0);

        for (std::size_t tid = 0; tid < n_triples; ++tid) {
          const auto& tr = triples[tid];
          const std::size_t rt = tr.r_tno;
          if (rt == 0) continue;
          const std::size_t rt3 = rt * rt * rt;

          std::vector<double> coup(rt3, 0.0);
          for (std::size_t m = 0; m < n_occ; ++m) {
            if (m != tr.i) add_neighbor_triple(tid, m, tr.j, tr.k, f_loc[m * n_mo + tr.i], coup);
            if (m != tr.j) add_neighbor_triple(tid, tr.i, m, tr.k, f_loc[m * n_mo + tr.j], coup);
            if (m != tr.k) add_neighbor_triple(tid, tr.i, tr.j, m, f_loc[m * n_mo + tr.k], coup);
          }
          if (tr.use_smooth_w_tno) {
            std::vector<double> coup_f;
            apply_3leg_matrix(tr.w_tno_semi, coup, coup_f, rt, plan, stats.contraction_flops);
            coup.swap(coup_f);
          }

          const double f_occ =
              f_loc[tr.i * n_mo + tr.i] + f_loc[tr.j * n_mo + tr.j] + f_loc[tr.k * n_mo + tr.k];
          const std::size_t off = t3_offsets[tid];
          for (std::size_t a = 0; a < rt; ++a) {
            for (std::size_t b = 0; b < rt; ++b) {
              for (std::size_t c = 0; c < rt; ++c) {
                const std::size_t idx = (a * rt + b) * rt + c;
                const double denom = f_occ - tr.eps_tno[a] - tr.eps_tno[b] - tr.eps_tno[c];
                const double rval = w_blocks[tid][idx] - denom * t3_blocks[tid][idx] - coup[idx];
                rsq += rval * rval;
                const double dt = rval / denom;
                dt3_packed[off + idx] = dt;
                t3_next[off + idx] = t3_blocks[tid][idx] + dt;
              }
            }
          }
        }

        result.triples_iterations = iter;
        const double rms = std::sqrt(rsq / static_cast<double>(t3_packed_len));
        if (rms < options.t1_tolerance) {
          t1_ok = true;
          break;
        }

        if (max_t1_diis > 0) {
          if (t1_diis_vecs.size() == max_t1_diis) {
            t1_diis_vecs.erase(t1_diis_vecs.begin());
            t1_diis_errs.erase(t1_diis_errs.begin());
          }
          t1_diis_vecs.push_back(t3_next);
          t1_diis_errs.push_back(std::move(dt3_packed));
          extrapolate_pulay_diis(t1_diis_vecs, t1_diis_errs, t3_next, empty_v, t3_packed_len, 0);
        }

        for (std::size_t tid = 0; tid < n_triples; ++tid) {
          const std::size_t rt = triples[tid].r_tno;
          if (rt == 0) continue;
          std::copy_n(t3_next.data() + t3_offsets[tid], rt * rt * rt, t3_blocks[tid].data());
        }
      }
      if (!t1_ok) {
        throw std::runtime_error("SparseDlpno iterative (T1) failed to converge");
      }

      double e_t1 = 0.0;
#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda && n_triples > 0) {
        std::vector<double> t_energies(n_triples, 0.0);
        std::vector<SparseCudaTriplesSpinEnergyVjpItem> e_items;
        e_items.reserve(n_triples);
        for (std::size_t tid = 0; tid < n_triples; ++tid) {
          const auto& tr = triples[tid];
          if (tr.r_tno == 0) continue;
          e_items.push_back(SparseCudaTriplesSpinEnergyVjpItem{
              .rt = tr.r_tno,
              .bar_energy = 0.0,
              .t3 = t3_blocks[tid].data(),
              .v3 = v_blocks[tid].data(),
              .energy_out = &t_energies[tid],
              .bar_t3_out = nullptr,
              .bar_v3_out = nullptr,
          });
        }
        stats.contraction_flops += run_sparse_dlpno_triples_spin_energy_batch_cuda(
            e_items, options.device_memory_budget_bytes, ccsd_cuda_ctx, &fwd_cuda_tel);
        for (std::size_t tid = 0; tid < n_triples; ++tid) {
          auto& tr = triples[tid];
          if (tr.r_tno == 0) continue;
          e_t1 += tr.mult * tr.w_trip * t_energies[tid];
          if (options.compute_forces) {
            tr.w_block = std::move(w_blocks[tid]);
            tr.v_block = std::move(v_blocks[tid]);
            tr.t3_block = std::move(t3_blocks[tid]);
          }
        }
      } else
#endif
      {
        for (std::size_t tid = 0; tid < n_triples; ++tid) {
          auto& tr = triples[tid];
          if (tr.r_tno == 0) continue;
          e_t1 += tr.mult * tr.w_trip *
                  spin_adapted_triple_energy(t3_blocks[tid], v_blocks[tid], tr.r_tno);
          if (options.compute_forces) {
            tr.w_block = std::move(w_blocks[tid]);
            tr.v_block = std::move(v_blocks[tid]);
            tr.t3_block = std::move(t3_blocks[tid]);
          }
        }
      }
      result.triples_energy = e_t1;
    }

    timing.triples_sec = elapsed_sec(t_trip_start, Clock::now());
  }
}

}  // namespace generativeqc::local_cc::sparse_detail
