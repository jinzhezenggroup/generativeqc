#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "f12/generated_smooth_sparse_cc_cpu.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_sparse_internal.hpp"

namespace generativeqc::local_cc::sparse_detail {
namespace {

using namespace detail;
static constexpr std::size_t kInvalidSlot = std::numeric_limits<std::size_t>::max();
static std::atomic<std::uint64_t> g_next_cuda_bvv_gen{1};

void ensure_arena(std::vector<double>& arena, std::size_t required) {
  if (arena.size() < required) arena.resize(required, 0.0);
}

const double* fit_l_ptr(const LocalFitFactor& f, const SmoothDfRhfRef& ref) noexcept {
  return f.use_ref_w_metric ? ref.w_metric.data() : f.l_fit.data();
}

double pair_cc_weight_of(const SparsePair& sp, const SparseDlpnoOptions& options) noexcept {
  return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
}

void build_coupled_t2_local(const SparsePair& sp, const SparseDlpnoOptions& options,
                            std::vector<double>& out) {
  const std::size_t r = sp.r_pno;
  out.assign(r * r, 0.0);
  const double w_p = pair_cc_weight_of(sp, options);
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
}

void build_self_weighted_t2_local(const SparsePair& sp, const SparseDlpnoOptions& options,
                                  std::vector<double>& out) {
  const std::size_t r = sp.r_pno;
  out.assign(r * r, 0.0);
  if (r == 0) return;
  if (options.mode == SmoothPnoMode::SmoothQuintic) {
    for (std::size_t a = 0; a < r; ++a) {
      const double wa = sp.w_pno[a];
      for (std::size_t b = 0; b < r; ++b) {
        out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
      }
    }
  } else {
    out = sp.t2_pno;
  }
}

/** Gather H(active_aux, o, :) [m, nbf] from local_3c cache, with exact sparse-overlap fallback if
 *  any (o, s) slot was not pre-registered. */
void gather_h_orb_full(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
                       const std::vector<std::vector<double>>& orb_half_ao,
                       const std::vector<std::size_t>& orb_aux_slot, std::size_t o,
                       const std::vector<std::size_t>& active_aux, std::vector<double>& h_out,
                       std::size_t& flops_acc) {
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t m = active_aux.size();
  h_out.assign(m * nbf, 0.0);
  if (m == 0) return;
  const std::size_t* slot_row = orb_aux_slot.data() + o * naux;
  const auto& h_orb = orb_half_ao[o];
  const double* l_col = ctx.l_occ_cols.data() + o * nbf;
  for (std::size_t q = 0; q < m; ++q) {
    const std::size_t s = active_aux[q];
    const std::size_t slot = slot_row[s];
    double* dst = h_out.data() + q * nbf;
    if (slot != kInvalidSlot) {
      std::copy_n(h_orb.data() + slot * nbf, nbf, dst);
    } else {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double acc = 0.0;
        const std::size_t row_off = mu * nbf;
        for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
          acc += ref.df.three_center[(row_off + nu) * naux + s] * l_col[nu];
        }
        dst[mu] = acc;
        flops_acc += 2 * ctx.ao_ovlp_nbrs[mu].size();
      }
    }
  }
}

/** Gather H(active_aux, o, ao_cols) [m, d_cols]. */
void gather_h_orb_cols(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
                       const std::vector<std::vector<double>>& orb_half_ao,
                       const std::vector<std::size_t>& orb_aux_slot, std::size_t o,
                       const std::vector<std::size_t>& active_aux,
                       const std::vector<std::size_t>& ao_cols, std::vector<double>& h_out,
                       std::size_t& flops_acc) {
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t m = active_aux.size();
  const std::size_t nc = ao_cols.size();
  h_out.assign(m * nc, 0.0);
  if (m == 0 || nc == 0) return;
  const std::size_t* slot_row = orb_aux_slot.data() + o * naux;
  const auto& h_orb = orb_half_ao[o];
  const double* l_col = ctx.l_occ_cols.data() + o * nbf;
  for (std::size_t q = 0; q < m; ++q) {
    const std::size_t s = active_aux[q];
    const std::size_t slot = slot_row[s];
    double* dst = h_out.data() + q * nc;
    if (slot != kInvalidSlot) {
      const double* src = h_orb.data() + slot * nbf;
      for (std::size_t c = 0; c < nc; ++c) dst[c] = src[ao_cols[c]];
    } else {
      for (std::size_t c = 0; c < nc; ++c) {
        const std::size_t mu = ao_cols[c];
        double acc = 0.0;
        const std::size_t row_off = mu * nbf;
        for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
          acc += ref.df.three_center[(row_off + nu) * naux + s] * l_col[nu];
        }
        dst[c] = acc;
        flops_acc += 2 * ctx.ao_ovlp_nbrs[mu].size();
      }
    }
  }
}

/** Deferred O(N) reverse accumulator for local_3c half-transformed H(s, o, mu), per-orbital
 *  local-fit factors, and per-pair local-fit factors. Flushed in ONE aux-outer BLAS-3 sweep! */
struct DeferredLocal3cCotangents {
  std::size_t nbf{0};
  std::size_t n_occ{0};
  std::size_t naux{0};
  std::size_t n_pairs{0};
  std::vector<std::vector<double>> bar_h_occ;
  std::vector<std::vector<unsigned char>> bar_h_touched;
  std::vector<std::vector<double>> bar_l_fit_orb;
  std::vector<unsigned char> orb_fit_touched;
  std::vector<std::vector<double>> bar_l_fit_pair;
  std::vector<unsigned char> pair_fit_touched;

  void init(std::size_t nbf_in, std::size_t n_occ_in, std::size_t naux_in,
            const std::vector<std::vector<double>>& orb_half_ao, const SparseLocalCcContext& ctx,
            const std::vector<SparsePair>& pairs) {
    nbf = nbf_in;
    n_occ = n_occ_in;
    naux = naux_in;
    n_pairs = pairs.size();
    bar_h_occ.resize(n_occ);
    bar_h_touched.resize(n_occ);
    for (std::size_t o = 0; o < n_occ; ++o) {
      const std::size_t sz = orb_half_ao[o].size();
      bar_h_occ[o].assign(sz, 0.0);
      bar_h_touched[o].assign(nbf > 0 ? (sz / nbf) : 0, 0);
    }
    bar_l_fit_orb.resize(n_occ);
    orb_fit_touched.assign(n_occ, 0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      const std::size_t mk = ctx.orb_fit[k].active_aux.size();
      bar_l_fit_orb[k].assign(mk * mk, 0.0);
    }
    bar_l_fit_pair.resize(n_pairs);
    pair_fit_touched.assign(n_pairs, 0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t mp = pairs[pid].fit.active_aux.size();
      bar_l_fit_pair[pid].assign(mp * mp, 0.0);
    }
  }

  /** Accumulate bar_h [m, nbf] into deferred bar_h_occ (or direct fallback if uncached). */
  void add_bar_h_full(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
                      const std::vector<std::size_t>& orb_aux_slot, std::size_t o,
                      const std::vector<std::size_t>& active_aux, const double* bar_h,
                      SparseOrbitalDomainCotangents& cot, std::size_t& flops_acc) {
    const std::size_t m = active_aux.size();
    if (m == 0) return;
    const std::size_t* slot_row = orb_aux_slot.data() + o * naux;
    auto& bh = bar_h_occ[o];
    auto& bt = bar_h_touched[o];
    const double* l_col = ctx.l_occ_cols.data() + o * nbf;
    for (std::size_t q = 0; q < m; ++q) {
      const std::size_t s = active_aux[q];
      const std::size_t slot = slot_row[s];
      const double* src = bar_h + q * nbf;
      if (slot != kInvalidSlot) {
        double* dst = bh.data() + slot * nbf;
        for (std::size_t mu = 0; mu < nbf; ++mu) dst[mu] += src[mu];
        bt[slot] = 1;
      } else {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double bm = src[mu];
          if (bm == 0.0) continue;
          const std::size_t row_off = mu * nbf;
          for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
            cot.bar_l_occ[nu * n_occ + o] += bm * ref.df.three_center[(row_off + nu) * naux + s];
            cot.bar_3c_ao_extra[(row_off + nu) * naux + s] += bm * l_col[nu];
          }
          flops_acc += 4 * ctx.ao_ovlp_nbrs[mu].size();
        }
      }
    }
  }

  /** Accumulate bar_h_cols [m, nc] on subset ao_cols into deferred bar_h_occ. */
  void add_bar_h_cols(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
                      const std::vector<std::size_t>& orb_aux_slot, std::size_t o,
                      const std::vector<std::size_t>& active_aux,
                      const std::vector<std::size_t>& ao_cols, const double* bar_h_cols,
                      SparseOrbitalDomainCotangents& cot, std::size_t& flops_acc) {
    const std::size_t m = active_aux.size();
    const std::size_t nc = ao_cols.size();
    if (m == 0 || nc == 0) return;
    const std::size_t* slot_row = orb_aux_slot.data() + o * naux;
    auto& bh = bar_h_occ[o];
    auto& bt = bar_h_touched[o];
    const double* l_col = ctx.l_occ_cols.data() + o * nbf;
    for (std::size_t q = 0; q < m; ++q) {
      const std::size_t s = active_aux[q];
      const std::size_t slot = slot_row[s];
      const double* src = bar_h_cols + q * nc;
      if (slot != kInvalidSlot) {
        double* dst = bh.data() + slot * nbf;
        for (std::size_t c = 0; c < nc; ++c) dst[ao_cols[c]] += src[c];
        bt[slot] = 1;
      } else {
        for (std::size_t c = 0; c < nc; ++c) {
          const double bm = src[c];
          if (bm == 0.0) continue;
          const std::size_t mu = ao_cols[c];
          const std::size_t row_off = mu * nbf;
          for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
            cot.bar_l_occ[nu * n_occ + o] += bm * ref.df.three_center[(row_off + nu) * naux + s];
            cot.bar_3c_ao_extra[(row_off + nu) * naux + s] += bm * l_col[nu];
          }
          flops_acc += 4 * ctx.ao_ovlp_nbrs[mu].size();
        }
      }
    }
  }

  /** Flush all deferred bar_h_occ, bar_l_fit_orb, and bar_l_fit_pair cotangents into cot! */
  void flush(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
             const std::vector<std::size_t>& orb_aux_slot, const std::vector<SparsePair>& pairs,
             const std::vector<int>& aux_atoms, const std::vector<double>& w_fit_atom,
             std::size_t n_atoms, SparseOrbitalDomainCotangents& cot,
             const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc) {
    // 1. Single aux-outer BLAS-3 sweep for all deferred H(s, o, mu) cotangents!
    std::vector<double> ao_slice(nbf * nbf, 0.0);
    std::vector<double> bar_ao(nbf * nbf, 0.0);
    std::vector<std::size_t> orbs;
    orbs.reserve(n_occ);
    for (std::size_t s = 0; s < naux; ++s) {
      orbs.clear();
      for (std::size_t o = 0; o < n_occ; ++o) {
        const std::size_t slot = orb_aux_slot[o * naux + s];
        if (slot != kInvalidSlot && bar_h_touched[o][slot]) orbs.push_back(o);
      }
      if (orbs.empty()) continue;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
        }
      }
      const std::size_t ko = orbs.size();
      std::vector<double> u_mat(nbf * ko, 0.0), l_mat(nbf * ko, 0.0), h_nu(nbf * ko, 0.0);
      for (std::size_t c = 0; c < ko; ++c) {
        const std::size_t o = orbs[c];
        const std::size_t slot = orb_aux_slot[o * naux + s];
        const double* bh = bar_h_occ[o].data() + slot * nbf;
        const double* lo = ctx.l_occ_cols.data() + o * nbf;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          u_mat[mu * ko + c] = bh[mu];
          l_mat[mu * ko + c] = lo[mu];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, ko, nbf, ao_slice.data(), u_mat.data(), h_nu.data(), 1.0, 0.0,
                       plan);
      for (std::size_t c = 0; c < ko; ++c) {
        const std::size_t o = orbs[c];
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          cot.bar_l_occ[nu * n_occ + o] += h_nu[nu * ko + c];
        }
      }
      tensor::cpu_gemm('N', 'T', nbf, nbf, ko, u_mat.data(), l_mat.data(), bar_ao.data(), 1.0, 0.0,
                       plan);
      for (std::size_t mn = 0; mn < nbf * nbf; ++mn) {
        cot.bar_3c_ao_extra[mn * naux + s] += bar_ao[mn];
      }
      flops_acc += 4 * nbf * nbf * ko;
    }

    // 2. Pull back per-orbital local-fit factors!
    std::vector<double> bar_w_act;
    for (std::size_t k = 0; k < n_occ; ++k) {
      if (!orb_fit_touched[k] || ctx.orb_fit[k].active_aux.empty()) continue;
      pullback_local_fit_factor(ctx.orb_fit[k], naux, bar_l_fit_orb[k], cot.bar_j_ao_extra,
                                cot.bar_w_metric_extra, cot.bar_p_proj_extra, cot.bar_j_kept_extra,
                                bar_w_act, plan, flops_acc);
      for (std::size_t a = 0; a < ctx.orb_fit[k].active_aux.size(); ++a) {
        const std::size_t p = ctx.orb_fit[k].active_aux[a];
        const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
        cot.bar_w_fit_atom[k * n_atoms + atom] += bar_w_act[a];
      }
    }

    // 3. Pull back per-pair local-fit factors!
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      if (!pair_fit_touched[pid] || pairs[pid].fit.active_aux.empty()) continue;
      const auto& sp = pairs[pid];
      pullback_local_fit_factor(sp.fit, naux, bar_l_fit_pair[pid], cot.bar_j_ao_extra,
                                cot.bar_w_metric_extra, cot.bar_p_proj_extra, cot.bar_j_kept_extra,
                                bar_w_act, plan, flops_acc);
      for (std::size_t a = 0; a < sp.fit.active_aux.size(); ++a) {
        const std::size_t p = sp.fit.active_aux[a];
        const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
        const double wi = w_fit_atom[sp.i * n_atoms + atom];
        const double wj = w_fit_atom[sp.j * n_atoms + atom];
        const double bw = bar_w_act[a];
        cot.bar_w_fit_atom[sp.i * n_atoms + atom] += bw * (1.0 - wj);
        cot.bar_w_fit_atom[sp.j * n_atoms + atom] += bw * (1.0 - wi);
      }
    }
  }
};

/** Helper: compute h_t1[q, mu] = sum_{nu in ovlp(mu)} (mu nu | active_aux[q]) * t1_vec[nu]
 *  using exact AO-pair overlap sparsity (skipping |t1_vec[nu]| <= 1e-15). */
void add_h_t1_sparse(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
                     const std::vector<std::size_t>& active_aux, const double* t1_vec,
                     double* h_out, std::size_t& flops_acc) {
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t m = active_aux.size();
  if (m == 0) return;
  for (std::size_t nu = 0; nu < nbf; ++nu) {
    const double tv = t1_vec[nu];
    if (std::abs(tv) <= 1.0e-15) continue;
    for (std::size_t mu : ctx.ao_ovlp_nbrs[nu]) {
      const double* src = ref.df.three_center.data() + (mu * nbf + nu) * naux;
      for (std::size_t q = 0; q < m; ++q) {
        h_out[q * nbf + mu] += src[active_aux[q]] * tv;
      }
    }
    flops_acc += 2 * m * ctx.ao_ovlp_nbrs[nu].size();
  }
}

/** Exact reverse of add_h_t1_sparse into bar_t1_vec [nbf] and optional cot.bar_3c_ao_extra!
 *  Iterates only over nonzero AO columns mu of bar_h (strictly O(1) on saturated chains). */
void pullback_h_t1_sparse(const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
                          const std::vector<std::size_t>& active_aux, const double* t1_vec,
                          const double* bar_h, bool need_integral_vjp, bool t1_nonzero,
                          double* bar_t1_vec, SparseOrbitalDomainCotangents* cot_out,
                          std::size_t& flops_acc) {
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t m = active_aux.size();
  if (m == 0) return;
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    double bmax = 0.0;
    for (std::size_t q = 0; q < m; ++q) bmax = std::max(bmax, std::abs(bar_h[q * nbf + mu]));
    if (bmax <= 1.0e-16) continue;
    const std::size_t row_off = mu * nbf;
    for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
      const double tv = t1_nonzero ? t1_vec[nu] : 0.0;
      const bool do_3c = need_integral_vjp && (std::abs(tv) > 1.0e-15);
      const std::size_t idx3 = (row_off + nu) * naux;
      const double* src = ref.df.three_center.data() + idx3;
      double* dst3 = do_3c ? (cot_out->bar_3c_ao_extra.data() + idx3) : nullptr;
      double acc_t1 = 0.0;
      for (std::size_t q = 0; q < m; ++q) {
        const double bh = bar_h[q * nbf + mu];
        const std::size_t s = active_aux[q];
        acc_t1 += bh * src[s];
        if (do_3c) dst3[s] += bh * tv;
      }
      bar_t1_vec[nu] += acc_t1;
      flops_acc += (do_3c ? 4 : 2) * m;
    }
  }
}

}  // namespace

SparseLocalCcContext build_sparse_local_cc_context(
    const SmoothDfRhfRef& ref, const std::vector<double>& l_occ, const std::vector<double>& c_vir,
    const std::vector<double>& w_fit_atom, const std::vector<int>& aux_atoms,
    const SparseRetainedMetricSubspace& retained_sub, const std::vector<SparsePair>& pairs,
    const std::vector<std::size_t>& cc_pair_lookup,
    const std::vector<std::vector<std::size_t>>& cc_neighbors,
    const std::vector<std::vector<std::size_t>>& two_hop_neighbors,
    const std::vector<std::vector<std::size_t>>& overlapping_pairs, bool use_ao_ring,
    const std::vector<std::vector<std::size_t>>& ao_pno_u,
    const std::vector<std::vector<std::size_t>>& precomputed_ao_ovlp_nbrs,
    const SparseDlpnoOptions& options, std::vector<std::vector<std::size_t>>& req_aux_for_occ_out,
    std::size_t& flops_acc) {
  const auto& plan = options.linalg_plan;
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t n_occ = l_occ.size() / nbf;
  const std::size_t n_atoms = (n_occ > 0) ? (w_fit_atom.size() / n_occ) : 0;
  const std::size_t n_vir = c_vir.size() / nbf;
  const std::size_t n_pairs = pairs.size();

  SparseLocalCcContext ctx{};
  ctx.l_occ_cols.assign(n_occ * nbf, 0.0);
  for (std::size_t o = 0; o < n_occ; ++o) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      ctx.l_occ_cols[o * nbf + mu] = l_occ[mu * n_occ + o];
    }
  }

  // 1. Exact AO-pair overlap adjacency (reused from Gaussian-screened O(N) setup).
  ctx.ao_ovlp_nbrs = precomputed_ao_ovlp_nbrs;

  // 2. Per-orbital smooth local-fit factors orb_fit[k] (from w_fit_atom[k, :]).
  ctx.orb_fit.resize(n_occ);
  std::vector<double> w_aux_k(naux, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t p = 0; p < naux; ++p) {
      w_aux_k[p] = w_fit_atom[k * n_atoms + static_cast<std::size_t>(aux_atoms[p])];
    }
    ctx.orb_fit[k] = build_local_fit_factor(ref.df.metric, naux, w_aux_k, options.fit_gamma,
                                            /*enable_local_fitting=*/true, retained_sub, plan,
                                            /*allow_global_df_shortcut=*/false,
                                            /*record_reverse_cache=*/options.compute_forces);
  }

  // 3. Per-orbital auxiliary unions aux_union_k[k] = orb_fit[k] U union_{pairs touching k}
  // pair.fit.
  ctx.aux_union_k.resize(n_occ);
  ctx.aux_pos_k.assign(n_occ, std::vector<std::size_t>(naux, kInvalidSlot));
  std::vector<std::vector<unsigned char>> union_marks(n_occ, std::vector<unsigned char>(naux, 0));
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t s : ctx.orb_fit[k].active_aux) union_marks[k][s] = 1;
    for (std::size_t l : cc_neighbors[k]) {
      const std::size_t qid = cc_pair_lookup[k * n_occ + l];
      if (qid == kInvalidPair || pairs[qid].r_pno == 0) continue;
      for (std::size_t s : pairs[qid].fit.active_aux) union_marks[k][s] = 1;
    }
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    if (sp.r_pno == 0) continue;
    for (std::size_t s : sp.fit.active_aux) {
      union_marks[sp.i][s] = 1;
      union_marks[sp.j][s] = 1;
    }
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    ctx.aux_union_k[k].reserve(naux);
    for (std::size_t s = 0; s < naux; ++s) {
      if (union_marks[k][s]) {
        ctx.aux_pos_k[k][s] = ctx.aux_union_k[k].size();
        ctx.aux_union_k[k].push_back(s);
      }
    }
  }

  // 4. Per-pair AO-basis PNOs c_pno_ao[pid] = c_vir * q_pno and active AO lists ao_pno[pid].
  ctx.c_pno_ao.resize(n_pairs);
  ctx.ao_pno.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    if (sp.r_pno == 0) continue;
    ctx.c_pno_ao[pid].assign(nbf * sp.r_pno, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, sp.r_pno, n_vir, c_vir.data(), sp.q_pno.data(),
                     ctx.c_pno_ao[pid].data(), 1.0, 0.0, plan);
    flops_acc += 2 * nbf * sp.r_pno * n_vir;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      double rmax = 0.0;
      for (std::size_t a = 0; a < sp.r_pno; ++a) {
        rmax = std::max(rmax, std::abs(ctx.c_pno_ao[pid][mu * sp.r_pno + a]));
      }
      if (rmax > 1.0e-10) ctx.ao_pno[pid].push_back(mu);
    }
  }

  // 5. Per-orbital local AO unions for Step 4.3 (ao_k_cc) and Step 4.4e (ao_k_exch, u_k_exch).
  ctx.ao_k_cc.resize(n_occ);
  ctx.ao_k_exch.resize(n_occ);
  ctx.ao_rho_k_exch.resize(n_occ);
  ctx.u_k_exch.resize(use_ao_ring ? n_occ : 0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    std::vector<unsigned char> m_cc(nbf, 0), m_ex(nbf, 0), m_u(nbf, 0);
    for (std::size_t l : cc_neighbors[k]) {
      const std::size_t qid = cc_pair_lookup[k * n_occ + l];
      if (qid == kInvalidPair || pairs[qid].r_pno == 0) continue;
      for (std::size_t mu : ctx.ao_pno[qid]) {
        m_cc[mu] = 1;
        m_ex[mu] = 1;
      }
      if (use_ao_ring) {
        for (std::size_t mu : ao_pno_u[qid]) m_u[mu] = 1;
      }
    }
    for (std::size_t j : two_hop_neighbors[k]) {
      for (std::size_t l : cc_neighbors[j]) {
        const std::size_t qid = cc_pair_lookup[j * n_occ + l];
        if (qid == kInvalidPair || pairs[qid].r_pno == 0) continue;
        for (std::size_t mu : ctx.ao_pno[qid]) m_ex[mu] = 1;
        if (use_ao_ring) {
          for (std::size_t mu : ao_pno_u[qid]) m_u[mu] = 1;
        }
      }
      for (std::size_t i : cc_neighbors[j]) {
        const std::size_t pid_ik = cc_pair_lookup[i * n_occ + k];
        const std::size_t pid_ij = cc_pair_lookup[i * n_occ + j];
        if (pid_ik != kInvalidPair && pairs[pid_ik].r_pno > 0) {
          for (std::size_t mu : ctx.ao_pno[pid_ik]) m_ex[mu] = 1;
          if (use_ao_ring) {
            for (std::size_t mu : ao_pno_u[pid_ik]) m_u[mu] = 1;
          }
        }
        if (pid_ij != kInvalidPair && pairs[pid_ij].r_pno > 0) {
          for (std::size_t mu : ctx.ao_pno[pid_ij]) m_ex[mu] = 1;
          if (use_ao_ring) {
            for (std::size_t mu : ao_pno_u[pid_ij]) m_u[mu] = 1;
          }
        }
      }
    }
    std::vector<unsigned char> m_rho(nbf, 0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (m_cc[mu]) ctx.ao_k_cc[k].push_back(mu);
      if (m_ex[mu]) {
        ctx.ao_k_exch[k].push_back(mu);
        m_rho[mu] = 1;
        for (std::size_t rho : ctx.ao_ovlp_nbrs[mu]) m_rho[rho] = 1;
      }
      if (use_ao_ring && m_u[mu]) ctx.u_k_exch[k].push_back(mu);
    }
    for (std::size_t rho = 0; rho < nbf; ++rho) {
      if (m_rho[rho]) ctx.ao_rho_k_exch[k].push_back(rho);
    }
  }

  // 6. Register all required local_3c (occ, aux) slots for Stage 4 in one pass!
  req_aux_for_occ_out.assign(n_occ, {});
  std::vector<unsigned char> seen(n_occ * naux, 0);
  auto mark_req = [&](std::size_t o, const std::vector<std::size_t>& aux_list) {
    unsigned char* row = seen.data() + o * naux;
    auto& dst = req_aux_for_occ_out[o];
    for (std::size_t s : aux_list) {
      if (!row[s]) {
        row[s] = 1;
        dst.push_back(s);
      }
    }
  };
  for (std::size_t k = 0; k < n_occ; ++k) {
    mark_req(k, ctx.orb_fit[k].active_aux);
    mark_req(k, ctx.aux_union_k[k]);
    for (std::size_t l : cc_neighbors[k]) mark_req(l, ctx.aux_union_k[k]);
    for (std::size_t j : two_hop_neighbors[k]) {
      for (std::size_t l : cc_neighbors[j]) mark_req(l, ctx.orb_fit[k].active_aux);
    }
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    if (sp.r_pno == 0 || sp.fit.active_aux.empty()) continue;
    mark_req(sp.i, sp.fit.active_aux);
    mark_req(sp.j, sp.fit.active_aux);
    for (std::size_t qid : overlapping_pairs[pid]) {
      mark_req(pairs[qid].i, sp.fit.active_aux);
      mark_req(pairs[qid].j, sp.fit.active_aux);
    }
  }

  std::size_t bytes = ctx.l_occ_cols.size() * sizeof(double);
  for (const auto& f : ctx.orb_fit) bytes += f.l_fit.size() * sizeof(double);
  for (const auto& v : ctx.c_pno_ao) bytes += v.size() * sizeof(double);
  ctx.total_bytes = bytes;
  return ctx;
}

void populate_sparse_local_cc_static_caches(
    const SmoothDfRhfRef& ref, const std::vector<std::vector<double>>& orb_half_ao,
    const std::vector<std::size_t>& orb_aux_slot, const std::vector<double>& f_loc,
    const std::vector<SparsePair>& pairs,
    const std::vector<std::vector<std::size_t>>& overlapping_pairs,
    const std::vector<std::vector<std::size_t>>& cc_neighbors,
    const std::vector<std::vector<std::size_t>>& two_hop_neighbors,
    const SparseDlpnoOptions& options, SparseLocalCcContext& ctx, std::size_t& flops_acc) {
  const auto& plan = options.linalg_plan;
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t n_occ = ctx.orb_fit.size();
  const std::size_t n_pairs = pairs.size();
  const std::size_t n_vir = ref.n_vir;
  const std::size_t n_mo = n_occ + n_vir;
  std::size_t extra_bytes = 0;
  ctx.cuda_static_bvv_generation = g_next_cuda_bvv_gen.fetch_add(1, std::memory_order_relaxed);

  // 0. Compact O(1) AO support lists for L_occ[:, o] and actual nonzero columns of H_o!
  //    Using actual max_slot |H_o[slot, mu]| > 1e-13 avoids 2-hop 1e-13 * 1e-15 = 1e-28 bloat!
  ctx.ao_occ.assign(n_occ, {});
  ctx.ao_h_orb.assign(n_occ, {});
  std::vector<std::vector<double>> h_orb_col_max(n_occ, std::vector<double>(nbf, 0.0));
  for (std::size_t o = 0; o < n_occ; ++o) {
    const double* lo = ctx.l_occ_cols.data() + o * nbf;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (std::abs(lo[mu]) > 1.0e-10) ctx.ao_occ[o].push_back(mu);
    }
    const auto& h_orb = orb_half_ao[o];
    const std::size_t n_slots = (nbf > 0) ? (h_orb.size() / nbf) : 0;
    if (n_slots > 0) {
      auto& col_max = h_orb_col_max[o];
      for (std::size_t sl = 0; sl < n_slots; ++sl) {
        const double* row = h_orb.data() + sl * nbf;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          col_max[mu] = std::max(col_max[mu], std::abs(row[mu]));
        }
      }
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (col_max[mu] > 1.0e-10) ctx.ao_h_orb[o].push_back(mu);
      }
    } else {
      std::vector<unsigned char> mark_h(nbf, 0);
      for (std::size_t mu : ctx.ao_occ[o]) {
        for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) mark_h[nu] = 1;
      }
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        if (mark_h[nu]) {
          ctx.ao_h_orb[o].push_back(nu);
          h_orb_col_max[o][nu] = 1.0;
        }
      }
    }
  }

  // 1. Compact g_h_k_sub[k] = (L_k^T * L_k) * H_k[:, ao_h_orb[k]] [mk, d_hk] (strictly O(1)!),
  //    plus legacy full g_h_k[k] scattered on ao_h_orb[k] for 4.1 & VJP.
  ctx.g_h_k.resize(n_occ);
  ctx.g_h_k_sub.resize(n_occ);
  ctx.ao_h_k.assign(n_occ, {});
  std::vector<double> h_k_sub, u_k_sub;
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& ofit = ctx.orb_fit[k];
    const std::size_t mk = ofit.active_aux.size();
    const auto& ao_hk = ctx.ao_h_orb[k];
    const std::size_t d_hk = ao_hk.size();
    ctx.ao_h_k[k] = ao_hk;
    if (mk == 0 || d_hk == 0) continue;
    const double* lk = fit_l_ptr(ofit, ref);
    gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, k, ofit.active_aux, ao_hk, h_k_sub,
                      flops_acc);
    u_k_sub.assign(mk * d_hk, 0.0);
    ctx.g_h_k_sub[k].assign(mk * d_hk, 0.0);
    tensor::cpu_gemm('N', 'N', mk, d_hk, mk, lk, h_k_sub.data(), u_k_sub.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', mk, d_hk, mk, lk, u_k_sub.data(), ctx.g_h_k_sub[k].data(), 1.0, 0.0,
                     plan);
    ctx.g_h_k[k].assign(mk * nbf, 0.0);
    for (std::size_t q = 0; q < mk; ++q) {
      const double* src = ctx.g_h_k_sub[k].data() + q * d_hk;
      double* dst = ctx.g_h_k[k].data() + q * nbf;
      for (std::size_t u = 0; u < d_hk; ++u) dst[ao_hk[u]] = src[u];
    }
    flops_acc += 4 * mk * mk * d_hk;
    extra_bytes += (ctx.g_h_k_sub[k].size() + ctx.g_h_k[k].size()) * sizeof(double);
  }

  // 2. s_c_pno[pid] = S_ao * C_pno_ao[pid] [nbf, r], ao_s_pno[pid], and f_vv0_pairs[pid].
  ctx.s_c_pno.resize(n_pairs);
  ctx.ao_s_pno.assign(n_pairs, {});
  ctx.f_vv0_pairs.resize(n_pairs);
  std::vector<double> f_vv_diag(n_vir, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    f_vv_diag[a] = f_loc[(n_occ + a) * n_mo + (n_occ + a)];
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    ctx.s_c_pno[pid].assign(nbf * r, 0.0);
    const auto& ao_p = ctx.ao_pno[pid];
    const std::size_t dp = ao_p.size();
    if (dp > 0) {
      std::vector<unsigned char> mark_s(nbf, 0);
      for (std::size_t nu : ao_p) {
        mark_s[nu] = 1;
        for (std::size_t mu : ctx.ao_ovlp_nbrs[nu]) mark_s[mu] = 1;
      }
      std::vector<std::size_t> cand_s;
      cand_s.reserve(dp * 2);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (mark_s[mu]) cand_s.push_back(mu);
      }
      const std::size_t ds = cand_s.size();
      std::vector<double> s_sub(ds * dp, 0.0), c_sub(dp * r, 0.0), sc_sub(ds * r, 0.0);
      for (std::size_t v = 0; v < dp; ++v) {
        std::copy_n(ctx.c_pno_ao[pid].data() + ao_p[v] * r, r, c_sub.data() + v * r);
      }
      for (std::size_t u = 0; u < ds; ++u) {
        const double* srow = ref.one_e.overlap.data() + cand_s[u] * nbf;
        double* drow = s_sub.data() + u * dp;
        for (std::size_t v = 0; v < dp; ++v) drow[v] = srow[ao_p[v]];
      }
      tensor::cpu_gemm('N', 'N', ds, r, dp, s_sub.data(), c_sub.data(), sc_sub.data(), 1.0, 0.0,
                       plan);
      flops_acc += 2 * ds * dp * r;
      for (std::size_t u = 0; u < ds; ++u) {
        const std::size_t mu = cand_s[u];
        const double* src = sc_sub.data() + u * r;
        double rmax = 0.0;
        for (std::size_t a = 0; a < r; ++a) rmax = std::max(rmax, std::abs(src[a]));
        std::copy_n(src, r, ctx.s_c_pno[pid].data() + mu * r);
        if (rmax > 1.0e-10) ctx.ao_s_pno[pid].push_back(mu);
      }
    }
    extra_bytes += ctx.s_c_pno[pid].size() * sizeof(double);
    ctx.f_vv0_pairs[pid].assign(r * r, 0.0);
    std::vector<double> f_q(n_vir * r, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double ea = f_vv_diag[a];
      const double* qrow = sp.q_pno.data() + a * r;
      double* drow = f_q.data() + a * r;
      for (std::size_t p = 0; p < r; ++p) drow[p] = ea * qrow[p];
    }
    tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), f_q.data(),
                     ctx.f_vv0_pairs[pid].data(), 1.0, 0.0, plan);
    flops_acc += 2 * n_vir * r * r;
    extra_bytes += ctx.f_vv0_pairs[pid].size() * sizeof(double);
  }

  // 3. Per-pair static b_ov_dress[pid] (for all ko whose ao_h_orb[ko] intersects ao_pno[pid]),
  //    b_ov_pair[pid] (mapped from b_ov_dress with zero extra GEMMs), and static
  //    b_oo0_pair_i/j[pid]!
  ctx.pair_occ_list.resize(n_pairs);
  ctx.pair_occ_pos.assign(n_pairs, std::vector<std::size_t>(n_occ, kInvalidSlot));
  ctx.b_ov_pair.resize(n_pairs);
  ctx.pair_bov_occ.resize(n_pairs);
  ctx.pair_bov_pos.assign(n_pairs, std::vector<std::size_t>(n_occ, kInvalidSlot));
  ctx.b_ov_dress.resize(n_pairs);
  ctx.pair_ao_ol.resize(n_pairs);
  ctx.b_oo0_pair_i.resize(n_pairs);
  ctx.b_oo0_pair_j.resize(n_pairs);
  std::vector<double> h_ko, e_ko;
  std::vector<double> pno_row_max(nbf, 0.0);
  std::vector<std::size_t> ao_inter;
  ao_inter.reserve(nbf);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (r == 0 || mp == 0) continue;
    const double* lp = fit_l_ptr(sp.fit, ref);

    // 3a. Compact O(1) pair_bov_occ[pid] via exact product bound max_q|H_ko[q,mu]| *
    // max_a|C_pno[mu,a]| > 1e-14!
    for (std::size_t mu : ctx.ao_pno[pid]) {
      double rmax = 0.0;
      const double* cp = ctx.c_pno_ao[pid].data() + mu * r;
      for (std::size_t a = 0; a < r; ++a) rmax = std::max(rmax, std::abs(cp[a]));
      pno_row_max[mu] = rmax;
    }
    auto& bov_occ = ctx.pair_bov_occ[pid];
    auto& bov_pos = ctx.pair_bov_pos[pid];
    std::vector<std::vector<std::size_t>> bov_inter;
    for (std::size_t ko = 0; ko < n_occ; ++ko) {
      ao_inter.clear();
      const auto& hmax_ko = h_orb_col_max[ko];
      for (std::size_t mu : ctx.ao_h_orb[ko]) {
        if (hmax_ko[mu] * pno_row_max[mu] > 1.0e-14) ao_inter.push_back(mu);
      }
      if (!ao_inter.empty()) {
        bov_pos[ko] = bov_occ.size();
        bov_occ.push_back(ko);
        bov_inter.push_back(ao_inter);
      }
    }
    for (std::size_t mu : ctx.ao_pno[pid]) pno_row_max[mu] = 0.0;

    const std::size_t n_bov = bov_occ.size();
    if (n_bov > 0) {
      ctx.b_ov_dress[pid].assign(n_bov * mp * r, 0.0);
      e_ko.assign(mp * r, 0.0);
      for (std::size_t idx = 0; idx < n_bov; ++idx) {
        const std::size_t ko = bov_occ[idx];
        const auto& inter = bov_inter[idx];
        const std::size_t di = inter.size();
        gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, ko, sp.fit.active_aux, inter, h_ko,
                          flops_acc);
        std::vector<double> c_sub(di * r, 0.0);
        for (std::size_t u = 0; u < di; ++u) {
          std::copy_n(ctx.c_pno_ao[pid].data() + inter[u] * r, r, c_sub.data() + u * r);
        }
        tensor::cpu_gemm('N', 'N', mp, r, di, h_ko.data(), c_sub.data(), e_ko.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'N', mp, r, mp, lp, e_ko.data(),
                         ctx.b_ov_dress[pid].data() + idx * mp * r, 1.0, 0.0, plan);
        flops_acc += 2 * mp * r * (di + mp);
      }
      extra_bytes += ctx.b_ov_dress[pid].size() * sizeof(double);
    }

    auto& occ_list = ctx.pair_occ_list[pid];
    auto& occ_pos = ctx.pair_occ_pos[pid];
    for (std::size_t qid : overlapping_pairs[pid]) {
      const auto& sq = pairs[qid];
      if (sq.r_pno == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
      if (occ_pos[sq.i] == kInvalidSlot) {
        occ_pos[sq.i] = occ_list.size();
        occ_list.push_back(sq.i);
      }
      if (occ_pos[sq.j] == kInvalidSlot) {
        occ_pos[sq.j] = occ_list.size();
        occ_list.push_back(sq.j);
      }
    }
    const std::size_t n_loc = occ_list.size();
    if (n_loc == 0) continue;
    ctx.b_ov_pair[pid].assign(n_loc * mp * r, 0.0);
    for (std::size_t idx = 0; idx < n_loc; ++idx) {
      const std::size_t bslot = bov_pos[occ_list[idx]];
      if (bslot != kInvalidSlot) {
        std::copy_n(ctx.b_ov_dress[pid].data() + bslot * mp * r, mp * r,
                    ctx.b_ov_pair[pid].data() + idx * mp * r);
      }
    }
    extra_bytes += ctx.b_ov_pair[pid].size() * sizeof(double);

    // Precompute static b_oo0_pair_i/j[pid] = L_p * (H_{i,j}[:, ao_ol] * L_sub[ao_ol, :])!
    std::vector<unsigned char> mark_ol(nbf, 0);
    for (std::size_t c = 0; c < n_loc; ++c) {
      for (std::size_t mu : ctx.ao_occ[occ_list[c]]) mark_ol[mu] = 1;
    }
    auto& ao_ol = ctx.pair_ao_ol[pid];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (mark_ol[mu]) ao_ol.push_back(mu);
    }
    const std::size_t d_ol = ao_ol.size();
    ctx.b_oo0_pair_i[pid].assign(mp * n_loc, 0.0);
    if (sp.i != sp.j) ctx.b_oo0_pair_j[pid].assign(mp * n_loc, 0.0);
    if (d_ol > 0) {
      std::vector<double> l_sub(d_ol * n_loc, 0.0), h_ol, e_oo0(mp * n_loc, 0.0);
      for (std::size_t c = 0; c < n_loc; ++c) {
        const double* lo = ctx.l_occ_cols.data() + occ_list[c] * nbf;
        for (std::size_t u = 0; u < d_ol; ++u) l_sub[u * n_loc + c] = lo[ao_ol[u]];
      }
      gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, sp.i, sp.fit.active_aux, ao_ol, h_ol,
                        flops_acc);
      tensor::cpu_gemm('N', 'N', mp, n_loc, d_ol, h_ol.data(), l_sub.data(), e_oo0.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', mp, n_loc, mp, lp, e_oo0.data(), ctx.b_oo0_pair_i[pid].data(), 1.0,
                       0.0, plan);
      flops_acc += 2 * mp * n_loc * (d_ol + mp);
      if (sp.i != sp.j) {
        gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, sp.j, sp.fit.active_aux, ao_ol, h_ol,
                          flops_acc);
        std::fill(e_oo0.begin(), e_oo0.end(), 0.0);
        tensor::cpu_gemm('N', 'N', mp, n_loc, d_ol, h_ol.data(), l_sub.data(), e_oo0.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', mp, n_loc, mp, lp, e_oo0.data(), ctx.b_oo0_pair_j[pid].data(),
                         1.0, 0.0, plan);
        flops_acc += 2 * mp * n_loc * (d_ol + mp);
      }
    }
    extra_bytes += (ctx.b_oo0_pair_i[pid].size() + ctx.b_oo0_pair_j[pid].size()) * sizeof(double);
  }

  // 3b. Per-orbital union of pair_occ_list across pairs touching orb o for once-per-orb 4.4c
  // e_oo_t1!
  ctx.orb_occ_nbrs.resize(n_occ);
  ctx.orb_occ_nbr_pos.assign(n_occ, std::vector<std::size_t>(n_occ, kInvalidSlot));
  ctx.orb_ao_occ_nbrs.resize(n_occ);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    if (ctx.pair_occ_list[pid].empty()) continue;
    auto add_for_orb = [&](std::size_t o) {
      auto& dst = ctx.orb_occ_nbrs[o];
      auto& pos = ctx.orb_occ_nbr_pos[o];
      for (std::size_t ko : ctx.pair_occ_list[pid]) {
        if (pos[ko] == kInvalidSlot) {
          pos[ko] = dst.size();
          dst.push_back(ko);
        }
      }
    };
    add_for_orb(sp.i);
    if (sp.i != sp.j) add_for_orb(sp.j);
  }
  for (std::size_t o = 0; o < n_occ; ++o) {
    std::vector<unsigned char> mark_ao(nbf, 0);
    for (std::size_t ko : ctx.orb_occ_nbrs[o]) {
      for (std::size_t mu : ctx.ao_occ[ko]) mark_ao[mu] = 1;
    }
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (mark_ao[mu]) ctx.orb_ao_occ_nbrs[o].push_back(mu);
    }
  }

  // 4. Per-orbital active l lists + static O(N) Step 4.4e caches (exch_e_kl, exch_g_kq, nz_pairs)!
  ctx.exch_l_list.resize(n_occ);
  ctx.exch_l_pos.assign(n_occ, std::vector<std::size_t>(n_occ, kInvalidSlot));
  ctx.exch_i_list.resize(n_occ);
  ctx.exch_i_offs.resize(n_occ);
  ctx.exch_i_pos.assign(n_occ, std::vector<std::size_t>(n_occ, kInvalidSlot));
  ctx.exch_i_rtot.assign(n_occ, 0);
  ctx.exch_e_kl.resize(n_occ);
  ctx.exch_g_qids.resize(n_occ);
  ctx.exch_g_qpos.assign(n_occ, std::vector<std::size_t>(n_pairs, kInvalidSlot));
  ctx.exch_g_kq.resize(n_occ);
  ctx.exch_nz_pairs_static.resize(n_occ);
  ctx.exch_ao_ik_static.resize(n_occ);
  ctx.exch_ao_rho_static.resize(n_occ);
  std::vector<std::size_t> cc_lookup(n_occ * n_occ, kInvalidPair);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    cc_lookup[pairs[pid].i * n_occ + pairs[pid].j] = pid;
    cc_lookup[pairs[pid].j * n_occ + pairs[pid].i] = pid;
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& ofit = ctx.orb_fit[k];
    const std::size_t mk = ofit.active_aux.size();
    const auto& ao_hk = ctx.ao_h_orb[k];
    const std::size_t d_hk = ao_hk.size();
    if (two_hop_neighbors[k].empty() || mk == 0 || d_hk == 0) continue;

    std::vector<unsigned char> need_l(n_occ, 0);
    for (std::size_t j : two_hop_neighbors[k]) {
      for (std::size_t l : cc_neighbors[j]) need_l[l] = 1;
    }
    auto& l_list = ctx.exch_l_list[k];
    auto& l_pos = ctx.exch_l_pos[k];
    for (std::size_t l = 0; l < n_occ; ++l) {
      if (need_l[l]) {
        l_pos[l] = l_list.size();
        l_list.push_back(l);
      }
    }

    // 4a. Pack all active i in cc_neighbors[k] -> exch_e_kl[k][ls] [mk, r_k_tot] = H_l * C_ik_all!
    std::size_t r_k_tot = 0;
    std::vector<double> cik_nu_max(nbf, 0.0);
    for (std::size_t i : cc_neighbors[k]) {
      const std::size_t pid_ik = cc_lookup[i * n_occ + k];
      if (pid_ik == kInvalidPair) continue;
      const auto& sp_ik = pairs[pid_ik];
      if (sp_ik.r_pno == 0 || pair_cc_weight_of(sp_ik, options) <= 0.0) continue;
      ctx.exch_i_pos[k][i] = ctx.exch_i_list[k].size();
      ctx.exch_i_list[k].push_back(i);
      ctx.exch_i_offs[k].push_back(r_k_tot);
      r_k_tot += sp_ik.r_pno;
      const double* cp = ctx.c_pno_ao[pid_ik].data();
      for (std::size_t nu : ctx.ao_pno[pid_ik]) {
        double rmax = cik_nu_max[nu];
        const double* row = cp + nu * sp_ik.r_pno;
        for (std::size_t a = 0; a < sp_ik.r_pno; ++a) rmax = std::max(rmax, std::abs(row[a]));
        cik_nu_max[nu] = rmax;
      }
    }
    ctx.exch_i_rtot[k] = r_k_tot;

    if (r_k_tot > 0) {
      ctx.exch_e_kl[k].resize(l_list.size());
      std::vector<double> h_l_sub;
      for (std::size_t ls = 0; ls < l_list.size(); ++ls) {
        const std::size_t l = l_list[ls];
        const auto& ao_hl = ctx.ao_h_orb[l];
        const auto& hmax_l = h_orb_col_max[l];
        std::vector<std::size_t> ao_inter_l;
        ao_inter_l.reserve(ao_hl.size());
        for (std::size_t mu : ao_hl) {
          if (hmax_l[mu] * cik_nu_max[mu] > 1.0e-14) ao_inter_l.push_back(mu);
        }
        ctx.exch_e_kl[k][ls].assign(mk * r_k_tot, 0.0);
        const std::size_t di = ao_inter_l.size();
        if (di == 0) continue;
        gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, l, ofit.active_aux, ao_inter_l,
                          h_l_sub, flops_acc);
        std::vector<double> c_all(di * r_k_tot, 0.0);
        for (std::size_t ii = 0; ii < ctx.exch_i_list[k].size(); ++ii) {
          const std::size_t pid_ik = cc_lookup[ctx.exch_i_list[k][ii] * n_occ + k];
          const std::size_t rik = pairs[pid_ik].r_pno;
          const std::size_t off = ctx.exch_i_offs[k][ii];
          const double* cp = ctx.c_pno_ao[pid_ik].data();
          for (std::size_t u = 0; u < di; ++u) {
            std::copy_n(cp + ao_inter_l[u] * rik, rik, c_all.data() + u * r_k_tot + off);
          }
        }
        tensor::cpu_gemm('N', 'N', mk, r_k_tot, di, h_l_sub.data(), c_all.data(),
                         ctx.exch_e_kl[k][ls].data(), 1.0, 0.0, plan);
        flops_acc += 2 * mk * r_k_tot * di;
        extra_bytes += ctx.exch_e_kl[k][ls].size() * sizeof(double);
      }
    }

    // 4b. Static g_jl = g_h_k_sub[k] * C_pno[qid][ao_hk, :] for each unique qid=(j,l) of orb k!
    std::vector<std::size_t> q_offs;
    std::size_t rl_tot = 0;
    for (std::size_t j : two_hop_neighbors[k]) {
      for (std::size_t l : cc_neighbors[j]) {
        const std::size_t qid = cc_lookup[j * n_occ + l];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        if (sq.r_pno == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
        if (ctx.exch_g_qpos[k][qid] == kInvalidSlot) {
          ctx.exch_g_qpos[k][qid] = ctx.exch_g_qids[k].size();
          ctx.exch_g_qids[k].push_back(qid);
          q_offs.push_back(rl_tot);
          rl_tot += sq.r_pno;
        }
      }
    }
    if (rl_tot > 0) {
      std::vector<double> c_q_all(d_hk * rl_tot, 0.0), g_q_all(mk * rl_tot, 0.0);
      for (std::size_t qi = 0; qi < ctx.exch_g_qids[k].size(); ++qi) {
        const std::size_t qid = ctx.exch_g_qids[k][qi];
        const std::size_t rl = pairs[qid].r_pno;
        const std::size_t off = q_offs[qi];
        const double* cp = ctx.c_pno_ao[qid].data();
        for (std::size_t u = 0; u < d_hk; ++u) {
          std::copy_n(cp + ao_hk[u] * rl, rl, c_q_all.data() + u * rl_tot + off);
        }
      }
      tensor::cpu_gemm('N', 'N', mk, rl_tot, d_hk, ctx.g_h_k_sub[k].data(), c_q_all.data(),
                       g_q_all.data(), 1.0, 0.0, plan);
      flops_acc += 2 * mk * rl_tot * d_hk;
      ctx.exch_g_kq[k].resize(ctx.exch_g_qids[k].size());
      for (std::size_t qi = 0; qi < ctx.exch_g_qids[k].size(); ++qi) {
        const std::size_t rl = pairs[ctx.exch_g_qids[k][qi]].r_pno;
        const std::size_t off = q_offs[qi];
        ctx.exch_g_kq[k][qi].assign(mk * rl, 0.0);
        for (std::size_t q = 0; q < mk; ++q) {
          std::copy_n(g_q_all.data() + q * rl_tot + off, rl, ctx.exch_g_kq[k][qi].data() + q * rl);
        }
        extra_bytes += mk * rl * sizeof(double);
      }
    }

    // 4c. Static exact product-bound bare exchange nz_pairs[k] (zero per-iter 3c filter scan!).
    std::vector<double> cik_used_max(nbf, 0.0);
    for (std::size_t j : two_hop_neighbors[k]) {
      for (std::size_t i : cc_neighbors[j]) {
        const std::size_t pid_ik = cc_lookup[i * n_occ + k];
        const std::size_t pid_ij = cc_lookup[i * n_occ + j];
        if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
        if (pairs[pid_ij].r_pno == 0 || pairs[pid_ik].r_pno == 0 ||
            pair_cc_weight_of(pairs[pid_ik], options) <= 0.0) {
          continue;
        }
        const std::size_t r_ik = pairs[pid_ik].r_pno;
        const double* cp = ctx.c_pno_ao[pid_ik].data();
        for (std::size_t nu : ctx.ao_pno[pid_ik]) {
          double rmax = cik_used_max[nu];
          const double* row = cp + nu * r_ik;
          for (std::size_t a = 0; a < r_ik; ++a) rmax = std::max(rmax, std::abs(row[a]));
          cik_used_max[nu] = rmax;
        }
      }
    }
    std::vector<unsigned char> mark_rho(nbf, 0);
    for (std::size_t nu = 0; nu < nbf; ++nu) {
      const double cmax = cik_used_max[nu];
      if (cmax <= 1.0e-13) continue;
      bool any_rho = false;
      for (std::size_t rho : ctx.ao_ovlp_nbrs[nu]) {
        const double* src = ref.df.three_center.data() + (rho * nbf + nu) * naux;
        double tmax = 0.0;
        for (std::size_t q = 0; q < mk; ++q)
          tmax = std::max(tmax, std::abs(src[ofit.active_aux[q]]));
        if (tmax * cmax <= 1.0e-14) continue;
        if (!any_rho) {
          ctx.exch_ao_ik_static[k].push_back(nu);
          any_rho = true;
        }
        mark_rho[rho] = 1;
        ctx.exch_nz_pairs_static[k].emplace_back(rho, nu);
      }
    }
    for (std::size_t rho = 0; rho < nbf; ++rho) {
      if (mark_rho[rho]) ctx.exch_ao_rho_static[k].push_back(rho);
    }
    ctx.exch_ao_ik_static[k].shrink_to_fit();
    extra_bytes += ctx.exch_nz_pairs_static[k].size() * sizeof(std::pair<std::size_t, std::size_t>);
  }
  ctx.exch_key_offsets.assign(n_occ, 0);
  std::size_t total_exch_keys = 0;
  for (std::size_t k = 0; k < n_occ; ++k) {
    ctx.exch_key_offsets[k] = total_exch_keys;
    total_exch_keys += ctx.exch_e_kl[k].size();
  }
  ctx.exch_total_keys = total_exch_keys;
  ctx.cuda_exch_e_generation = g_next_cuda_bvv_gen.fetch_add(1, std::memory_order_relaxed);

  // 5. Static precomputed g_ov_kp = g_h_k_sub[k] * C_pno[pid][ao_h_orb[k], :] + packed PNO overlap
  //    matrix fvv_s_all[k] [r_sum_k, r_tot] for batched BLAS-3 O(N) Step 4.3(3)!
  //    Inner dim is r_sum_k (~45, saturated at C8!) instead of m_ao_k (~150), cutting FLOPs 3.3x!
  ctx.fvv_k_pids.resize(n_occ);
  ctx.fvv_k_offs.resize(n_occ);
  ctx.fvv_k_rtot.assign(n_occ, 0);
  ctx.fvv_k_qids.resize(n_occ);
  ctx.fvv_k_qoffs.resize(n_occ);
  ctx.fvv_k_rsum.assign(n_occ, 0);
  ctx.fvv_s_all.resize(n_occ);
  ctx.fvv_g_ov_kp.resize(n_occ);
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& ofit = ctx.orb_fit[k];
    const std::size_t mk = ofit.active_aux.size();
    const auto& ao_hk = ctx.ao_h_orb[k];
    const std::size_t d_hk = ao_hk.size();
    if (mk == 0 || d_hk == 0) continue;
    std::vector<unsigned char> touched_p(n_pairs, 0);
    std::vector<std::size_t> cand_pids, cand_offs;
    std::size_t r_tot = 0;
    std::size_t r_sum = 0;
    for (std::size_t l : cc_neighbors[k]) {
      const std::size_t qid = cc_lookup[k * n_occ + l];
      if (qid == kInvalidPair) continue;
      const auto& sq = pairs[qid];
      if (sq.r_pno == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
      ctx.fvv_k_qids[k].push_back(qid);
      ctx.fvv_k_qoffs[k].push_back(r_sum);
      r_sum += sq.r_pno;
      for (std::size_t pid : overlapping_pairs[qid]) {
        if (pairs[pid].r_pno > 0 && !touched_p[pid]) {
          touched_p[pid] = 1;
          cand_pids.push_back(pid);
          cand_offs.push_back(r_tot);
          r_tot += pairs[pid].r_pno;
        }
      }
    }
    ctx.fvv_k_rsum[k] = r_sum;
    if (r_tot == 0 || r_sum == 0) continue;
    std::vector<double> c_all(d_hk * r_tot, 0.0), g_all(mk * r_tot, 0.0);
    for (std::size_t idx = 0; idx < cand_pids.size(); ++idx) {
      const std::size_t pid = cand_pids[idx];
      const std::size_t rp = pairs[pid].r_pno;
      const std::size_t off = cand_offs[idx];
      const double* cp = ctx.c_pno_ao[pid].data();
      for (std::size_t u = 0; u < d_hk; ++u) {
        std::copy_n(cp + ao_hk[u] * rp, rp, c_all.data() + u * r_tot + off);
      }
    }
    tensor::cpu_gemm('N', 'N', mk, r_tot, d_hk, ctx.g_h_k_sub[k].data(), c_all.data(), g_all.data(),
                     1.0, 0.0, plan);
    flops_acc += 2 * mk * r_tot * d_hk;
    std::size_t kept_rtot = 0;
    for (std::size_t idx = 0; idx < cand_pids.size(); ++idx) {
      const std::size_t pid = cand_pids[idx];
      const std::size_t rp = pairs[pid].r_pno;
      const std::size_t off = cand_offs[idx];
      std::vector<double> g_p(mk * rp, 0.0);
      double gmax = 0.0;
      for (std::size_t q = 0; q < mk; ++q) {
        const double* src = g_all.data() + q * r_tot + off;
        double* dst = g_p.data() + q * rp;
        for (std::size_t a = 0; a < rp; ++a) {
          dst[a] = src[a];
          gmax = std::max(gmax, std::abs(src[a]));
        }
      }
      if (gmax > 1.0e-13) {
        ctx.fvv_k_pids[k].push_back(pid);
        ctx.fvv_k_offs[k].push_back(kept_rtot);
        kept_rtot += rp;
        ctx.fvv_g_ov_kp[k].push_back(std::move(g_p));
        extra_bytes += mk * rp * sizeof(double);
      }
    }
    ctx.fvv_k_rtot[k] = kept_rtot;
    if (kept_rtot > 0) {
      const auto& ao_k = ctx.ao_k_cc[k];
      const std::size_t m_ao_k = ao_k.size();
      ctx.fvv_s_all[k].assign(r_sum * kept_rtot, 0.0);
      if (m_ao_k > 0) {
        std::vector<double> c_q_pack(m_ao_k * r_sum, 0.0), sc_p_pack(m_ao_k * kept_rtot, 0.0);
        for (std::size_t qi = 0; qi < ctx.fvv_k_qids[k].size(); ++qi) {
          const std::size_t qid = ctx.fvv_k_qids[k][qi];
          const std::size_t rq = pairs[qid].r_pno;
          const std::size_t qoff = ctx.fvv_k_qoffs[k][qi];
          const double* cq = ctx.c_pno_ao[qid].data();
          for (std::size_t u = 0; u < m_ao_k; ++u) {
            std::copy_n(cq + ao_k[u] * rq, rq, c_q_pack.data() + u * r_sum + qoff);
          }
        }
        for (std::size_t pi = 0; pi < ctx.fvv_k_pids[k].size(); ++pi) {
          const std::size_t pid = ctx.fvv_k_pids[k][pi];
          const std::size_t rp = pairs[pid].r_pno;
          const std::size_t poff = ctx.fvv_k_offs[k][pi];
          const double* scp = ctx.s_c_pno[pid].data();
          for (std::size_t u = 0; u < m_ao_k; ++u) {
            std::copy_n(scp + ao_k[u] * rp, rp, sc_p_pack.data() + u * kept_rtot + poff);
          }
        }
        tensor::cpu_gemm('T', 'N', r_sum, kept_rtot, m_ao_k, c_q_pack.data(), sc_p_pack.data(),
                         ctx.fvv_s_all[k].data(), 1.0, 0.0, plan);
        flops_acc += 2 * r_sum * kept_rtot * m_ao_k;
      }
      extra_bytes += ctx.fvv_s_all[k].size() * sizeof(double);
    }
  }
  ctx.total_bytes += extra_bytes;
}

double eval_sparse_local_cc_t1t1_energy(
    const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
    const std::vector<std::vector<double>>& orb_half_ao,
    const std::vector<std::size_t>& orb_aux_slot, const std::vector<double>& c_vir,
    const std::vector<SparsePair>& pairs, const std::vector<double>& t1,
    const SparseDlpnoOptions& options, std::vector<double>* de_dt1_out,
    SparseCcsdAdjointOut* pno_adj_out, SparseOrbitalDomainCotangents* cot_out,
    const std::vector<int>* aux_atoms, const std::vector<double>* w_fit_atom,
    std::size_t& flops_acc) {
  const auto& plan = options.linalg_plan;
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t n_vir = c_vir.size() / nbf;
  const std::size_t n_occ = (n_vir > 0) ? (t1.size() / n_vir) : 0;
  const std::size_t n_pairs = pairs.size();
  const bool do_grad = (de_dt1_out != nullptr);

  double max_t1 = 0.0;
  for (double v : t1) max_t1 = std::max(max_t1, std::abs(v));
  if (max_t1 <= 1.0e-15) return 0.0;

  std::vector<double> t1_ao(n_occ * nbf, 0.0);
  tensor::cpu_gemm('N', 'T', n_occ, nbf, n_vir, t1.data(), c_vir.data(), t1_ao.data(), 1.0, 0.0,
                   plan);
  flops_acc += 2 * n_occ * nbf * n_vir;

  std::vector<double> bar_t1_ao(do_grad ? (n_occ * nbf) : 0, 0.0);
  DeferredLocal3cCotangents def_cot;
  if (do_grad && cot_out != nullptr) {
    def_cot.init(nbf, n_occ, naux, orb_half_ao, ctx, pairs);
  }

  double e_t1t1 = 0.0;
  std::vector<double> h_i, h_j;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const double w_cc = pair_cc_weight_of(sp, options);
    const std::size_t mp = sp.fit.active_aux.size();
    if (w_cc <= 0.0 || mp == 0) continue;
    const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
    const double fac = mult * w_cc;
    const double* l_ptr = fit_l_ptr(sp.fit, ref);

    gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, sp.i, sp.fit.active_aux, h_i, flops_acc);
    if (sp.i != sp.j) {
      gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, sp.j, sp.fit.active_aux, h_j,
                        flops_acc);
    }
    const std::vector<double>& h_j_ref = (sp.i == sp.j) ? h_i : h_j;
    const double* ti = t1_ao.data() + sp.i * nbf;
    const double* tj = t1_ao.data() + sp.j * nbf;

    std::vector<double> e_ii(mp, 0.0), e_jj(mp, 0.0), e_ij(mp, 0.0), e_ji(mp, 0.0);
    tensor::cpu_gemv('N', mp, nbf, h_i.data(), ti, e_ii.data(), 1.0, 0.0, plan);
    if (sp.i == sp.j) {
      e_jj = e_ii;
      e_ij = e_ii;
      e_ji = e_ii;
    } else {
      tensor::cpu_gemv('N', mp, nbf, h_j_ref.data(), tj, e_jj.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('N', mp, nbf, h_i.data(), tj, e_ij.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('N', mp, nbf, h_j_ref.data(), ti, e_ji.data(), 1.0, 0.0, plan);
    }
    std::vector<double> v_ii(mp, 0.0), v_jj(mp, 0.0), v_ij(mp, 0.0), v_ji(mp, 0.0);
    tensor::cpu_gemv('N', mp, mp, l_ptr, e_ii.data(), v_ii.data(), 1.0, 0.0, plan);
    if (sp.i == sp.j) {
      v_jj = v_ii;
      v_ij = v_ii;
      v_ji = v_ii;
    } else {
      tensor::cpu_gemv('N', mp, mp, l_ptr, e_jj.data(), v_jj.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('N', mp, mp, l_ptr, e_ij.data(), v_ij.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('N', mp, mp, l_ptr, e_ji.data(), v_ji.data(), 1.0, 0.0, plan);
    }
    flops_acc += (sp.i == sp.j ? 2 : 8) * mp * (nbf + mp);

    double acc = 0.0;
    for (std::size_t q = 0; q < mp; ++q) {
      acc += 2.0 * v_ii[q] * v_jj[q] - v_ij[q] * v_ji[q];
    }
    e_t1t1 += fac * acc;

    if (do_grad) {
      if (pno_adj_out != nullptr && options.mode != SmoothPnoMode::FullCanonical) {
        pno_adj_out->bar_w_cc_pair[pid] += mult * acc;
      }
      std::vector<double> bv_ii(mp, 0.0), bv_jj(mp, 0.0), bv_ij(mp, 0.0), bv_ji(mp, 0.0);
      for (std::size_t q = 0; q < mp; ++q) {
        bv_ii[q] = fac * 2.0 * v_jj[q];
        bv_jj[q] = fac * 2.0 * v_ii[q];
        bv_ij[q] = -fac * v_ji[q];
        bv_ji[q] = -fac * v_ij[q];
      }
      std::vector<double> be_ii(mp, 0.0), be_jj(mp, 0.0), be_ij(mp, 0.0), be_ji(mp, 0.0);
      tensor::cpu_gemv('T', mp, mp, l_ptr, bv_ii.data(), be_ii.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('T', mp, mp, l_ptr, bv_jj.data(), be_jj.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('T', mp, mp, l_ptr, bv_ij.data(), be_ij.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('T', mp, mp, l_ptr, bv_ji.data(), be_ji.data(), 1.0, 0.0, plan);

      tensor::cpu_gemv('T', mp, nbf, h_i.data(), be_ii.data(), bar_t1_ao.data() + sp.i * nbf, 1.0,
                       1.0, plan);
      tensor::cpu_gemv('T', mp, nbf, h_j_ref.data(), be_ji.data(), bar_t1_ao.data() + sp.i * nbf,
                       1.0, 1.0, plan);
      tensor::cpu_gemv('T', mp, nbf, h_j_ref.data(), be_jj.data(), bar_t1_ao.data() + sp.j * nbf,
                       1.0, 1.0, plan);
      tensor::cpu_gemv('T', mp, nbf, h_i.data(), be_ij.data(), bar_t1_ao.data() + sp.j * nbf, 1.0,
                       1.0, plan);

      if (cot_out != nullptr) {
        auto& bl = def_cot.bar_l_fit_pair[pid];
        def_cot.pair_fit_touched[pid] = 1;
        for (std::size_t q = 0; q < mp; ++q) {
          for (std::size_t r = 0; r < mp; ++r) {
            bl[q * mp + r] +=
                bv_ii[q] * e_ii[r] + bv_jj[q] * e_jj[r] + bv_ij[q] * e_ij[r] + bv_ji[q] * e_ji[r];
          }
        }
        std::vector<double> bh_i(mp * nbf, 0.0);
        for (std::size_t q = 0; q < mp; ++q) {
          const double a1 = be_ii[q], a2 = be_ij[q];
          double* row = bh_i.data() + q * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) row[mu] = a1 * ti[mu] + a2 * tj[mu];
        }
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, sp.i, sp.fit.active_aux, bh_i.data(),
                               *cot_out, flops_acc);
        std::vector<double> bh_j(mp * nbf, 0.0);
        for (std::size_t q = 0; q < mp; ++q) {
          const double a1 = be_jj[q], a2 = be_ji[q];
          double* row = bh_j.data() + q * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) row[mu] = a1 * tj[mu] + a2 * ti[mu];
        }
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, sp.j, sp.fit.active_aux, bh_j.data(),
                               *cot_out, flops_acc);
      }
    }
  }

  if (do_grad) {
    tensor::cpu_gemm('N', 'N', n_occ, n_vir, nbf, bar_t1_ao.data(), c_vir.data(),
                     de_dt1_out->data(), 1.0, 1.0, plan);
    if (cot_out != nullptr) {
      tensor::cpu_gemm('T', 'N', nbf, n_vir, n_occ, bar_t1_ao.data(), t1.data(),
                       cot_out->bar_c_vir.data(), 1.0, 1.0, plan);
      const std::size_t n_atoms = (n_occ > 0) ? (w_fit_atom->size() / n_occ) : 0;
      def_cot.flush(ref, ctx, orb_aux_slot, pairs, *aux_atoms, *w_fit_atom, n_atoms, *cot_out, plan,
                    flops_acc);
    }
  }
  return e_t1t1;
}

void eval_sparse_local_cc_residual(
    const SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
    const std::vector<std::vector<double>>& orb_half_ao,
    const std::vector<std::size_t>& orb_aux_slot, const std::vector<double>& l_occ,
    const std::vector<double>& c_vir, const std::vector<double>& f_loc,
    const std::vector<SparsePair>& pairs, const std::vector<std::size_t>& cc_pair_lookup,
    const std::vector<std::vector<std::size_t>>& cc_neighbors,
    const std::vector<std::vector<std::size_t>>& two_hop_neighbors,
    const std::vector<std::vector<std::size_t>>& overlapping_pairs, bool use_ao_ring,
    const std::vector<std::vector<double>>& u_pno, const std::vector<double>& t1,
    const SparseDlpnoOptions& options, std::vector<double>& r1_out,
    std::vector<std::vector<double>>& r2_pno_out, std::vector<double>& f_oo_out,
    SparseDlpnoWorkStats* stats_out, std::size_t& flops_acc, SparseLocalCcForwardCache* cache_out
#if GENERATIVEQC_HAS_CUDA
    ,
    SparseCudaContext* cuda_ctx, SparseCudaTelemetry* fwd_cuda_tel
#endif
) {
  namespace sparse_aot = generativeqc::cc::smooth_sparse_cc_aot;
  const auto& plan = options.linalg_plan;
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t n_occ = l_occ.size() / nbf;
  const std::size_t n_vir = c_vir.size() / nbf;
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t n_pairs = pairs.size();

  if (stats_out != nullptr) {
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      stats_out->ccsd_max_active_aux =
          std::max(stats_out->ccsd_max_active_aux, pairs[pid].fit.active_aux.size());
      if (pid < overlapping_pairs.size()) {
        stats_out->ccsd_max_pno_overlap_neighbors =
            std::max(stats_out->ccsd_max_pno_overlap_neighbors, overlapping_pairs[pid].size());
      }
    }
  }

  double max_t1 = 0.0;
  for (double v : t1) max_t1 = std::max(max_t1, std::abs(v));
  const bool t1_nonzero = max_t1 > 1.0e-15;

  std::vector<double> aot_arena;

  // T1 in AO basis: t1_ao[k, mu] = sum_a t1[k, a] * c_vir[mu, a], lam_p_ao = L_occ^T + t1_ao.
  std::vector<double> t1_ao(n_occ * nbf, 0.0);
  if (t1_nonzero) {
    tensor::cpu_gemm('N', 'T', n_occ, nbf, n_vir, t1.data(), c_vir.data(), t1_ao.data(), 1.0, 0.0,
                     plan);
    flops_acc += 2 * n_occ * nbf * n_vir;
  }
  std::vector<double> lam_p_ao = ctx.l_occ_cols;
  if (t1_nonzero) {
    for (std::size_t u = 0; u < n_occ * nbf; ++u) lam_p_ao[u] += t1_ao[u];
  }

  // --------------------------------------------------------------------------------------------
  // Step 4.1: Local-fit T1-dressed Fock matrix F_t = L_bra^T F_loc L_ket + N_ao^T dF_ao M_ao.
  // Block-sparse assembly skips F_t[vv] (never read in CC; f_vv_pairs uses compact AO) unless
  // cache_out != nullptr (final converged snapshot for Lambda VJP).
  // --------------------------------------------------------------------------------------------
  const bool need_full_ft = (cache_out != nullptr);
  std::vector<double> l_bra(need_full_ft ? (n_mo * n_mo) : 0, 0.0);
  std::vector<double> l_ket(need_full_ft ? (n_mo * n_mo) : 0, 0.0);
  std::vector<double> f_t = f_loc;
  if (need_full_ft) {
    for (std::size_t r = 0; r < n_mo; ++r) {
      l_bra[r * n_mo + r] = 1.0;
      l_ket[r * n_mo + r] = 1.0;
    }
    if (t1_nonzero) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          l_bra[i * n_mo + (n_occ + a)] = -t1[i * n_vir + a];
          l_ket[(n_occ + a) * n_mo + i] = t1[i * n_vir + a];
        }
      }
    }
  }
  if (t1_nonzero) {
    // Exact block formula for L_bra^T F_loc L_ket (L_bra = [I, -T1; 0, I], L_ket = [I, 0; T1^T,
    // I]):
    //   F_oo' = F_oo + F_ov * T1^T
    //   F_ov' = F_ov
    //   F_vo' = F_vo - T1^T * F_oo' + F_vv * T1^T
    //   F_vv' = F_vv - T1^T * F_ov  (only needed when need_full_ft)
    std::vector<double> f_oo_loc(oo, 0.0), f_ov_loc(ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      std::copy_n(f_loc.data() + i * n_mo, n_occ, f_oo_loc.data() + i * n_occ);
      std::copy_n(f_loc.data() + i * n_mo + n_occ, n_vir, f_ov_loc.data() + i * n_vir);
    }
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, f_ov_loc.data(), t1.data(), f_oo_loc.data(),
                     1.0, 1.0, plan);
    std::vector<double> f_vo_loc(ov, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double ea = f_loc[(n_occ + a) * n_mo + (n_occ + a)];
      for (std::size_t i = 0; i < n_occ; ++i) {
        f_vo_loc[a * n_occ + i] = f_loc[(n_occ + a) * n_mo + i] + ea * t1[i * n_vir + a];
      }
    }
    tensor::cpu_gemm('T', 'N', n_vir, n_occ, n_occ, t1.data(), f_oo_loc.data(), f_vo_loc.data(),
                     -1.0, 1.0, plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      std::copy_n(f_oo_loc.data() + i * n_occ, n_occ, f_t.data() + i * n_mo);
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      std::copy_n(f_vo_loc.data() + a * n_occ, n_occ, f_t.data() + (n_occ + a) * n_mo);
    }
    flops_acc += 4 * oo * n_vir;
    if (need_full_ft) {
      std::vector<double> f_vv_sub(n_vir * n_vir, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        std::copy_n(f_loc.data() + (n_occ + a) * n_mo + n_occ, n_vir, f_vv_sub.data() + a * n_vir);
      }
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, t1.data(), f_ov_loc.data(), f_vv_sub.data(),
                       -1.0, 1.0, plan);
      for (std::size_t a = 0; a < n_vir; ++a) {
        std::copy_n(f_vv_sub.data() + a * n_vir, n_vir, f_t.data() + (n_occ + a) * n_mo + n_occ);
      }
      flops_acc += 2 * n_vir * n_vir * n_occ;
    }
  }

  std::vector<double> lam_h_vir;
  std::vector<double> n_ao(need_full_ft ? (nbf * n_mo) : 0, 0.0);
  std::vector<double> m_ao(need_full_ft ? (nbf * n_mo) : 0, 0.0);
  if (need_full_ft) {
    lam_h_vir = c_vir;
    if (t1_nonzero) {
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_occ, l_occ.data(), t1.data(), lam_h_vir.data(), -1.0,
                       1.0, plan);
      flops_acc += 2 * nbf * n_vir * n_occ;
    }
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        n_ao[mu * n_mo + i] = l_occ[mu * n_occ + i];
        m_ao[mu * n_mo + i] = lam_p_ao[i * nbf + mu];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        n_ao[mu * n_mo + (n_occ + a)] = lam_h_vir[mu * n_vir + a];
        m_ao[mu * n_mo + (n_occ + a)] = c_vir[mu * n_vir + a];
      }
    }
  }

  // Precompute active AOs of t1_ao[o] and per-orbital h_t1_orb[o] on ctx.aux_union_k[o] ONCE.
  std::vector<std::vector<std::size_t>> ao_t1(t1_nonzero ? n_occ : 0);
  std::vector<std::vector<double>> h_t1_orb(n_occ);
  if (t1_nonzero) {
    for (std::size_t o = 0; o < n_occ; ++o) {
      const double* to = t1_ao.data() + o * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (std::abs(to[mu]) > 1.0e-14) ao_t1[o].push_back(mu);
      }
      const std::size_t mu_sz = ctx.aux_union_k[o].size();
      if (mu_sz == 0) continue;
      h_t1_orb[o].assign(mu_sz * nbf, 0.0);
      add_h_t1_sparse(ref, ctx, ctx.aux_union_k[o], to, h_t1_orb[o].data(), flops_acc);
    }
  }
  auto add_cached_h_t1 = [&](std::size_t o, const std::vector<std::size_t>& active_aux,
                             double* h_out) {
    if (!t1_nonzero || h_t1_orb[o].empty()) return;
    const std::size_t m = active_aux.size();
    const auto& pos_row = ctx.aux_pos_k[o];
    const auto& src_orb = h_t1_orb[o];
    for (std::size_t q = 0; q < m; ++q) {
      const std::size_t pos = pos_row[active_aux[q]];
      const double* src = src_orb.data() + pos * nbf;
      double* dst = h_out + q * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) dst[mu] += src[mu];
    }
  };

  std::vector<double> c_aux_ft(naux, 0.0);
  std::vector<double> df_ao(nbf * nbf, 0.0);
  if (t1_nonzero) {
    std::vector<double> e_del;
    for (std::size_t k = 0; k < n_occ; ++k) {
      const auto& ofit = ctx.orb_fit[k];
      const std::size_t mk = ofit.active_aux.size();
      const auto& ao_hk = ctx.ao_h_orb[k];
      const std::size_t d_hk = ao_hk.size();
      if (mk == 0 || d_hk == 0 || ao_t1[k].empty()) continue;
      const double* tk = t1_ao.data() + k * nbf;

      // Exact Coulomb shift via precomputed g_h_k_sub[k] = (L_k^T L_k) H_k[:, ao_h_orb[k]]:
      //   gk = (L_k^T L_k) * (H_k * tk) = g_h_k_sub[k] * tk[ao_h_orb[k]] -> c_aux += 2 * gk!
      std::vector<double> tk_sub(d_hk, 0.0), gk(mk, 0.0);
      for (std::size_t u = 0; u < d_hk; ++u) tk_sub[u] = tk[ao_hk[u]];
      tensor::cpu_gemv('N', mk, d_hk, ctx.g_h_k_sub[k].data(), tk_sub.data(), gk.data(), 1.0, 0.0,
                       plan);
      for (std::size_t q = 0; q < mk; ++q) c_aux_ft[ofit.active_aux[q]] += 2.0 * gk[q];

      // Exchange shift: df_ao -= e_del[:, ao_ed]^T * g_h_k_sub[k] on compact active AOs!
      e_del.assign(mk * nbf, 0.0);
      add_cached_h_t1(k, ofit.active_aux, e_del.data());
      std::vector<std::size_t> ao_ed;
      ao_ed.reserve(ao_t1[k].size() * 2);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double cmax = 0.0;
        for (std::size_t q = 0; q < mk; ++q) cmax = std::max(cmax, std::abs(e_del[q * nbf + mu]));
        if (cmax > 1.0e-14) ao_ed.push_back(mu);
      }
      const std::size_t d_ed = ao_ed.size();
      if (d_ed > 0) {
        std::vector<double> ed_sub(mk * d_ed, 0.0), df_blk(d_ed * d_hk, 0.0);
        for (std::size_t q = 0; q < mk; ++q) {
          const double* erow = e_del.data() + q * nbf;
          double* de = ed_sub.data() + q * d_ed;
          for (std::size_t u = 0; u < d_ed; ++u) de[u] = erow[ao_ed[u]];
        }
        tensor::cpu_gemm('T', 'N', d_ed, d_hk, mk, ed_sub.data(), ctx.g_h_k_sub[k].data(),
                         df_blk.data(), 1.0, 0.0, plan);
        for (std::size_t u = 0; u < d_ed; ++u) {
          double* dst_row = df_ao.data() + ao_ed[u] * nbf;
          const double* src_row = df_blk.data() + u * d_hk;
          for (std::size_t v = 0; v < d_hk; ++v) dst_row[ao_hk[v]] -= src_row[v];
        }
      }
      flops_acc += 2 * (mk * d_hk + d_ed * d_hk * mk);
    }
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const std::size_t row_off = mu * nbf;
      for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
        const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
        double acc = 0.0;
        for (std::size_t s = 0; s < naux; ++s) acc += c_aux_ft[s] * src[s];
        df_ao[row_off + nu] += acc;
      }
      flops_acc += 2 * ctx.ao_ovlp_nbrs[mu].size() * naux;
    }
    // Block-sparse N_ao^T df_ao M_ao: compute only (oo, vo, ov) during CC iterations!
    if (need_full_ft) {
      std::vector<double> df_m(nbf * n_mo, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, df_ao.data(), m_ao.data(), df_m.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, n_ao.data(), df_m.data(), f_t.data(), 1.0, 1.0,
                       plan);
      flops_acc += 2 * (nbf * nbf * n_mo + n_mo * n_mo * nbf);
    } else {
      // Sparse row/col support of df_ao avoids O(N^3) dense GEMMs when df_ao is banded!
      std::vector<std::vector<std::size_t>> df_row_nz(nbf), df_col_nz(nbf);
      std::size_t df_nnz = 0;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double* row = df_ao.data() + mu * nbf;
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          if (std::abs(row[nu]) > 1.0e-15) {
            df_row_nz[mu].push_back(nu);
            df_col_nz[nu].push_back(mu);
            ++df_nnz;
          }
        }
      }
      if (df_nnz * 4 < nbf * nbf) {
        std::vector<double> vec(nbf, 0.0), v_sub, mat_sub, out_col;
        std::vector<double> df_oo_add_sp(oo, 0.0);
        std::vector<unsigned char> touched(nbf, 0);
        std::vector<std::size_t> nz_idx;
        nz_idx.reserve(nbf);
        for (std::size_t o = 0; o < n_occ; ++o) {
          // 1) df_mp[:, o] = df_ao * lam_p_ao[o, :]^T -> df_oo[:, o] & df_vo[:, o]
          nz_idx.clear();
          const double* lpo = lam_p_ao.data() + o * nbf;
          for (std::size_t nu : ctx.ao_occ[o]) {
            const double val = lpo[nu];
            if (std::abs(val) <= 1.0e-15) continue;
            for (std::size_t mu : df_col_nz[nu]) {
              if (!touched[mu]) {
                touched[mu] = 1;
                nz_idx.push_back(mu);
              }
              vec[mu] += df_ao[mu * nbf + nu] * val;
            }
          }
          for (std::size_t nu : ao_t1[o]) {
            if (std::binary_search(ctx.ao_occ[o].begin(), ctx.ao_occ[o].end(), nu)) continue;
            const double val = lpo[nu];
            if (std::abs(val) <= 1.0e-15) continue;
            for (std::size_t mu : df_col_nz[nu]) {
              if (!touched[mu]) {
                touched[mu] = 1;
                nz_idx.push_back(mu);
              }
              vec[mu] += df_ao[mu * nbf + nu] * val;
            }
          }
          const std::size_t dm = nz_idx.size();
          if (dm > 0) {
            v_sub.resize(dm);
            mat_sub.resize(dm * n_vir);
            for (std::size_t u = 0; u < dm; ++u) {
              const std::size_t mu = nz_idx[u];
              v_sub[u] = vec[mu];
              std::copy_n(c_vir.data() + mu * n_vir, n_vir, mat_sub.data() + u * n_vir);
              vec[mu] = 0.0;
              touched[mu] = 0;
            }
            out_col.assign(n_vir, 0.0);
            tensor::cpu_gemv('T', dm, n_vir, mat_sub.data(), v_sub.data(), out_col.data(), 1.0, 0.0,
                             plan);
            for (std::size_t a = 0; a < n_vir; ++a) f_t[(n_occ + a) * n_mo + o] += out_col[a];
            for (std::size_t i = 0; i < n_occ; ++i) {
              double acc = 0.0;
              const double* li = ctx.l_occ_cols.data() + i * nbf;
              for (std::size_t u = 0; u < dm; ++u) acc += li[nz_idx[u]] * v_sub[u];
              df_oo_add_sp[i * n_occ + o] = acc;
              f_t[i * n_mo + o] += acc;
            }
            flops_acc += 2 * dm * (n_vir + n_occ);
          }

          // 2) df_l_t[o, :] = L[:, o]^T * df_ao -> df_ov[o, :]
          nz_idx.clear();
          const double* lo = ctx.l_occ_cols.data() + o * nbf;
          for (std::size_t mu : ctx.ao_occ[o]) {
            const double val = lo[mu];
            const double* drow = df_ao.data() + mu * nbf;
            for (std::size_t nu : df_row_nz[mu]) {
              if (!touched[nu]) {
                touched[nu] = 1;
                nz_idx.push_back(nu);
              }
              vec[nu] += val * drow[nu];
            }
          }
          const std::size_t dn = nz_idx.size();
          if (dn > 0) {
            v_sub.resize(dn);
            mat_sub.resize(dn * n_vir);
            for (std::size_t u = 0; u < dn; ++u) {
              const std::size_t nu = nz_idx[u];
              v_sub[u] = vec[nu];
              std::copy_n(c_vir.data() + nu * n_vir, n_vir, mat_sub.data() + u * n_vir);
              vec[nu] = 0.0;
              touched[nu] = 0;
            }
            tensor::cpu_gemv('T', dn, n_vir, mat_sub.data(), v_sub.data(),
                             f_t.data() + o * n_mo + n_occ, 1.0, 1.0, plan);
            flops_acc += 2 * dn * n_vir;
          }
        }
        // Exact -T1^T * (L^T df_ao lam_p) completes lam_h_vir^T df_ao lam_p without building
        // lam_h_vir!
        std::vector<double> t1_df_oo(ov, 0.0);
        tensor::cpu_gemm('T', 'N', n_vir, n_occ, n_occ, t1.data(), df_oo_add_sp.data(),
                         t1_df_oo.data(), -1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t o = 0; o < n_occ; ++o) {
            f_t[(n_occ + a) * n_mo + o] += t1_df_oo[a * n_occ + o];
          }
        }
        flops_acc += 2 * oo * n_vir;
      } else {
        std::vector<double> df_mp(nbf * n_occ, 0.0);
        tensor::cpu_gemm('N', 'T', nbf, n_occ, nbf, df_ao.data(), lam_p_ao.data(), df_mp.data(),
                         1.0, 0.0, plan);
        std::vector<double> df_oo_add(oo, 0.0), df_vo_add(ov, 0.0);
        tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, l_occ.data(), df_mp.data(), df_oo_add.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_occ, nbf, c_vir.data(), df_mp.data(), df_vo_add.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_occ, n_occ, t1.data(), df_oo_add.data(),
                         df_vo_add.data(), -1.0, 1.0, plan);
        std::vector<double> df_l_t(n_occ * nbf, 0.0), df_ov_add(ov, 0.0);
        tensor::cpu_gemm('T', 'N', n_occ, nbf, nbf, l_occ.data(), df_ao.data(), df_l_t.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, nbf, df_l_t.data(), c_vir.data(), df_ov_add.data(),
                         1.0, 0.0, plan);
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) f_t[i * n_mo + j] += df_oo_add[i * n_occ + j];
          for (std::size_t a = 0; a < n_vir; ++a)
            f_t[i * n_mo + n_occ + a] += df_ov_add[i * n_vir + a];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t i = 0; i < n_occ; ++i)
            f_t[(n_occ + a) * n_mo + i] += df_vo_add[a * n_occ + i];
        }
        flops_acc += 2 * nbf * n_occ * (2 * nbf + n_occ + 2 * n_vir) + 2 * oo * n_vir;
      }
    }
  }

  // Helper: Flat O(1) PNO overlap cache S_{p, q} = Q_p^T Q_q (plus max|S_{p, q}|), persisted on
  // ctx across CCSD iterations when within host budget; falls back to bounded on-demand scratch
  // when host_memory_budget_bytes does not leave headroom for the table or a matrix entry (#3621).
  const bool ov_budget_bounded =
      ctx.pno_ov_budget_bounded || (options.host_memory_budget_bytes > 0);
  const std::size_t ov_budget_limit =
      ctx.pno_ov_budget_bounded ? ctx.pno_ov_budget_bytes : (options.host_memory_budget_bytes / 8);
  const std::size_t ov_slots = n_pairs * n_pairs;
  const std::size_t ov_table_bytes = ov_slots * (sizeof(std::vector<double>) + sizeof(double));
  bool ov_cache_enabled = !ov_budget_bounded || (ov_table_bytes <= ov_budget_limit);
  if (!ov_cache_enabled) {
    ctx.clear_pno_overlap_cache();
  } else if (ctx.pno_ov_n_pairs != n_pairs) {
    ctx.clear_pno_overlap_cache();
    ctx.pno_ov_flat.assign(ov_slots, {});
    ctx.pno_ov_smax.assign(ov_slots, -1.0);
    ctx.pno_ov_n_pairs = n_pairs;
    ctx.pno_ov_bytes = ov_table_bytes;
  }
  auto& pno_ov_flat = ctx.pno_ov_flat;
  auto& pno_ov_smax = ctx.pno_ov_smax;
  std::vector<double> pno_ov_scratch;
  std::size_t scratch_p1 = kInvalidPair;
  std::size_t scratch_p2 = kInvalidPair;
  double scratch_smax = -1.0;

  auto compute_pno_overlap_into = [&](std::size_t p1, std::size_t p2,
                                      std::vector<double>& s) -> double {
    const std::size_t r1 = pairs[p1].r_pno;
    const std::size_t r2 = pairs[p2].r_pno;
    s.assign(r1 * r2, 0.0);
    double smax = 0.0;
    if (p1 == p2) {
      for (std::size_t a = 0; a < r1; ++a) s[a * r1 + a] = 1.0;
      smax = (r1 > 0) ? 1.0 : 0.0;
    } else if (r1 > 0 && r2 > 0) {
      const auto& ao1 = ctx.ao_pno[p1];
      const std::size_t d1 = ao1.size();
      if (d1 > 0 && d1 < n_vir && !ctx.s_c_pno[p2].empty()) {
        std::vector<double> c1_sub(d1 * r1, 0.0), sc2_sub(d1 * r2, 0.0);
        for (std::size_t u = 0; u < d1; ++u) {
          std::copy_n(ctx.c_pno_ao[p1].data() + ao1[u] * r1, r1, c1_sub.data() + u * r1);
          std::copy_n(ctx.s_c_pno[p2].data() + ao1[u] * r2, r2, sc2_sub.data() + u * r2);
        }
        tensor::cpu_gemm('T', 'N', r1, r2, d1, c1_sub.data(), sc2_sub.data(), s.data(), 1.0, 0.0,
                         plan);
        flops_acc += 2 * r1 * r2 * d1;
      } else {
        tensor::cpu_gemm('T', 'N', r1, r2, n_vir, pairs[p1].q_pno.data(), pairs[p2].q_pno.data(),
                         s.data(), 1.0, 0.0, plan);
        flops_acc += 2 * r1 * r2 * n_vir;
      }
      for (double v : s) smax = std::max(smax, std::abs(v));
    }
    return smax;
  };
  auto get_pno_overlap = [&](std::size_t p1, std::size_t p2) -> const std::vector<double>& {
    if (ov_cache_enabled) {
      const std::size_t slot = p1 * n_pairs + p2;
      if (pno_ov_smax[slot] >= 0.0) return pno_ov_flat[slot];
      const std::size_t r1 = pairs[p1].r_pno;
      const std::size_t r2 = pairs[p2].r_pno;
      const std::size_t entry_bytes = ((p1 == p2) ? 1U : 2U) * r1 * r2 * sizeof(double);
      if (!ov_budget_bounded || (ctx.pno_ov_bytes <= ov_budget_limit &&
                                 entry_bytes <= ov_budget_limit - ctx.pno_ov_bytes)) {
        const double smax = compute_pno_overlap_into(p1, p2, pno_ov_flat[slot]);
        pno_ov_smax[slot] = smax;
        ctx.pno_ov_bytes += pno_ov_flat[slot].size() * sizeof(double);
        if (p1 != p2 && r1 > 0 && r2 > 0) {
          const std::size_t rslot = p2 * n_pairs + p1;
          auto& st_mat = pno_ov_flat[rslot];
          st_mat.assign(r2 * r1, 0.0);
          for (std::size_t a = 0; a < r1; ++a) {
            for (std::size_t b = 0; b < r2; ++b) st_mat[b * r1 + a] = pno_ov_flat[slot][a * r2 + b];
          }
          pno_ov_smax[rslot] = smax;
          ctx.pno_ov_bytes += st_mat.size() * sizeof(double);
        }
        return pno_ov_flat[slot];
      }
    }
    if (scratch_p1 != p1 || scratch_p2 != p2) {
      scratch_smax = compute_pno_overlap_into(p1, p2, pno_ov_scratch);
      scratch_p1 = p1;
      scratch_p2 = p2;
    }
    return pno_ov_scratch;
  };
  auto get_pno_overlap_max = [&](std::size_t p1, std::size_t p2) -> double {
    if (ov_cache_enabled) {
      const std::size_t slot = p1 * n_pairs + p2;
      if (pno_ov_smax[slot] >= 0.0) return pno_ov_smax[slot];
      (void)get_pno_overlap(p1, p2);
      if (pno_ov_smax[slot] >= 0.0) return pno_ov_smax[slot];
      return scratch_smax;
    }
    (void)get_pno_overlap(p1, p2);
    return scratch_smax;
  };

  // --------------------------------------------------------------------------------------------
  // Step 4.2: Unfitted local-aux pair X blocks e_x_pair_ij[pid] (on aux_union_k[i]) and
  //           e_x_pair_ji[pid] (on aux_union_k[j]) via compiler-generated sparse_cc_pair_x_block!
  // --------------------------------------------------------------------------------------------
  std::vector<std::vector<double>> e_x_pair_ij(n_pairs), e_x_pair_ji(n_pairs);
  std::vector<double> h_tmp, eov_tmp;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight_of(sp, options) <= 0.0) continue;
    const auto& ao_p = ctx.ao_pno[pid];
    const std::size_t dp = ao_p.size();
    if (dp == 0) continue;
    std::vector<double> c_p_sub(dp * r, 0.0);
    for (std::size_t u = 0; u < dp; ++u) {
      std::copy_n(ctx.c_pno_ao[pid].data() + ao_p[u] * r, r, c_p_sub.data() + u * r);
    }
    std::vector<double> t_c;
    build_coupled_t2_local(sp, options, t_c);

    // ij block: aux = aux_union_k[sp.i], orbital = sp.j (compact ao_p columns!)
    const auto& aux_i = ctx.aux_union_k[sp.i];
    const std::size_t mi = aux_i.size();
    if (mi > 0) {
      gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, sp.j, aux_i, ao_p, h_tmp, flops_acc);
      eov_tmp.assign(mi * r, 0.0);
      tensor::cpu_gemm('N', 'N', mi, r, dp, h_tmp.data(), c_p_sub.data(), eov_tmp.data(), 1.0, 0.0,
                       plan);
      flops_acc += 2 * mi * r * dp;
      const std::size_t req_x = sparse_aot::sparse_cc_pair_x_block_arena_elements(mi, 1, r, 1);
      ensure_arena(aot_arena, req_x);
      const auto x_out = sparse_aot::run_sparse_cc_pair_x_block_cpu(
          mi, 1, r, 1,
          sparse_aot::sparse_cc_pair_x_block_Inputs{.b_ov_q = eov_tmp.data(), .t_c = t_c.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      e_x_pair_ij[pid].assign(x_out.x_dir, x_out.x_dir + mi * r);
      const std::size_t wx = sparse_aot::sparse_cc_pair_x_block_contraction_work(mi, 1, r, 1);
      flops_acc += wx;
      if (stats_out) stats_out->ccsd_local_contraction_flops += wx;
    }

    if (sp.i != sp.j) {
      const auto& aux_j = ctx.aux_union_k[sp.j];
      const std::size_t mj = aux_j.size();
      if (mj > 0) {
        gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, sp.i, aux_j, ao_p, h_tmp, flops_acc);
        eov_tmp.assign(mj * r, 0.0);
        tensor::cpu_gemm('N', 'N', mj, r, dp, h_tmp.data(), c_p_sub.data(), eov_tmp.data(), 1.0,
                         0.0, plan);
        flops_acc += 2 * mj * r * dp;
        const std::size_t req_x = sparse_aot::sparse_cc_pair_x_block_arena_elements(mj, 1, r, 1);
        ensure_arena(aot_arena, req_x);
        const auto x_out = sparse_aot::run_sparse_cc_pair_x_block_cpu(
            mj, 1, r, 1,
            sparse_aot::sparse_cc_pair_x_block_Inputs{.b_ov_q = eov_tmp.data(), .t_c = t_c.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        e_x_pair_ji[pid].assign(x_out.x_rev, x_out.x_rev + mj * r);
        const std::size_t wx = sparse_aot::sparse_cc_pair_x_block_contraction_work(mj, 1, r, 1);
        flops_acc += wx;
        if (stats_out) stats_out->ccsd_local_contraction_flops += wx;
      }
    }
  }

  // --------------------------------------------------------------------------------------------
  // Step 4.3: Strictly local R1, dF_oo, F_vv_pairs, xa_q, xb_q (ZERO global b_vv or x_r1!).
  // --------------------------------------------------------------------------------------------
  r1_out.assign(ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) r1_out[i * n_vir + a] = f_t[(n_occ + a) * n_mo + i];
  }
  // Exact O(1)-per-pair accumulation into r1_ao_s [n_occ, nbf] via Q_p^T = S_c_pno^T * C_vir,
  // lifted ONCE into r1_out after Step 4.3 (eliminates all per-pair n_vir lifts!).
  std::vector<double> r1_ao_s(n_occ * nbf, 0.0);
  // + sum_{j, b} F_t[j, b] * U2[i, j, a, b]
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight_of(sp, options) <= 0.0) continue;
    std::vector<double> t_c;
    build_coupled_t2_local(sp, options, t_c);
    std::vector<double> u_ij(r * r, 0.0);
    for (std::size_t a = 0; a < r; ++a) {
      for (std::size_t b = 0; b < r; ++b) u_ij[a * r + b] = 2.0 * t_c[a * r + b] - t_c[b * r + a];
    }
    const auto& ao_sc = ctx.ao_s_pno[pid];
    const double* scp = ctx.s_c_pno[pid].data();
    auto add_ft_u2 = [&](std::size_t occ_a, std::size_t occ_b, bool trans_u) {
      std::vector<double> f_b(n_vir, 0.0), fq(r, 0.0), ufq(r, 0.0);
      for (std::size_t b = 0; b < n_vir; ++b) f_b[b] = f_t[occ_b * n_mo + (n_occ + b)];
      tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), f_b.data(), fq.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv(trans_u ? 'T' : 'N', r, r, u_ij.data(), fq.data(), ufq.data(), 1.0, 0.0,
                       plan);
      double* dst_ao = r1_ao_s.data() + occ_a * nbf;
      for (std::size_t mu : ao_sc) {
        const double* sc_row = scp + mu * r;
        double acc = 0.0;
        for (std::size_t a = 0; a < r; ++a) acc += sc_row[a] * ufq[a];
        dst_ao[mu] += acc;
      }
      flops_acc += 2 * r * (n_vir + r + ao_sc.size());
    };
    add_ft_u2(sp.i, sp.j, false);
    if (sp.i != sp.j) add_ft_u2(sp.j, sp.i, true);
  }

  // Initialize f_vv_pairs[pid] = Q_p^T F_t[vv] Q_p = f_vv0_pairs[pid] + lam_h_pno^T * df_ao *
  // c_pno! Also precompute compact O(1) t1_q_pairs[pid] = t1 * Q_p (reused
  // across 4.3, 4.4a, 4.4b!).
  std::vector<std::vector<std::size_t>> t1_act_k_pairs(n_pairs);
  std::vector<std::vector<double>> t1_act_q_pairs(n_pairs);
  std::vector<std::vector<double>> f_vv_pairs(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    f_vv_pairs[pid] = ctx.f_vv0_pairs[pid];
    if (!t1_nonzero) continue;
    // Compute sparse t1_q[k, a] = sum_{mu in ao_t1[k] ∩ ao_s_pno[pid]} t1_ao[k, mu] * s_c_pno[mu,
    // a].
    const auto& ao_sc = ctx.ao_s_pno[pid];
    std::vector<unsigned char> is_sc(nbf, 0);
    for (std::size_t mu : ao_sc) is_sc[mu] = 1;
    std::vector<double> t1_k_row(r, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      if (ao_t1[k].empty()) continue;
      bool hits = false;
      for (std::size_t mu : ao_t1[k]) {
        if (is_sc[mu]) {
          hits = true;
          break;
        }
      }
      if (!hits) continue;
      std::fill(t1_k_row.begin(), t1_k_row.end(), 0.0);
      const double* tk = t1_ao.data() + k * nbf;
      for (std::size_t mu : ao_t1[k]) {
        if (!is_sc[mu]) continue;
        const double tv = tk[mu];
        const double* sc_row = ctx.s_c_pno[pid].data() + mu * r;
        for (std::size_t a = 0; a < r; ++a) t1_k_row[a] += tv * sc_row[a];
      }
      double nrm = 0.0;
      for (std::size_t a = 0; a < r; ++a) nrm = std::max(nrm, std::abs(t1_k_row[a]));
      if (nrm > 1.0e-14) {
        t1_act_k_pairs[pid].push_back(k);
        t1_act_q_pairs[pid].insert(t1_act_q_pairs[pid].end(), t1_k_row.begin(), t1_k_row.end());
      }
    }
    // Add compact lam_h_pno[ao_l]^T * df_ao[ao_l, ao_p] * c_pno[ao_p] to f_vv_pairs[pid]!
    const auto& ao_p = ctx.ao_pno[pid];
    const std::size_t dp = ao_p.size();
    if (dp == 0) continue;
    std::vector<unsigned char> mark_l(nbf, 0);
    for (std::size_t mu : ao_p) mark_l[mu] = 1;
    const std::size_t nk = t1_act_k_pairs[pid].size();
    for (std::size_t idx = 0; idx < nk; ++idx) {
      const std::size_t k = t1_act_k_pairs[pid][idx];
      double tmax = 0.0;
      const double* tq = t1_act_q_pairs[pid].data() + idx * r;
      for (std::size_t a = 0; a < r; ++a) tmax = std::max(tmax, std::abs(tq[a]));
      const double* lo = ctx.l_occ_cols.data() + k * nbf;
      for (std::size_t mu : ctx.ao_occ[k]) {
        if (std::abs(lo[mu]) * tmax > 1.0e-14) mark_l[mu] = 1;
      }
    }
    std::vector<std::size_t> ao_l;
    ao_l.reserve(dp + 32);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (mark_l[mu]) ao_l.push_back(mu);
    }
    const std::size_t dl = ao_l.size();
    std::vector<double> c_sub(dp * r, 0.0), lam_sub(dl * r, 0.0), df_sub(dl * dp, 0.0);
    for (std::size_t v = 0; v < dp; ++v) {
      std::copy_n(ctx.c_pno_ao[pid].data() + ao_p[v] * r, r, c_sub.data() + v * r);
    }
    for (std::size_t u = 0; u < dl; ++u) {
      const std::size_t mu = ao_l[u];
      std::copy_n(ctx.c_pno_ao[pid].data() + mu * r, r, lam_sub.data() + u * r);
      const double* df_row = df_ao.data() + mu * nbf;
      double* dst_row = df_sub.data() + u * dp;
      for (std::size_t v = 0; v < dp; ++v) dst_row[v] = df_row[ao_p[v]];
    }
    if (nk > 0) {
      std::vector<double> l_sub_k(dl * nk, 0.0);
      for (std::size_t idx = 0; idx < nk; ++idx) {
        const double* lo = ctx.l_occ_cols.data() + t1_act_k_pairs[pid][idx] * nbf;
        for (std::size_t u = 0; u < dl; ++u) l_sub_k[u * nk + idx] = lo[ao_l[u]];
      }
      tensor::cpu_gemm('N', 'N', dl, r, nk, l_sub_k.data(), t1_act_q_pairs[pid].data(),
                       lam_sub.data(), -1.0, 1.0, plan);
    }
    std::vector<double> tmp_df(dl * r, 0.0);
    tensor::cpu_gemm('N', 'N', dl, r, dp, df_sub.data(), c_sub.data(), tmp_df.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', r, r, dl, lam_sub.data(), tmp_df.data(), f_vv_pairs[pid].data(), 1.0,
                     1.0, plan);
    flops_acc += 2 * (dl * dp * r + dl * r * r + dl * nk * r);
  }

  // Per-orbital k local-fit X_k reductions -> R1[k,:], df_oo[:,k], R1[i,:], and F_vv_pairs!
  std::vector<double> df_oo(oo, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& ofit = ctx.orb_fit[k];
    const std::size_t mk = ofit.active_aux.size();
    if (mk == 0) continue;
    const double* lk = fit_l_ptr(ofit, ref);

    std::vector<std::pair<std::size_t, bool>> k_terms;
    for (std::size_t l : cc_neighbors[k]) {
      const std::size_t qid = cc_pair_lookup[k * n_occ + l];
      if (qid == kInvalidPair) continue;
      const bool use_ij = (k <= l);
      const auto& blk = use_ij ? e_x_pair_ij[qid] : e_x_pair_ji[qid];
      if (!blk.empty()) k_terms.emplace_back(qid, use_ij);
    }
    if (k_terms.empty()) continue;

    // Extract each neighbor's e_x_blk restricted to orb_fit[k].active_aux [mk, rq].
    std::vector<std::vector<double>> ex_k_terms(k_terms.size());
    for (std::size_t t = 0; t < k_terms.size(); ++t) {
      const std::size_t qid = k_terms[t].first;
      const bool use_ij = k_terms[t].second;
      const auto& full_blk = use_ij ? e_x_pair_ij[qid] : e_x_pair_ji[qid];
      const std::size_t rq = pairs[qid].r_pno;
      ex_k_terms[t].assign(mk * rq, 0.0);
      for (std::size_t q = 0; q < mk; ++q) {
        const std::size_t pos = ctx.aux_pos_k[k][ofit.active_aux[q]];
        std::copy_n(full_blk.data() + pos * rq, rq, ex_k_terms[t].data() + q * rq);
      }
    }

    // 1) e_x_k_ao [mk, m_ao_k] -> active cols only -> x_k_ao -> g_x_ao -> v_ao_k -> R1 & df_oo!
    const auto& ao_k = ctx.ao_k_cc[k];
    const std::size_t m_ao_k = ao_k.size();
    if (m_ao_k > 0) {
      std::vector<double> e_x_k_ao(mk * m_ao_k, 0.0);
      for (std::size_t t = 0; t < k_terms.size(); ++t) {
        const std::size_t qid = k_terms[t].first;
        const std::size_t rq = pairs[qid].r_pno;
        std::vector<double> c_sub(m_ao_k * rq, 0.0);
        for (std::size_t u = 0; u < m_ao_k; ++u) {
          std::copy_n(ctx.c_pno_ao[qid].data() + ao_k[u] * rq, rq, c_sub.data() + u * rq);
        }
        tensor::cpu_gemm('N', 'T', mk, m_ao_k, rq, ex_k_terms[t].data(), c_sub.data(),
                         e_x_k_ao.data(), 1.0, 1.0, plan);
        flops_acc += 2 * mk * m_ao_k * rq;
      }
      // Compact active columns of e_x_k_ao (|max_q e_x_k_ao[q, u]| > 1e-14)!
      std::vector<std::size_t> act_u, act_mu;
      act_u.reserve(m_ao_k);
      act_mu.reserve(m_ao_k);
      for (std::size_t u = 0; u < m_ao_k; ++u) {
        double cmax = 0.0;
        for (std::size_t q = 0; q < mk; ++q)
          cmax = std::max(cmax, std::abs(e_x_k_ao[q * m_ao_k + u]));
        if (cmax > 1.0e-14) {
          act_u.push_back(u);
          act_mu.push_back(ao_k[u]);
        }
      }
      const std::size_t m_act = act_u.size();
      if (m_act > 0) {
        std::vector<double> e_sub(mk * m_act, 0.0), x_sub(mk * m_act, 0.0), g_sub(mk * m_act, 0.0);
        for (std::size_t q = 0; q < mk; ++q) {
          const double* srow = e_x_k_ao.data() + q * m_ao_k;
          double* drow = e_sub.data() + q * m_act;
          for (std::size_t v = 0; v < m_act; ++v) drow[v] = srow[act_u[v]];
        }
        tensor::cpu_gemm('N', 'N', mk, m_act, mk, lk, e_sub.data(), x_sub.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', mk, m_act, mk, lk, x_sub.data(), g_sub.data(), 1.0, 0.0, plan);
        flops_acc += 4 * mk * mk * m_act;

        std::vector<double> g_x_t(m_act * mk, 0.0);
        for (std::size_t q = 0; q < mk; ++q) {
          for (std::size_t v = 0; v < m_act; ++v) g_x_t[v * mk + q] = g_sub[q * m_act + v];
        }
        std::vector<double> v_ao_k(nbf, 0.0);
        std::vector<unsigned char> v_touched(nbf, 0);
        std::vector<std::size_t> ao_v_k;
        ao_v_k.reserve(m_act * 2);
        for (std::size_t v = 0; v < m_act; ++v) {
          const std::size_t mu = act_mu[v];
          const std::size_t row_off = mu * nbf;
          const double* g_row = g_x_t.data() + v * mk;
          for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
            const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
            double acc = 0.0;
            for (std::size_t q = 0; q < mk; ++q) acc += g_row[q] * src[ofit.active_aux[q]];
            v_ao_k[nu] += acc;
            if (!v_touched[nu]) {
              v_touched[nu] = 1;
              ao_v_k.push_back(nu);
            }
          }
          flops_acc += 2 * ctx.ao_ovlp_nbrs[mu].size() * mk;
        }
        const std::size_t d_vk = ao_v_k.size();
        if (d_vk > 0) {
          std::vector<double> v_sub(d_vk, 0.0), cv_sub(d_vk * n_vir, 0.0);
          for (std::size_t u = 0; u < d_vk; ++u) {
            const std::size_t nu = ao_v_k[u];
            v_sub[u] = v_ao_k[nu];
            std::copy_n(c_vir.data() + nu * n_vir, n_vir, cv_sub.data() + u * n_vir);
          }
          tensor::cpu_gemv('T', d_vk, n_vir, cv_sub.data(), v_sub.data(), r1_out.data() + k * n_vir,
                           1.0, 1.0, plan);
          for (std::size_t m = 0; m < n_occ; ++m) {
            double acc = 0.0;
            const double* lm = ctx.l_occ_cols.data() + m * nbf;
            for (std::size_t u = 0; u < d_vk; ++u) acc += lm[ao_v_k[u]] * v_sub[u];
            df_oo[m * n_occ + k] += acc;
          }
          flops_acc += 2 * d_vk * (n_vir + n_occ);
        }
      }
    }

    // 2) R1[i, a] -= sum_q bt_oo^{(k)}[q, k, i] * X_k[q, a] using exact compact ao_h_orb[k] (O(1)!)
    const auto& ao_hk = ctx.ao_h_orb[k];
    const std::size_t d_hk = ao_hk.size();
    if (d_hk > 0) {
      std::vector<std::size_t> act_i;
      std::vector<double> lp_act;
      act_i.reserve(n_occ);
      for (std::size_t io = 0; io < n_occ; ++io) {
        const double* lprow = lam_p_ao.data() + io * nbf;
        double rmax = 0.0;
        for (std::size_t u = 0; u < d_hk; ++u) rmax = std::max(rmax, std::abs(lprow[ao_hk[u]]));
        if (rmax > 1.0e-15) {
          act_i.push_back(io);
          const std::size_t base = lp_act.size();
          lp_act.resize(base + d_hk);
          for (std::size_t u = 0; u < d_hk; ++u) lp_act[base + u] = lprow[ao_hk[u]];
        }
      }
      const std::size_t ni_act = act_i.size();
      if (ni_act > 0) {
        std::vector<double> g_doo(mk * ni_act, 0.0);
        tensor::cpu_gemm('N', 'T', mk, ni_act, d_hk, ctx.g_h_k_sub[k].data(), lp_act.data(),
                         g_doo.data(), 1.0, 0.0, plan);
        flops_acc += 2 * mk * ni_act * d_hk;
        for (std::size_t t = 0; t < k_terms.size(); ++t) {
          const std::size_t qid = k_terms[t].first;
          const std::size_t rq = pairs[qid].r_pno;
          std::vector<double> r1_proj(ni_act * rq, 0.0);
          tensor::cpu_gemm('T', 'N', ni_act, rq, mk, g_doo.data(), ex_k_terms[t].data(),
                           r1_proj.data(), 1.0, 0.0, plan);
          const auto& ao_sq = ctx.ao_s_pno[qid];
          const std::size_t d_sq = ao_sq.size();
          if (d_sq > 0) {
            std::vector<double> sc_sub(d_sq * rq, 0.0), r1_ao_blk(ni_act * d_sq, 0.0);
            for (std::size_t u = 0; u < d_sq; ++u) {
              std::copy_n(ctx.s_c_pno[qid].data() + ao_sq[u] * rq, rq, sc_sub.data() + u * rq);
            }
            tensor::cpu_gemm('N', 'T', ni_act, d_sq, rq, r1_proj.data(), sc_sub.data(),
                             r1_ao_blk.data(), 1.0, 0.0, plan);
            for (std::size_t idx = 0; idx < ni_act; ++idx) {
              double* dst = r1_ao_s.data() + act_i[idx] * nbf;
              const double* src = r1_ao_blk.data() + idx * d_sq;
              for (std::size_t u = 0; u < d_sq; ++u) dst[ao_sq[u]] -= src[u];
            }
            flops_acc += 2 * ni_act * rq * (mk + d_sq);
          } else {
            flops_acc += 2 * ni_act * rq * mk;
          }
        }
      }

      // 3) Localized F_vv_pairs[pid] -= E_x_kp^T * g_ov_kp via ONE batched BLAS-3 GEMM
      //    E_x_all = ex_pack [mk, r_sum_k] * fvv_s_all[k] [r_sum_k, r_tot] (r_sum_k ~ 45, O(1)!)
      if (ctx.fvv_k_rtot[k] > 0 && ctx.fvv_k_rsum[k] > 0) {
        const std::size_t r_tot = ctx.fvv_k_rtot[k];
        const std::size_t r_sum = ctx.fvv_k_rsum[k];
        const auto& fvv_pids = ctx.fvv_k_pids[k];
        const auto& fvv_offs = ctx.fvv_k_offs[k];
        const auto& fvv_gov = ctx.fvv_g_ov_kp[k];
        std::vector<double> ex_pack(mk * r_sum, 0.0);
        for (std::size_t qi = 0; qi < ctx.fvv_k_qids[k].size(); ++qi) {
          const std::size_t qid = ctx.fvv_k_qids[k][qi];
          const std::size_t rq = pairs[qid].r_pno;
          const std::size_t qoff = ctx.fvv_k_qoffs[k][qi];
          // Find matching term in k_terms (exact order match, scan is O(10)).
          for (std::size_t t = 0; t < k_terms.size(); ++t) {
            if (k_terms[t].first == qid) {
              for (std::size_t q = 0; q < mk; ++q) {
                std::copy_n(ex_k_terms[t].data() + q * rq, rq, ex_pack.data() + q * r_sum + qoff);
              }
              break;
            }
          }
        }
        std::vector<double> ex_all(mk * r_tot, 0.0);
        tensor::cpu_gemm('N', 'N', mk, r_tot, r_sum, ex_pack.data(), ctx.fvv_s_all[k].data(),
                         ex_all.data(), 1.0, 0.0, plan);
        flops_acc += 2 * mk * r_tot * r_sum;
        std::vector<double> ex_p;
        for (std::size_t idx = 0; idx < fvv_pids.size(); ++idx) {
          const std::size_t pid = fvv_pids[idx];
          const std::size_t rp = pairs[pid].r_pno;
          const std::size_t off = fvv_offs[idx];
          ex_p.resize(mk * rp);
          for (std::size_t q = 0; q < mk; ++q) {
            std::copy_n(ex_all.data() + q * r_tot + off, rp, ex_p.data() + q * rp);
          }
          tensor::cpu_gemm('T', 'N', rp, rp, mk, ex_p.data(), fvv_gov[idx].data(),
                           f_vv_pairs[pid].data(), -1.0, 1.0, plan);
          flops_acc += 2 * mk * rp * rp;
          if (stats_out) stats_out->ccsd_local_contraction_flops += 2 * mk * rp * rp;
        }
      }
    }
  }

  // Lift accumulated compact r1_ao_s ONCE into canonical virtual space r1_out += r1_ao_s * C_vir!
  tensor::cpu_gemm('N', 'N', n_occ, n_vir, nbf, r1_ao_s.data(), c_vir.data(), r1_out.data(), 1.0,
                   1.0, plan);
  flops_acc += 2 * n_occ * nbf * n_vir;

  // Exact -T1 dressing part of X_r1 * bt_vv^T in R1: r1 -= df_oo^T * t1.
  if (t1_nonzero) {
    tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, df_oo.data(), t1.data(), r1_out.data(), -1.0,
                     1.0, plan);
    flops_acc += 2 * oo * n_vir;
  }

  f_oo_out.assign(oo, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      f_oo_out[k * n_occ + i] = f_t[k * n_mo + i] + df_oo[k * n_occ + i];
    }
  }

  // Build pair-local xa_q[pid], xb_q[pid] in pair pid's own sp.fit (m_p auxiliaries!).
  std::vector<std::vector<double>> xa_q(n_pairs), xb_q(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t rp = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (rp == 0 || mp == 0) continue;
    const double* lp = fit_l_ptr(sp.fit, ref);
    auto build_x_for_occ = [&](std::size_t occ_o, std::vector<double>& x_out) {
      std::vector<double> e_xp(mp * rp, 0.0);
      for (std::size_t l : cc_neighbors[occ_o]) {
        const std::size_t qid = cc_pair_lookup[occ_o * n_occ + l];
        if (qid == kInvalidPair) continue;
        const bool use_ij = (occ_o <= l);
        const auto& full_blk = use_ij ? e_x_pair_ij[qid] : e_x_pair_ji[qid];
        if (full_blk.empty()) continue;
        const std::size_t rq = pairs[qid].r_pno;
        std::vector<double> sub_blk(mp * rq, 0.0);
        for (std::size_t q = 0; q < mp; ++q) {
          const std::size_t pos = ctx.aux_pos_k[occ_o][sp.fit.active_aux[q]];
          std::copy_n(full_blk.data() + pos * rq, rq, sub_blk.data() + q * rq);
        }
        const auto& s_qp = get_pno_overlap(qid, pid);
        tensor::cpu_gemm('N', 'N', mp, rp, rq, sub_blk.data(), s_qp.data(), e_xp.data(), 1.0, 1.0,
                         plan);
        flops_acc += 2 * mp * rp * rq;
      }
      x_out.assign(mp * rp, 0.0);
      tensor::cpu_gemm('N', 'N', mp, rp, mp, lp, e_xp.data(), x_out.data(), 1.0, 0.0, plan);
      flops_acc += 2 * mp * mp * rp;
    };
    build_x_for_occ(sp.i, xa_q[pid]);
    if (sp.i == sp.j) {
      xb_q[pid] = xa_q[pid];
    } else {
      build_x_for_occ(sp.j, xb_q[pid]);
    }
  }

  // --------------------------------------------------------------------------------------------
  // Step 4.4: Pair-local R2_pno[pid] (PP ladder, g_vovo, W_oooo, Coulomb ring, Exchange ring).
  // --------------------------------------------------------------------------------------------
  r2_pno_out.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    r2_pno_out[pid].assign(pairs[pid].r_pno * pairs[pid].r_pno, 0.0);
  }
  std::vector<std::vector<double>> bt_vv_p_cache(cache_out ? n_pairs : 0);
  std::vector<std::vector<std::size_t>> dress_act_k_cache(cache_out ? n_pairs : 0);
  std::vector<std::vector<double>> b_ov_loc_kq_cache(cache_out ? n_pairs : 0);

  // (4.4a) 4-virtual PP ladder in sp.fit (m_p, r_p) via compiler AOT (or CUDA bucketed ladder).
  std::vector<std::vector<double>> bt_vv_all(options.use_cuda ? n_pairs : 0);
  auto build_pair_bt_vv = [&](std::size_t pid, std::vector<double>& bt_vv_p) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t m = sp.fit.active_aux.size();
    bt_vv_p = sp.b_vv_pno0;
    if (r == 0 || m == 0 || !t1_nonzero) return;
    // (4.4a) Intersect t1_act_k_pairs[pid] with exact O(1) pair_bov_occ[pid]: orbitals outside
    //        pair_bov_occ[pid] have H_ko * C_pno[pid] == 0 identically (ZERO gather_h_orb_full!).
    const auto& act_k_raw = t1_act_k_pairs[pid];
    if (act_k_raw.empty() || ctx.pair_bov_occ[pid].empty()) return;
    const auto& bov_pos = ctx.pair_bov_pos[pid];
    std::vector<std::size_t> act_k;
    std::vector<double> t1_act;
    std::vector<std::size_t> bov_slots;
    act_k.reserve(ctx.pair_bov_occ[pid].size());
    bov_slots.reserve(ctx.pair_bov_occ[pid].size());
    for (std::size_t idx = 0; idx < act_k_raw.size(); ++idx) {
      const std::size_t ko = act_k_raw[idx];
      const std::size_t bslot = bov_pos[ko];
      if (bslot == kInvalidSlot) continue;
      act_k.push_back(ko);
      bov_slots.push_back(bslot);
      const double* src_t = t1_act_q_pairs[pid].data() + idx * r;
      t1_act.insert(t1_act.end(), src_t, src_t + r);
    }
    const std::size_t nk = act_k.size();
    if (nk == 0) return;
    if (stats_out != nullptr) {
      stats_out->ccsd_max_active_occ_loc = std::max(stats_out->ccsd_max_active_occ_loc, nk);
    }
    std::vector<double> b_ov_loc_kq(m * nk * r, 0.0);
    for (std::size_t idx = 0; idx < nk; ++idx) {
      const double* src_b = ctx.b_ov_dress[pid].data() + bov_slots[idx] * m * r;
      for (std::size_t q = 0; q < m; ++q) {
        std::copy_n(src_b + q * r, r, b_ov_loc_kq.data() + (q * nk + idx) * r);
      }
    }
    const std::size_t req_dr = sparse_aot::sparse_cc_pair_dress_bvv_arena_elements(m, nk, r, 1);
    ensure_arena(aot_arena, req_dr);
    const auto dr_out = sparse_aot::run_sparse_cc_pair_dress_bvv_cpu(
        m, nk, r, 1,
        sparse_aot::sparse_cc_pair_dress_bvv_Inputs{
            .b_ov_q = b_ov_loc_kq.data(), .b_vv0 = sp.b_vv_pno0.data(), .t1_q = t1_act.data()},
        aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
    bt_vv_p.assign(dr_out.bt_vv, dr_out.bt_vv + m * r * r);
    const std::size_t wdr = sparse_aot::sparse_cc_pair_dress_bvv_contraction_work(m, nk, r, 1);
    flops_acc += wdr;
    if (stats_out) stats_out->ccsd_local_contraction_flops += wdr;
    if (cache_out) {
      dress_act_k_cache[pid] = std::move(act_k);
      b_ov_loc_kq_cache[pid] = std::move(b_ov_loc_kq);
    }
  };

#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda && cuda_ctx != nullptr) {
    const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
    struct BucketKey {
      std::size_t r_pad;
      std::size_t m_pad;
      bool operator<(const BucketKey& o) const noexcept {
        return std::tie(r_pad, m_pad) < std::tie(o.r_pad, o.m_pad);
      }
    };
    auto checked_mul_cc = [](std::size_t a, std::size_t b, const char* what) -> std::size_t {
      if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("SparseDlpno CUDA overflow in ") + what);
      }
      return a * b;
    };
    auto checked_ceil_cc = [&](std::size_t x, std::size_t a) -> std::size_t {
      if (x == 0) return 0;
      if (a - 1 > std::numeric_limits<std::size_t>::max() - x) {
        throw std::overflow_error("SparseDlpno CUDA bucket alignment overflow");
      }
      return checked_mul_cc((x + a - 1) / a, a, "bucket align");
    };
    std::map<BucketKey, std::vector<std::size_t>> bucket_map;
    double exact_work = 0.0;
    double padded_work = 0.0;
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      const std::size_t m = pairs[pid].fit.active_aux.size();
      if (r == 0 || m == 0) continue;
      const std::size_t r_pad = checked_ceil_cc(r, align);
      const std::size_t m_pad = checked_ceil_cc(m, align);
      const std::size_t rr_chk = checked_mul_cc(r_pad, r_pad, "r_pad^2");
      (void)checked_mul_cc(m_pad, rr_chk, "m_pad*r_pad^2");
      bucket_map[{r_pad, m_pad}].push_back(pid);
      exact_work += static_cast<double>(m) * static_cast<double>(r) * static_cast<double>(r) *
                    static_cast<double>(r);
      padded_work += static_cast<double>(m_pad) * static_cast<double>(r_pad) *
                     static_cast<double>(r_pad) * static_cast<double>(r_pad);
    }
    if (stats_out != nullptr) {
      stats_out->gpu_bucket_count = bucket_map.size();
      if (exact_work > 0.0) {
        stats_out->gpu_padding_overhead_ratio = padded_work / exact_work;
      }
    }
    std::vector<SparseCudaLadderBucket> gpu_buckets;
    std::vector<std::vector<std::size_t>> bucket_pids;
    std::vector<double> bt_vv_p;
    // When T1 == 0, bt_vv == sp.b_vv_pno0 is invariant across iterations; reuse device-resident
    // (d_b, d_b_perm) keyed by ctx.cuda_static_bvv_generation to eliminate repeated packing & H2D.
    const std::uint64_t bvv_gen = (!t1_nonzero) ? ctx.cuda_static_bvv_generation : 0;
    const bool bvv_already_resident = (bvv_gen != 0) && has_resident_ladder_cuda(cuda_ctx, bvv_gen);
    for (const auto& [key, pids] : bucket_map) {
      SparseCudaLadderBucket b{};
      b.n_pairs = pids.size();
      b.r_pad = key.r_pad;
      b.m_pad = key.m_pad;
      b.b_vv_generation = bvv_gen;
      const std::size_t rr_pad = b.r_pad * b.r_pad;
      const std::size_t mrr_pad = b.m_pad * rr_pad;
      if (!bvv_already_resident) {
        b.b_vv.assign(b.n_pairs * mrr_pad, 0.0);
      }
      b.t2.assign(b.n_pairs * rr_pad, 0.0);
      b.r_pp.assign(b.n_pairs * rr_pad, 0.0);
      for (std::size_t slot = 0; slot < pids.size(); ++slot) {
        const std::size_t pid = pids[slot];
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        const std::size_t m = sp.fit.active_aux.size();
        if (!bvv_already_resident || cache_out != nullptr) {
          build_pair_bt_vv(pid, bt_vv_p);
          if (cache_out) bt_vv_p_cache[pid] = bt_vv_p;
        }
        std::vector<double> t2_self;
        build_self_weighted_t2_local(sp, options, t2_self);
        double* dst_t = b.t2.data() + slot * rr_pad;
        for (std::size_t a = 0; a < r; ++a)
          std::copy_n(t2_self.data() + a * r, r, dst_t + a * b.r_pad);
        if (!bvv_already_resident) {
          double* dst_b = b.b_vv.data() + slot * mrr_pad;
          for (std::size_t q = 0; q < m; ++q) {
            for (std::size_t a = 0; a < r; ++a) {
              std::copy_n(bt_vv_p.data() + (q * r + a) * r, r, dst_b + q * rr_pad + a * b.r_pad);
            }
          }
        }
      }
      gpu_buckets.push_back(std::move(b));
      bucket_pids.push_back(pids);
    }
    flops_acc += run_sparse_dlpno_ladder_buckets_cuda(
        gpu_buckets, options.device_memory_budget_bytes, cuda_ctx, fwd_cuda_tel);
    for (std::size_t bi = 0; bi < gpu_buckets.size(); ++bi) {
      const auto& b = gpu_buckets[bi];
      const auto& pids = bucket_pids[bi];
      const std::size_t rr_pad = b.r_pad * b.r_pad;
      for (std::size_t slot = 0; slot < pids.size(); ++slot) {
        const std::size_t pid = pids[slot];
        const std::size_t r = pairs[pid].r_pno;
        const double* src_r = b.r_pp.data() + slot * rr_pad;
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t c = 0; c < r; ++c) r2_pno_out[pid][a * r + c] += src_r[a * b.r_pad + c];
        }
      }
    }
  } else
#endif
  {
    std::vector<double> bt_vv_p;
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      const std::size_t m = sp.fit.active_aux.size();
      if (r == 0 || m == 0) continue;
      build_pair_bt_vv(pid, bt_vv_p);
      if (cache_out) bt_vv_p_cache[pid] = bt_vv_p;
      std::vector<double> t2_self;
      build_self_weighted_t2_local(sp, options, t2_self);
      const std::size_t req_pp = sparse_aot::sparse_cc_pair_pp_ladder_arena_elements(m, 1, r, 1);
      ensure_arena(aot_arena, req_pp);
      const auto pp_out = sparse_aot::run_sparse_cc_pair_pp_ladder_cpu(
          m, 1, r, 1,
          sparse_aot::sparse_cc_pair_pp_ladder_Inputs{.bt_vv = bt_vv_p.data(),
                                                      .t2 = t2_self.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      for (std::size_t idx = 0; idx < r * r; ++idx) r2_pno_out[pid][idx] += pp_out.r_pp[idx];
      const std::size_t wpp = sparse_aot::sparse_cc_pair_pp_ladder_contraction_work(m, 1, r, 1);
      flops_acc += wpp;
      if (stats_out) stats_out->ccsd_local_contraction_flops += wpp;
    }
  }

  // Precompute per-orbital e_oo_t1_orb[o] = h_t1_orb[o][:, ao_sub] * L_occ[ao_sub, orb_occ_nbrs[o]]
  // ONCE per orbital o (15x fewer FLOPs than recomputing inside the 4.4c pair loop!).
  std::vector<std::vector<double>> e_oo_t1_orb(t1_nonzero ? n_occ : 0);
  if (t1_nonzero) {
    for (std::size_t o = 0; o < n_occ; ++o) {
      const std::size_t mu_sz = ctx.aux_union_k[o].size();
      const auto& nbrs = ctx.orb_occ_nbrs[o];
      const std::size_t nn = nbrs.size();
      if (mu_sz == 0 || nn == 0 || h_t1_orb[o].empty()) continue;
      e_oo_t1_orb[o].assign(mu_sz * nn, 0.0);
      std::vector<std::size_t> ao_sub;
      ao_sub.reserve(ctx.orb_ao_occ_nbrs[o].size());
      for (std::size_t mu : ctx.orb_ao_occ_nbrs[o]) {
        double hmax = 0.0;
        for (std::size_t q = 0; q < mu_sz; ++q) {
          hmax = std::max(hmax, std::abs(h_t1_orb[o][q * nbf + mu]));
        }
        if (hmax > 1.0e-14) ao_sub.push_back(mu);
      }
      const std::size_t d_sub = ao_sub.size();
      if (d_sub == 0) continue;
      std::vector<double> h_sub(mu_sz * d_sub, 0.0), l_sub(d_sub * nn, 0.0);
      for (std::size_t q = 0; q < mu_sz; ++q) {
        const double* srow = h_t1_orb[o].data() + q * nbf;
        double* drow = h_sub.data() + q * d_sub;
        for (std::size_t u = 0; u < d_sub; ++u) drow[u] = srow[ao_sub[u]];
      }
      for (std::size_t c = 0; c < nn; ++c) {
        const double* lo = ctx.l_occ_cols.data() + nbrs[c] * nbf;
        for (std::size_t u = 0; u < d_sub; ++u) l_sub[u * nn + c] = lo[ao_sub[u]];
      }
      tensor::cpu_gemm('N', 'N', mu_sz, nn, d_sub, h_sub.data(), l_sub.data(),
                       e_oo_t1_orb[o].data(), 1.0, 0.0, plan);
      flops_acc += 2 * mu_sz * nn * d_sub;
    }
  }

  // (4.4b) Direct g_vovo + (4.4c) Hole-hole ladder W_oooo in sp.fit (m_p, r_p)!
  std::vector<std::vector<double>> bvo_q_i(n_pairs), bvo_q_j(n_pairs);
  std::vector<std::vector<double>> bt_oo_i_cache(cache_out ? n_pairs : 0);
  std::vector<std::vector<double>> bt_oo_j_cache(cache_out ? n_pairs : 0);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (r == 0 || mp == 0) continue;
    const double* lp = fit_l_ptr(sp.fit, ref);

    // Compact O(1) lam_h_pno on ao_lam filtered by exact product bound |L_occ[mu,k]|*max|t1_q[k,:]|
    // > 1e-14!
    const auto& ao_p = ctx.ao_pno[pid];
    const auto& act_k_p = t1_act_k_pairs[pid];
    std::vector<unsigned char> mark_lam(nbf, 0);
    for (std::size_t mu : ao_p) mark_lam[mu] = 1;
    for (std::size_t idx = 0; idx < act_k_p.size(); ++idx) {
      const std::size_t k = act_k_p[idx];
      double tmax = 0.0;
      const double* tq = t1_act_q_pairs[pid].data() + idx * r;
      for (std::size_t a = 0; a < r; ++a) tmax = std::max(tmax, std::abs(tq[a]));
      const double* lo = ctx.l_occ_cols.data() + k * nbf;
      for (std::size_t mu : ctx.ao_occ[k]) {
        if (std::abs(lo[mu]) * tmax > 1.0e-14) mark_lam[mu] = 1;
      }
    }
    std::vector<std::size_t> ao_lam;
    ao_lam.reserve(ao_p.size() + 32);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (mark_lam[mu]) ao_lam.push_back(mu);
    }
    const std::size_t d_lam = ao_lam.size();
    std::vector<double> lam_sub(d_lam * r, 0.0);
    for (std::size_t u = 0; u < d_lam; ++u) {
      std::copy_n(ctx.c_pno_ao[pid].data() + ao_lam[u] * r, r, lam_sub.data() + u * r);
    }
    if (!act_k_p.empty()) {
      const std::size_t nk = act_k_p.size();
      std::vector<double> l_sub_k(d_lam * nk, 0.0);
      for (std::size_t idx = 0; idx < nk; ++idx) {
        const double* lo = ctx.l_occ_cols.data() + act_k_p[idx] * nbf;
        for (std::size_t u = 0; u < d_lam; ++u) l_sub_k[u * nk + idx] = lo[ao_lam[u]];
      }
      tensor::cpu_gemm('N', 'N', d_lam, r, nk, l_sub_k.data(), t1_act_q_pairs[pid].data(),
                       lam_sub.data(), -1.0, 1.0, plan);
      flops_acc += 2 * d_lam * r * nk;
    }

    auto add_cached_h_t1_cols = [&](std::size_t o, const std::vector<std::size_t>& active_aux,
                                    const std::vector<std::size_t>& cols, double* h_sub_out) {
      if (!t1_nonzero || h_t1_orb[o].empty() || cols.empty()) return;
      const std::size_t m = active_aux.size();
      const std::size_t nc = cols.size();
      const auto& pos_row = ctx.aux_pos_k[o];
      const auto& src_orb = h_t1_orb[o];
      for (std::size_t q = 0; q < m; ++q) {
        const double* srow = src_orb.data() + pos_row[active_aux[q]] * nbf;
        double* drow = h_sub_out + q * nc;
        for (std::size_t u = 0; u < nc; ++u) drow[u] += srow[cols[u]];
      }
    };

    std::vector<double> h_sub;
    gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, sp.i, sp.fit.active_aux, ao_lam, h_sub,
                      flops_acc);
    if (t1_nonzero) add_cached_h_t1_cols(sp.i, sp.fit.active_aux, ao_lam, h_sub.data());
    std::vector<double> e_vo_i(mp * r, 0.0);
    if (d_lam > 0) {
      tensor::cpu_gemm('N', 'N', mp, r, d_lam, h_sub.data(), lam_sub.data(), e_vo_i.data(), 1.0,
                       0.0, plan);
    }
    bvo_q_i[pid].assign(mp * r, 0.0);
    tensor::cpu_gemm('N', 'N', mp, r, mp, lp, e_vo_i.data(), bvo_q_i[pid].data(), 1.0, 0.0, plan);
    flops_acc += 2 * mp * r * (d_lam + mp);

    if (sp.i == sp.j) {
      bvo_q_j[pid] = bvo_q_i[pid];
      tensor::cpu_gemm('T', 'N', r, r, mp, bvo_q_i[pid].data(), bvo_q_i[pid].data(),
                       r2_pno_out[pid].data(), 1.0, 1.0, plan);
      flops_acc += 2 * mp * r * r;
    } else {
      gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, sp.j, sp.fit.active_aux, ao_lam, h_sub,
                        flops_acc);
      if (t1_nonzero) add_cached_h_t1_cols(sp.j, sp.fit.active_aux, ao_lam, h_sub.data());
      std::vector<double> e_vo_j(mp * r, 0.0);
      if (d_lam > 0) {
        tensor::cpu_gemm('N', 'N', mp, r, d_lam, h_sub.data(), lam_sub.data(), e_vo_j.data(), 1.0,
                         0.0, plan);
      }
      bvo_q_j[pid].assign(mp * r, 0.0);
      tensor::cpu_gemm('N', 'N', mp, r, mp, lp, e_vo_j.data(), bvo_q_j[pid].data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', r, r, mp, bvo_q_i[pid].data(), bvo_q_j[pid].data(),
                       r2_pno_out[pid].data(), 1.0, 1.0, plan);
      flops_acc += 2 * mp * r * (d_lam + mp + r);
    }

    // (4.4c) Hole-hole ladder W_oooo in sp.fit (reusing static b_oo0_pair & b_ov_pair!).
    const auto& occ_list = ctx.pair_occ_list[pid];
    const auto& occ_pos = ctx.pair_occ_pos[pid];
    const std::size_t n_loc_occ = occ_list.size();
    if (n_loc_occ == 0) continue;

    std::vector<double> bt_oo_i = ctx.b_oo0_pair_i[pid];
    std::vector<double> bt_oo_j;
    if (t1_nonzero) {
      auto add_orb_t1_oo = [&](std::size_t o, std::vector<double>& bt_dst) {
        if (e_oo_t1_orb[o].empty()) return;
        const std::size_t nn = ctx.orb_occ_nbrs[o].size();
        const auto& apos = ctx.aux_pos_k[o];
        const auto& npos = ctx.orb_occ_nbr_pos[o];
        const auto& src = e_oo_t1_orb[o];
        std::vector<double> e_oo_t1(mp * n_loc_occ, 0.0);
        for (std::size_t q = 0; q < mp; ++q) {
          const double* srow = src.data() + apos[sp.fit.active_aux[q]] * nn;
          double* drow = e_oo_t1.data() + q * n_loc_occ;
          for (std::size_t c = 0; c < n_loc_occ; ++c) drow[c] = srow[npos[occ_list[c]]];
        }
        tensor::cpu_gemm('N', 'N', mp, n_loc_occ, mp, lp, e_oo_t1.data(), bt_dst.data(), 1.0, 1.0,
                         plan);
        flops_acc += 2 * mp * mp * n_loc_occ;
      };
      add_orb_t1_oo(sp.i, bt_oo_i);
      if (sp.i == sp.j) {
        bt_oo_j = bt_oo_i;
      } else {
        bt_oo_j = ctx.b_oo0_pair_j[pid];
        add_orb_t1_oo(sp.j, bt_oo_j);
      }
    } else {
      bt_oo_j = (sp.i == sp.j) ? bt_oo_i : ctx.b_oo0_pair_j[pid];
    }
    if (cache_out) {
      bt_oo_i_cache[pid] = bt_oo_i;
      if (sp.i != sp.j) bt_oo_j_cache[pid] = bt_oo_j;
    }

    // Assemble W_mat[pk, pl] = (bt_oo_i^T * bt_oo_j) + (b_kqt * b_kq^T) restricting the b_kq term
    // strictly to orbitals in pair_bov_occ[pid] (outside which b_kq == 0 identically!).
    std::vector<double> w_mat(n_loc_occ * n_loc_occ, 0.0);
    tensor::cpu_gemm('T', 'N', n_loc_occ, n_loc_occ, mp, bt_oo_i.data(), bt_oo_j.data(),
                     w_mat.data(), 1.0, 0.0, plan);
    flops_acc += 2 * n_loc_occ * n_loc_occ * mp;
    const auto& bov_pos = ctx.pair_bov_pos[pid];
    std::vector<std::pair<std::size_t, std::size_t>> bov_sub;
    bov_sub.reserve(n_loc_occ);
    for (std::size_t c = 0; c < n_loc_occ; ++c) {
      const std::size_t bslot = bov_pos[occ_list[c]];
      if (bslot != kInvalidSlot) bov_sub.emplace_back(c, bslot);
    }
    const std::size_t n_bov_c = bov_sub.size();
    if (n_bov_c > 0) {
      std::vector<double> b_kq_sub(n_bov_c * mp * r, 0.0), b_kqt_sub(n_bov_c * mp * r, 0.0);
      for (std::size_t u = 0; u < n_bov_c; ++u) {
        std::copy_n(ctx.b_ov_dress[pid].data() + bov_sub[u].second * mp * r, mp * r,
                    b_kq_sub.data() + u * mp * r);
      }
      std::vector<double> t2_self;
      build_self_weighted_t2_local(sp, options, t2_self);
      tensor::cpu_gemm('N', 'N', n_bov_c * mp, r, r, b_kq_sub.data(), t2_self.data(),
                       b_kqt_sub.data(), 1.0, 0.0, plan);
      std::vector<double> w_bov(n_bov_c * n_bov_c, 0.0);
      tensor::cpu_gemm('N', 'T', n_bov_c, n_bov_c, mp * r, b_kqt_sub.data(), b_kq_sub.data(),
                       w_bov.data(), 1.0, 0.0, plan);
      for (std::size_t u = 0; u < n_bov_c; ++u) {
        const std::size_t pu = bov_sub[u].first;
        for (std::size_t v = 0; v < n_bov_c; ++v) {
          w_mat[pu * n_loc_occ + bov_sub[v].first] += w_bov[u * n_bov_c + v];
        }
      }
      flops_acc += 2 * n_bov_c * mp * r * (r + n_bov_c);
    }

    for (std::size_t qid : overlapping_pairs[pid]) {
      const auto& sq = pairs[qid];
      const std::size_t rq = sq.r_pno;
      if (rq == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
      const double s_max = get_pno_overlap_max(pid, qid);
      if (s_max <= 1.0e-15) continue;
      const std::size_t pi = occ_pos[sq.i], pj = occ_pos[sq.j];
      const double w_ij = w_mat[pi * n_loc_occ + pj];
      const double w_ji = (sq.i != sq.j) ? w_mat[pj * n_loc_occ + pi] : 0.0;
      const double s2 = s_max * s_max;
      if (std::abs(w_ij) * s2 <= 1.0e-18 && std::abs(w_ji) * s2 <= 1.0e-18) continue;
      const auto& s_pq = get_pno_overlap(pid, qid);
      std::vector<double> sq_tc;
      build_coupled_t2_local(sq, options, sq_tc);
      auto add_tr = [&](double w_val, const std::vector<double>& m_q) {
        if (std::abs(w_val) * s2 <= 1.0e-18) return;
        const std::size_t req_tr =
            sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_tr);
        const auto tr_out = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = m_q.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t idx = 0; idx < r * r; ++idx)
          r2_pno_out[pid][idx] += w_val * tr_out.y_p[idx];
        const std::size_t wtr =
            sparse_aot::sparse_cc_pair_transfer_contract_contraction_work(1, 1, r, rq);
        flops_acc += wtr;
        if (stats_out) {
          stats_out->ccsd_local_contraction_flops += wtr;
          stats_out->ccsd_transferred_elements += r * rq;
        }
      };
      add_tr(w_ij, sq_tc);
      if (sq.i != sq.j && std::abs(w_ji) * s2 > 1.0e-18) {
        std::vector<double> sq_tc_t(rq * rq, 0.0);
        for (std::size_t a = 0; a < rq; ++a)
          for (std::size_t b = 0; b < rq; ++b) sq_tc_t[a * rq + b] = sq_tc[b * rq + a];
        add_tr(w_ji, sq_tc_t);
      }
    }
  }

  // (4.4d) Symmetrized H_ij + H_ji^T: F_vv_pairs * T2_self, F_oo transfer, Coulomb ring!
  std::vector<std::vector<double>> h_ij(n_pairs), h_ji(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (r == 0) continue;
    h_ij[pid].assign(r * r, 0.0);
    if (sp.i != sp.j) h_ji[pid].assign(r * r, 0.0);

    std::vector<double> t2_self;
    build_self_weighted_t2_local(sp, options, t2_self);
    tensor::cpu_gemm('N', 'N', r, r, r, f_vv_pairs[pid].data(), t2_self.data(), h_ij[pid].data(),
                     1.0, 1.0, plan);
    if (sp.i != sp.j) {
      tensor::cpu_gemm('N', 'T', r, r, r, f_vv_pairs[pid].data(), t2_self.data(), h_ji[pid].data(),
                       1.0, 1.0, plan);
    }
    flops_acc += 2 * (sp.i == sp.j ? 1 : 2) * r * r * r;

    auto add_foo_term = [&](std::size_t occ_a, std::size_t occ_b, std::vector<double>& h_dst) {
      for (std::size_t k : cc_neighbors[occ_b]) {
        const double fki = f_oo_out[k * n_occ + occ_a];
        if (std::abs(fki) <= 1.0e-16) continue;
        const std::size_t qid = cc_pair_lookup[k * n_occ + occ_b];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rq = sq.r_pno;
        if (rq == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
        const auto& s_pq = get_pno_overlap(pid, qid);
        std::vector<double> sq_tc, sq_dir(rq * rq, 0.0);
        build_coupled_t2_local(sq, options, sq_tc);
        if (k <= occ_b) {
          sq_dir = std::move(sq_tc);
        } else {
          for (std::size_t a = 0; a < rq; ++a)
            for (std::size_t b = 0; b < rq; ++b) sq_dir[a * rq + b] = sq_tc[b * rq + a];
        }
        const std::size_t req_tr =
            sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_tr);
        const auto tr_out = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_dir.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t idx = 0; idx < r * r; ++idx) h_dst[idx] -= fki * tr_out.y_p[idx];
        const std::size_t wtr =
            sparse_aot::sparse_cc_pair_transfer_contract_contraction_work(1, 1, r, rq);
        flops_acc += wtr;
        if (stats_out) {
          stats_out->ccsd_local_contraction_flops += wtr;
          stats_out->ccsd_transferred_elements += r * rq;
        }
      }
    };
    add_foo_term(sp.i, sp.j, h_ij[pid]);
    if (sp.i != sp.j) add_foo_term(sp.j, sp.i, h_ji[pid]);

    if (mp > 0) {
      const std::size_t req_cr =
          sparse_aot::sparse_cc_pair_coulomb_ring_arena_elements(mp, 1, r, 1);
      ensure_arena(aot_arena, req_cr);
      const auto cr_ij = sparse_aot::run_sparse_cc_pair_coulomb_ring_cpu(
          mp, 1, r, 1,
          sparse_aot::sparse_cc_pair_coulomb_ring_Inputs{
              .bvo_q = bvo_q_j[pid].data(), .xa_q = xa_q[pid].data(), .xb_q = xb_q[pid].data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      for (std::size_t idx = 0; idx < r * r; ++idx) h_ij[pid][idx] += cr_ij.h_coul[idx];
      const std::size_t wcr = sparse_aot::sparse_cc_pair_coulomb_ring_contraction_work(mp, 1, r, 1);
      flops_acc += wcr;
      if (stats_out) stats_out->ccsd_local_contraction_flops += wcr;
      if (sp.i != sp.j) {
        const auto cr_ji = sparse_aot::run_sparse_cc_pair_coulomb_ring_cpu(
            mp, 1, r, 1,
            sparse_aot::sparse_cc_pair_coulomb_ring_Inputs{
                .bvo_q = bvo_q_i[pid].data(), .xa_q = xb_q[pid].data(), .xb_q = xa_q[pid].data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t idx = 0; idx < r * r; ++idx) h_ji[pid][idx] += cr_ji.h_coul[idx];
        flops_acc += wcr;
        if (stats_out) stats_out->ccsd_local_contraction_flops += wcr;
      }
    }
  }

  // (4.4e) Strictly O(N) factored Exchange W1_ex & W2 ring + sparse bare g_vvoo in orb_fit[k]!
  // Factor (L_k H_l)^T (L_k H_k) = H_l[:, ao_h_orb[l]]^T * g_h_k_sub[k] and R_jl^T R_ij = S_{jl,ij}
  // to eliminate ALL dk x dk k_kl_ao, dk x dr w1/w2, and nbf x nbf g_ao_mat GEMMs!
  (void)use_ao_ring;
  (void)u_pno;

  // Exact O(N) c_pno_eff[pid] = (C_vir - L_occ * T1) * Q_p = C_pno[pid] - L_occ * (T1 * Q_p),
  // reusing precomputed compact t1_act_k_pairs / t1_act_q_pairs (exact S_ao projection)!
  std::vector<std::vector<double>> c_pno_eff(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const std::size_t r = pairs[pid].r_pno;
    if (r == 0) continue;
    c_pno_eff[pid] = ctx.c_pno_ao[pid];
    if (t1_nonzero && !t1_act_k_pairs[pid].empty()) {
      const auto& act_k = t1_act_k_pairs[pid];
      const auto& t1_q = t1_act_q_pairs[pid];
      for (std::size_t idx = 0; idx < act_k.size(); ++idx) {
        const std::size_t o = act_k[idx];
        const double* lo = ctx.l_occ_cols.data() + o * nbf;
        const double* tq = t1_q.data() + idx * r;
        for (std::size_t mu : ctx.ao_occ[o]) {
          const double lv = lo[mu];
          double* dst = c_pno_eff[pid].data() + mu * r;
          for (std::size_t a = 0; a < r; ++a) dst[a] -= lv * tq[a];
        }
        flops_acc += 2 * r * ctx.ao_occ[o].size();
      }
    }
  }

  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> exch_nz_pairs_cache(
      cache_out ? n_occ : 0);
  std::vector<std::vector<std::size_t>> exch_ao_rho_k_cache(cache_out ? n_occ : 0);
  std::vector<std::vector<double>> exch_g_nz_all_cache(cache_out ? n_occ : 0);
  std::vector<std::vector<std::vector<std::vector<double>>>> exch_g1_ksl_cache(cache_out ? n_occ
                                                                                         : 0);
  std::vector<std::vector<std::vector<std::vector<double>>>> exch_g2_ksl_cache(cache_out ? n_occ
                                                                                         : 0);
  std::vector<std::vector<std::vector<std::vector<double>>>> exch_w1_p_cache(cache_out ? n_occ : 0);
  std::vector<std::vector<std::vector<std::vector<double>>>> exch_w2_p_cache(cache_out ? n_occ : 0);

#if GENERATIVEQC_HAS_CUDA
  std::vector<SparseCudaExchKey> exch_resident_keys;
  if (options.use_cuda && cuda_ctx != nullptr && ctx.exch_total_keys > 0) {
    exch_resident_keys.resize(ctx.exch_total_keys);
    for (std::size_t ko = 0; ko < n_occ; ++ko) {
      const std::size_t mko = ctx.orb_fit[ko].active_aux.size();
      const std::size_t rko = ctx.exch_i_rtot[ko];
      const std::size_t base = ctx.exch_key_offsets[ko];
      for (std::size_t ls = 0; ls < ctx.exch_e_kl[ko].size(); ++ls) {
        const auto& ek = ctx.exch_e_kl[ko][ls];
        exch_resident_keys[base + ls] = SparseCudaExchKey{
            .m = ek.empty() ? 0 : mko, .r = ek.empty() ? 0 : rko, .e_kl = ek.data()};
      }
    }
  }
#endif

  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& j_list = two_hop_neighbors[k];
    const std::size_t nj = j_list.size();
    const auto& ofit = ctx.orb_fit[k];
    const std::size_t mk = ofit.active_aux.size();
    const auto& ao_hk = ctx.ao_h_orb[k];
    const std::size_t d_hk = ao_hk.size();
    if (nj == 0 || mk == 0 || d_hk == 0) continue;
    const double* lk = fit_l_ptr(ofit, ref);

    // 1) Compact aux-space exchange ring blocks g1_ksl, g2_ksl [mk, rl] using static exch_g_kq[k]
    //    and static exch_e_kl[k][ls] = H_l * C_ik (ZERO d_hl GEMMs, inner dim mk ~ 57 O(1)!).
    std::vector<std::vector<std::vector<double>>> g1_ksl(nj), g2_ksl(nj);
    for (std::size_t s = 0; s < nj; ++s) {
      const std::size_t j = j_list[s];
      const auto& nbrs_j = cc_neighbors[j];
      const std::size_t nl_j = nbrs_j.size();
      g1_ksl[s].resize(nl_j);
      g2_ksl[s].resize(nl_j);
      for (std::size_t l_idx = 0; l_idx < nl_j; ++l_idx) {
        const std::size_t l = nbrs_j[l_idx];
        const std::size_t qid = cc_pair_lookup[j * n_occ + l];
        if (qid == kInvalidPair) continue;
        const std::size_t qi = ctx.exch_g_qpos[k][qid];
        if (qi == kInvalidSlot) continue;
        const auto& sq = pairs[qid];
        const std::size_t rl = sq.r_pno;
        const double* g_jl = ctx.exch_g_kq[k][qi].data();
        std::vector<double> sq_tc;
        build_coupled_t2_local(sq, options, sq_tc);
        g1_ksl[s][l_idx].assign(mk * rl, 0.0);
        g2_ksl[s][l_idx].assign(mk * rl, 0.0);
        const char tr_w1 = (j <= l) ? 'T' : 'N';
        const char tr_w2 = (j <= l) ? 'N' : 'T';
        tensor::cpu_gemm('N', tr_w1, mk, rl, rl, g_jl, sq_tc.data(), g1_ksl[s][l_idx].data(), -0.5,
                         0.0, plan);
        tensor::cpu_gemm('N', tr_w2, mk, rl, rl, g_jl, sq_tc.data(), g2_ksl[s][l_idx].data(), -0.5,
                         0.0, plan);
        flops_acc += 4 * mk * rl * rl;
      }
    }

    // 2) Reuse static exact product-bound bare exchange nz_pairs[k] (zero 3c filter scan!).
    const auto& ao_ik_k = ctx.exch_ao_ik_static[k];
    const auto& ao_rho_k = ctx.exch_ao_rho_static[k];
    const auto& nz_pairs = ctx.exch_nz_pairs_static[k];
    const std::size_t d_ik_k = ao_ik_k.size();
    const std::size_t d_rho_k = ao_rho_k.size();
    const std::size_t n_nz = nz_pairs.size();
    std::vector<std::size_t> ik_pos(nbf, kInvalidSlot), rho_pos(nbf, kInvalidSlot);
    for (std::size_t u = 0; u < d_ik_k; ++u) ik_pos[ao_ik_k[u]] = u;
    for (std::size_t u = 0; u < d_rho_k; ++u) rho_pos[ao_rho_k[u]] = u;

    // Group sorted active_aux into contiguous spans for vectorized memcpy gathering into t_k_nz.
    std::vector<std::pair<std::size_t, std::size_t>> aux_runs;
    for (std::size_t q = 0; q < mk;) {
      const std::size_t start = ofit.active_aux[q];
      std::size_t len = 1;
      while (q + len < mk && ofit.active_aux[q + len] == start + len) ++len;
      aux_runs.emplace_back(start, len);
      q += len;
    }
    std::vector<double> t_k_nz(n_nz * mk, 0.0);
    for (std::size_t idx = 0; idx < n_nz; ++idx) {
      const auto [rho, nu] = nz_pairs[idx];
      const double* src = ref.df.three_center.data() + (rho * nbf + nu) * naux;
      double* dst = t_k_nz.data() + idx * mk;
      std::size_t off = 0;
      for (const auto& [start, len] : aux_runs) {
        std::copy_n(src + start, len, dst + off);
        off += len;
      }
    }

    std::vector<double> lp_j_sub(nj * d_hk, 0.0);
    for (std::size_t s = 0; s < nj; ++s) {
      const double* lprow = lam_p_ao.data() + j_list[s] * nbf;
      double* dst = lp_j_sub.data() + s * d_hk;
      for (std::size_t u = 0; u < d_hk; ++u) dst[u] = lprow[ao_hk[u]];
    }
    std::vector<double> g_kj_all(mk * nj, 0.0);
    tensor::cpu_gemm('N', 'T', mk, nj, d_hk, ctx.g_h_k_sub[k].data(), lp_j_sub.data(),
                     g_kj_all.data(), 1.0, 0.0, plan);
    flops_acc += 2 * mk * nj * d_hk;

    std::vector<double> g_nz_all(nj * n_nz, 0.0);
    if (n_nz > 0) {
      tensor::cpu_gemm('T', 'T', nj, n_nz, mk, g_kj_all.data(), t_k_nz.data(), g_nz_all.data(), 1.0,
                       0.0, plan);
      flops_acc += 2 * nj * n_nz * mk;
    }

    // 3) Batched BLAS-3 (or resident-E_kl GPU) assembly of w1_p, w2_p across all (s, l) per k!
    const std::size_t r_k_tot = ctx.exch_i_rtot[k];
    const std::size_t n_ls = ctx.exch_e_kl[k].size();
    struct ExchColSlice {
      std::size_t ls{kInvalidSlot};
      std::size_t col_off{0};
      std::size_t qid{kInvalidPair};
      std::size_t rl{0};
    };
    std::vector<std::size_t> ls_ncols(n_ls, 0);
    std::vector<std::vector<ExchColSlice>> sl_slices(nj);
    for (std::size_t s = 0; s < nj; ++s) {
      const std::size_t j = j_list[s];
      const auto& nbrs_j = cc_neighbors[j];
      sl_slices[s].resize(nbrs_j.size());
      for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
        if (g1_ksl[s][l_idx].empty()) continue;
        const std::size_t l = nbrs_j[l_idx];
        const std::size_t ls = ctx.exch_l_pos[k][l];
        if (ls == kInvalidSlot || ls >= n_ls || ctx.exch_e_kl[k][ls].empty()) continue;
        const std::size_t qid = cc_pair_lookup[j * n_occ + l];
        const std::size_t rl = pairs[qid].r_pno;
        sl_slices[s][l_idx] = ExchColSlice{ls, ls_ncols[ls], qid, rl};
        ls_ncols[ls] += 2 * rl;
      }
    }
    std::vector<std::vector<double>> g_cat(n_ls), m_cat(n_ls);
    for (std::size_t ls = 0; ls < n_ls; ++ls) {
      if (ls_ncols[ls] > 0 && r_k_tot > 0) {
        g_cat[ls].assign(mk * ls_ncols[ls], 0.0);
        m_cat[ls].assign(r_k_tot * ls_ncols[ls], 0.0);
      }
    }
    for (std::size_t s = 0; s < nj; ++s) {
      const auto& nbrs_j = cc_neighbors[j_list[s]];
      for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
        const auto& sl = sl_slices[s][l_idx];
        if (sl.ls == kInvalidSlot || g_cat[sl.ls].empty()) continue;
        const std::size_t ncol = ls_ncols[sl.ls];
        const double* g1p = g1_ksl[s][l_idx].data();
        const double* g2p = g2_ksl[s][l_idx].data();
        double* dst = g_cat[sl.ls].data();
        for (std::size_t q = 0; q < mk; ++q) {
          std::copy_n(g1p + q * sl.rl, sl.rl, dst + q * ncol + sl.col_off);
          std::copy_n(g2p + q * sl.rl, sl.rl, dst + q * ncol + sl.col_off + sl.rl);
        }
      }
    }
#if GENERATIVEQC_HAS_CUDA
    if (options.use_cuda && cuda_ctx != nullptr && r_k_tot > 0 && n_ls > 0) {
      std::vector<SparseCudaExchGemmItem> gpu_items;
      gpu_items.reserve(n_ls);
      const std::size_t key_base = ctx.exch_key_offsets[k];
      for (std::size_t ls = 0; ls < n_ls; ++ls) {
        if (ls_ncols[ls] == 0 || m_cat[ls].empty()) continue;
        gpu_items.push_back(SparseCudaExchGemmItem{
            .key_idx = key_base + ls,
            .m = mk,
            .r = r_k_tot,
            .n_cols = ls_ncols[ls],
            .e_kl = ctx.exch_e_kl[k][ls].data(),
            .rhs = g_cat[ls].data(),
            .out = m_cat[ls].data(),
        });
      }
      if (!gpu_items.empty()) {
        flops_acc += run_sparse_dlpno_exch_ring_batch_cuda(
            /*transpose_e=*/true, ctx.cuda_exch_e_generation, exch_resident_keys, gpu_items,
            options.device_memory_budget_bytes, cuda_ctx, fwd_cuda_tel);
      }
    } else
#endif
    {
      for (std::size_t ls = 0; ls < n_ls; ++ls) {
        if (ls_ncols[ls] == 0 || m_cat[ls].empty()) continue;
        tensor::cpu_gemm('T', 'N', r_k_tot, ls_ncols[ls], mk, ctx.exch_e_kl[k][ls].data(),
                         g_cat[ls].data(), m_cat[ls].data(), 1.0, 0.0, plan);
        flops_acc += 2 * r_k_tot * mk * ls_ncols[ls];
      }
    }

    if (cache_out) {
      exch_w1_p_cache[k].resize(nj);
      exch_w2_p_cache[k].resize(nj);
    }
    std::vector<double> g_ao_sub(d_rho_k * d_ik_k, 0.0);
    for (std::size_t s = 0; s < nj; ++s) {
      const std::size_t j = j_list[s];
      const auto& nbrs_j = cc_neighbors[j];
      struct ActiveI {
        std::size_t i, pid_ik, pid_ij, r_ik, r_ij, off_ik, k_off;
      };
      std::vector<ActiveI> act_i;
      act_i.reserve(nbrs_j.size());
      std::size_t r_ik_tot = 0;
      for (std::size_t i : nbrs_j) {
        const std::size_t pid_ik = cc_pair_lookup[i * n_occ + k];
        const std::size_t pid_ij = cc_pair_lookup[i * n_occ + j];
        if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
        const auto& sp_ij = pairs[pid_ij];
        const auto& sp_ik = pairs[pid_ik];
        if (sp_ij.r_pno == 0 || sp_ik.r_pno == 0 || pair_cc_weight_of(sp_ik, options) <= 0.0)
          continue;
        const std::size_t k_idx = ctx.exch_i_pos[k][i];
        if (k_idx == kInvalidSlot) continue;
        act_i.push_back(ActiveI{i, pid_ik, pid_ij, sp_ik.r_pno, sp_ij.r_pno, r_ik_tot,
                                ctx.exch_i_offs[k][k_idx]});
        r_ik_tot += sp_ik.r_pno;
      }
      if (act_i.empty()) continue;

      std::vector<std::vector<double>> w1_list(act_i.size()), w2_list(act_i.size());
      for (std::size_t ii = 0; ii < act_i.size(); ++ii) {
        w1_list[ii].assign(act_i[ii].r_ik * act_i[ii].r_ij, 0.0);
        w2_list[ii].assign(act_i[ii].r_ik * act_i[ii].r_ij, 0.0);
      }

      std::vector<double> m1_i, m2_i;
      for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
        const auto& sl = sl_slices[s][l_idx];
        if (sl.ls == kInvalidSlot || m_cat[sl.ls].empty()) continue;
        const std::size_t ncol = ls_ncols[sl.ls];
        const double* mbase = m_cat[sl.ls].data();
        for (std::size_t ii = 0; ii < act_i.size(); ++ii) {
          const auto& ai = act_i[ii];
          const double smax = get_pno_overlap_max(sl.qid, ai.pid_ij);
          if (smax <= 1.0e-15) continue;
          const auto& s_ql_ij = get_pno_overlap(sl.qid, ai.pid_ij);
          m1_i.resize(ai.r_ik * sl.rl);
          m2_i.resize(ai.r_ik * sl.rl);
          for (std::size_t a = 0; a < ai.r_ik; ++a) {
            const double* mrow = mbase + (ai.k_off + a) * ncol + sl.col_off;
            std::copy_n(mrow, sl.rl, m1_i.data() + a * sl.rl);
            std::copy_n(mrow + sl.rl, sl.rl, m2_i.data() + a * sl.rl);
          }
          tensor::cpu_gemm('N', 'N', ai.r_ik, ai.r_ij, sl.rl, m1_i.data(), s_ql_ij.data(),
                           w1_list[ii].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'N', ai.r_ik, ai.r_ij, sl.rl, m2_i.data(), s_ql_ij.data(),
                           w2_list[ii].data(), 1.0, 1.0, plan);
          flops_acc += 4 * ai.r_ik * ai.r_ij * sl.rl;
        }
      }

      // Batched compact bare g_ao_sub * c_ik_sub (sparse when banded, BLAS-3 when dense)!
      if (n_nz > 0) {
        const double* g_nz_s = g_nz_all.data() + s * n_nz;
        std::vector<double> c_ik_sub(d_ik_k * r_ik_tot, 0.0), gc_sub(d_rho_k * r_ik_tot, 0.0);
        for (const auto& ai : act_i) {
          const double* cp = ctx.c_pno_ao[ai.pid_ik].data();
          for (std::size_t u = 0; u < d_ik_k; ++u) {
            std::copy_n(cp + ao_ik_k[u] * ai.r_ik, ai.r_ik,
                        c_ik_sub.data() + u * r_ik_tot + ai.off_ik);
          }
        }
        if (n_nz * 2 < d_rho_k * d_ik_k) {
          for (std::size_t idx = 0; idx < n_nz; ++idx) {
            const double gv = g_nz_s[idx];
            if (gv == 0.0) continue;
            const auto [rho, nu] = nz_pairs[idx];
            const double* src = c_ik_sub.data() + ik_pos[nu] * r_ik_tot;
            double* dst = gc_sub.data() + rho_pos[rho] * r_ik_tot;
            for (std::size_t c = 0; c < r_ik_tot; ++c) dst[c] += gv * src[c];
          }
          flops_acc += 2 * n_nz * r_ik_tot;
        } else {
          std::fill(g_ao_sub.begin(), g_ao_sub.end(), 0.0);
          for (std::size_t idx = 0; idx < n_nz; ++idx) {
            const auto [rho, nu] = nz_pairs[idx];
            g_ao_sub[rho_pos[rho] * d_ik_k + ik_pos[nu]] = g_nz_s[idx];
          }
          tensor::cpu_gemm('N', 'N', d_rho_k, r_ik_tot, d_ik_k, g_ao_sub.data(), c_ik_sub.data(),
                           gc_sub.data(), 1.0, 0.0, plan);
          flops_acc += 2 * d_rho_k * d_ik_k * r_ik_tot;
        }
        std::vector<double> gc_i, ceff_sub;
        for (std::size_t ii = 0; ii < act_i.size(); ++ii) {
          const auto& ai = act_i[ii];
          gc_i.resize(d_rho_k * ai.r_ik);
          ceff_sub.resize(d_rho_k * ai.r_ij);
          const double* ceff_full = c_pno_eff[ai.pid_ij].data();
          for (std::size_t u = 0; u < d_rho_k; ++u) {
            std::copy_n(gc_sub.data() + u * r_ik_tot + ai.off_ik, ai.r_ik,
                        gc_i.data() + u * ai.r_ik);
            std::copy_n(ceff_full + ao_rho_k[u] * ai.r_ij, ai.r_ij, ceff_sub.data() + u * ai.r_ij);
          }
          tensor::cpu_gemm('T', 'N', ai.r_ik, ai.r_ij, d_rho_k, gc_i.data(), ceff_sub.data(),
                           w2_list[ii].data(), 1.0, 1.0, plan);
          flops_acc += 2 * d_rho_k * ai.r_ik * ai.r_ij;
        }
      }

      for (std::size_t ii = 0; ii < act_i.size(); ++ii) {
        const auto& ai = act_i[ii];
        const std::size_t i = ai.i, pid_ik = ai.pid_ik, pid_ij = ai.pid_ij;
        const std::size_t r_ik = ai.r_ik, r_ij = ai.r_ij;
        const auto& sp_ik = pairs[pid_ik];
        const auto& s_ij_ik = get_pno_overlap(pid_ij, pid_ik);
        std::vector<double> tc_ik, t_ik(r_ik * r_ik, 0.0);
        build_coupled_t2_local(sp_ik, options, tc_ik);
        for (std::size_t a = 0; a < r_ik; ++a) {
          for (std::size_t cc = 0; cc < r_ik; ++cc) {
            t_ik[a * r_ik + cc] = (i <= k) ? tc_ik[a * r_ik + cc] : tc_ik[cc * r_ik + a];
          }
        }
        const std::size_t req_ex =
            sparse_aot::sparse_cc_pair_exchange_ring_arena_elements(1, 1, r_ij, r_ik);
        ensure_arena(aot_arena, req_ex);
        const auto ex_out = sparse_aot::run_sparse_cc_pair_exchange_ring_cpu(
            1, 1, r_ij, r_ik,
            sparse_aot::sparse_cc_pair_exchange_ring_Inputs{.s_pq = s_ij_ik.data(),
                                                            .t_q = t_ik.data(),
                                                            .w1_qp = w1_list[ii].data(),
                                                            .w2_qp = w2_list[ii].data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        auto& h_dst_ij = (i <= j) ? h_ij[pid_ij] : h_ji[pid_ij];
        auto& h_dst_ji = (j <= i) ? h_ij[pid_ij] : h_ji[pid_ij];
        for (std::size_t idx = 0; idx < r_ij * r_ij; ++idx) {
          h_dst_ij[idx] += ex_out.h_ij[idx];
          h_dst_ji[idx] += ex_out.h_ji[idx];
        }
        const std::size_t wex =
            sparse_aot::sparse_cc_pair_exchange_ring_contraction_work(1, 1, r_ij, r_ik);
        flops_acc += wex;
        if (stats_out) {
          stats_out->ccsd_local_contraction_flops += wex;
          stats_out->ccsd_transferred_elements += r_ij * r_ik;
        }
      }
      if (cache_out) {
        exch_w1_p_cache[k][s] = std::move(w1_list);
        exch_w2_p_cache[k][s] = std::move(w2_list);
      }
    }
    (void)lk;
    if (cache_out) {
      exch_nz_pairs_cache[k] = nz_pairs;
      exch_ao_rho_k_cache[k] = ao_rho_k;
      exch_g_nz_all_cache[k] = std::move(g_nz_all);
      exch_g1_ksl_cache[k] = std::move(g1_ksl);
      exch_g2_ksl_cache[k] = std::move(g2_ksl);
    }
  }

  // Symmetrize R2_pno[pid] += H_ij + H_ji^T.
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    if (sp.i == sp.j) {
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          r2_pno_out[pid][a * r + b] += h_ij[pid][a * r + b] + h_ij[pid][b * r + a];
        }
      }
    } else {
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          r2_pno_out[pid][a * r + b] += h_ij[pid][a * r + b] + h_ji[pid][b * r + a];
        }
      }
    }
  }

  if (cache_out != nullptr) {
    cache_out->t1_nonzero = t1_nonzero;
    cache_out->t1_ao = std::move(t1_ao);
    cache_out->lam_p_ao = std::move(lam_p_ao);
    cache_out->h_t1_orb = std::move(h_t1_orb);
    cache_out->l_bra = std::move(l_bra);
    cache_out->l_ket = std::move(l_ket);
    cache_out->n_ao = std::move(n_ao);
    cache_out->m_ao = std::move(m_ao);
    cache_out->c_aux_ft = std::move(c_aux_ft);
    cache_out->df_ao = std::move(df_ao);
    cache_out->f_t = std::move(f_t);
    cache_out->df_oo = std::move(df_oo);
    cache_out->f_oo = f_oo_out;
    cache_out->r1 = r1_out;
    cache_out->r2_pno = r2_pno_out;
    cache_out->c_pno_eff = std::move(c_pno_eff);
    cache_out->e_x_pair_ij = std::move(e_x_pair_ij);
    cache_out->e_x_pair_ji = std::move(e_x_pair_ji);
    cache_out->f_vv_pairs = std::move(f_vv_pairs);
    cache_out->xa_q = std::move(xa_q);
    cache_out->xb_q = std::move(xb_q);
    cache_out->bvo_q_i = std::move(bvo_q_i);
    cache_out->bvo_q_j = std::move(bvo_q_j);
    cache_out->bt_oo_i = std::move(bt_oo_i_cache);
    cache_out->bt_oo_j = std::move(bt_oo_j_cache);
    cache_out->bt_vv_p = std::move(bt_vv_p_cache);
    cache_out->cuda_btvv_generation = g_next_cuda_bvv_gen.fetch_add(1, std::memory_order_relaxed);
    cache_out->dress_act_k = std::move(dress_act_k_cache);
    cache_out->b_ov_loc_kq = std::move(b_ov_loc_kq_cache);
    cache_out->exch_nz_pairs = std::move(exch_nz_pairs_cache);
    cache_out->exch_ao_rho_k = std::move(exch_ao_rho_k_cache);
    cache_out->exch_g_nz_all = std::move(exch_g_nz_all_cache);
    cache_out->exch_g1_ksl = std::move(exch_g1_ksl_cache);
    cache_out->exch_g2_ksl = std::move(exch_g2_ksl_cache);
    cache_out->exch_w1_p = std::move(exch_w1_p_cache);
    cache_out->exch_w2_p = std::move(exch_w2_p_cache);
  }
}

void eval_sparse_local_cc_residual_vjp(
    const SparseReverseState& st, const SparseDlpnoOptions& options,
    const SparseLocalCcForwardCache& c, const std::vector<double>& bar_r1_in,
    const std::vector<std::vector<double>>& bar_r2_in, bool need_integral_vjp,
    std::vector<double>& bar_t1_out, std::vector<std::vector<double>>& bar_t2_out,
    SparseCcsdAdjointOut* pno_adj_out, SparseOrbitalDomainCotangents* cot_out,
    std::size_t& flops_acc
#if GENERATIVEQC_HAS_CUDA
    ,
    SparseCudaTelemetry* rev_cuda_tel
#endif
) {
  namespace sparse_aot = generativeqc::cc::smooth_sparse_cc_aot;
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  const auto& ctx = *st.local_cc_ctx;
  const auto& orb_half_ao = *st.local_3c_orb_half_ao;
  const auto& orb_aux_slot = *st.local_3c_orb_aux_slot;
  const auto& pairs = *st.pairs;
  const auto& t1 = *st.t1;
  const auto& l_occ = *st.l_occ;
  const auto& c_vir = *st.c_vir;
  const auto& f_loc = *st.f_loc;
  const std::size_t n_pairs = pairs.size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t nbf = st.nbf;
  const std::size_t naux = st.naux;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  std::vector<std::vector<double>> pno_ov_flat(n_pairs * n_pairs);
  auto compute_pno_overlap = [&](std::size_t p1, std::size_t p2) -> const std::vector<double>& {
    auto& slot = pno_ov_flat[p1 * n_pairs + p2];
    if (!slot.empty()) return slot;
    const std::size_t r1 = pairs[p1].r_pno, r2 = pairs[p2].r_pno;
    slot.assign(r1 * r2, 0.0);
    if (p1 == p2) {
      for (std::size_t a = 0; a < r1; ++a) slot[a * r1 + a] = 1.0;
    } else if (r1 > 0 && r2 > 0) {
      const auto& rev_slot = pno_ov_flat[p2 * n_pairs + p1];
      if (!rev_slot.empty()) {
        for (std::size_t a = 0; a < r1; ++a) {
          for (std::size_t b = 0; b < r2; ++b) slot[a * r2 + b] = rev_slot[b * r1 + a];
        }
      } else {
        tensor::cpu_gemm('T', 'N', r1, r2, n_vir, pairs[p1].q_pno.data(), pairs[p2].q_pno.data(),
                         slot.data(), 1.0, 0.0, plan);
        flops_acc += 2 * r1 * r2 * n_vir;
      }
    }
    return slot;
  };
  auto accum_bar_s_pq = [&](std::size_t p1, std::size_t p2, const double* bar_s) {
    if (!need_integral_vjp || p1 == p2) return;
    const std::size_t r1 = pairs[p1].r_pno, r2 = pairs[p2].r_pno;
    tensor::cpu_gemm('N', 'T', n_vir, r1, r2, pairs[p2].q_pno.data(), bar_s,
                     pno_adj_out->bar_q_pno[p1].data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'N', n_vir, r2, r1, pairs[p1].q_pno.data(), bar_s,
                     pno_adj_out->bar_q_pno[p2].data(), 1.0, 1.0, plan);
    flops_acc += 4 * n_vir * r1 * r2;
  };
  auto accum_bar_tc = [&](std::size_t pid, const double* bar_tc, bool transposed = false) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const double w_p = pair_cc_weight_of(sp, options);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      double bw_cc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          const double wb = sp.w_pno[b];
          const double btc = transposed ? bar_tc[b * r + a] : bar_tc[a * r + b];
          const double t2v = sp.t2_pno[a * r + b];
          bar_t2_out[pid][a * r + b] += w_p * wa * wb * btc;
          if (need_integral_vjp) {
            bw_cc += wa * wb * t2v * btc;
            pno_adj_out->bar_w_pno[pid][a] += w_p * wb * t2v * btc;
            pno_adj_out->bar_w_pno[pid][b] += w_p * wa * t2v * btc;
          }
        }
      }
      if (need_integral_vjp) pno_adj_out->bar_w_cc_pair[pid] += bw_cc;
    } else {
      double bw_cc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          const double btc = transposed ? bar_tc[b * r + a] : bar_tc[a * r + b];
          bar_t2_out[pid][a * r + b] += w_p * btc;
          if (need_integral_vjp && options.mode != SmoothPnoMode::FullCanonical) {
            bw_cc += sp.t2_pno[a * r + b] * btc;
          }
        }
      }
      if (need_integral_vjp && options.mode != SmoothPnoMode::FullCanonical) {
        pno_adj_out->bar_w_cc_pair[pid] += bw_cc;
      }
    }
  };
  auto accum_bar_t2_self = [&](std::size_t pid, const double* bar_ts) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          const double wb = sp.w_pno[b];
          const double bts = bar_ts[a * r + b];
          const double t2v = sp.t2_pno[a * r + b];
          bar_t2_out[pid][a * r + b] += wa * wb * bts;
          if (need_integral_vjp) {
            pno_adj_out->bar_w_pno[pid][a] += wb * t2v * bts;
            pno_adj_out->bar_w_pno[pid][b] += wa * t2v * bts;
          }
        }
      }
    } else {
      for (std::size_t idx = 0; idx < r * r; ++idx) bar_t2_out[pid][idx] += bar_ts[idx];
    }
  };

  bar_t1_out.assign(ov, 0.0);
  bar_t2_out.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    bar_t2_out[pid].assign(pairs[pid].r_pno * pairs[pid].r_pno, 0.0);
  }
  std::vector<double> bar_t1_ao(n_occ * nbf, 0.0);
  // Compact O(1)-per-pair accumulator for bar_t1_out += sum_p (bar_t1_q * Q_p^T) = (bar_t1_ao_s) *
  // C_vir (kept strictly separate from bar_t1_ao so it never leaks into cot_out->bar_c_vir!).
  std::vector<double> bar_t1_ao_s(n_occ * nbf, 0.0);
  auto accum_bar_t1_q_to_ao_s = [&](std::size_t pid, const std::vector<std::size_t>& occ_ids,
                                    const double* bar_t1_q_sub) {
    const std::size_t n_o = occ_ids.size();
    const std::size_t rp = pairs[pid].r_pno;
    const auto& ao_sp = ctx.ao_s_pno[pid];
    const std::size_t d_sp = ao_sp.size();
    if (n_o == 0 || rp == 0 || d_sp == 0) return;
    std::vector<double> sc_sub(d_sp * rp, 0.0), blk(n_o * d_sp, 0.0);
    for (std::size_t u = 0; u < d_sp; ++u) {
      std::copy_n(ctx.s_c_pno[pid].data() + ao_sp[u] * rp, rp, sc_sub.data() + u * rp);
    }
    tensor::cpu_gemm('N', 'T', n_o, d_sp, rp, bar_t1_q_sub, sc_sub.data(), blk.data(), 1.0, 0.0,
                     plan);
    for (std::size_t idx = 0; idx < n_o; ++idx) {
      double* dst = bar_t1_ao_s.data() + occ_ids[idx] * nbf;
      const double* src = blk.data() + idx * d_sp;
      for (std::size_t u = 0; u < d_sp; ++u) dst[ao_sp[u]] += src[u];
    }
    flops_acc += 2 * n_o * d_sp * rp;
  };
  std::vector<double> bar_f_t(n_mo * n_mo, 0.0);
  std::vector<double> bar_f_oo(oo, 0.0);
  std::vector<double> bar_df_oo(oo, 0.0);
  std::vector<std::vector<double>> bar_f_vv_pairs(n_pairs);
  std::vector<std::vector<double>> bar_xa_q(n_pairs), bar_xb_q(n_pairs);
  std::vector<std::vector<double>> bar_bvo_q_i(n_pairs), bar_bvo_q_j(n_pairs);
  std::vector<std::vector<double>> bar_e_x_pair_ij(n_pairs), bar_e_x_pair_ji(n_pairs);
  std::vector<std::vector<double>> bar_h_ij(n_pairs), bar_h_ji(n_pairs);
  std::vector<std::vector<double>> bar_c_pno_ao(need_integral_vjp ? n_pairs : 0);
  std::vector<std::vector<double>> bar_u_pno(need_integral_vjp && st.use_ao_ring ? n_pairs : 0);
  DeferredLocal3cCotangents def_cot;
  if (need_integral_vjp) {
    def_cot.init(nbf, n_occ, naux, orb_half_ao, ctx, pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      if (r == 0) continue;
      bar_c_pno_ao[pid].assign(nbf * r, 0.0);
      if (st.use_ao_ring) bar_u_pno[pid].assign(nbf * r, 0.0);
    }
  }

  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (r == 0) continue;
    bar_f_vv_pairs[pid].assign(r * r, 0.0);
    bar_xa_q[pid].assign(mp * r, 0.0);
    bar_xb_q[pid].assign(mp * r, 0.0);
    bar_bvo_q_i[pid].assign(mp * r, 0.0);
    bar_bvo_q_j[pid].assign(mp * r, 0.0);
    if (!c.e_x_pair_ij[pid].empty()) bar_e_x_pair_ij[pid].assign(c.e_x_pair_ij[pid].size(), 0.0);
    if (!c.e_x_pair_ji[pid].empty()) bar_e_x_pair_ji[pid].assign(c.e_x_pair_ji[pid].size(), 0.0);

    bar_h_ij[pid].assign(r * r, 0.0);
    if (sp.i == sp.j) {
      for (std::size_t a = 0; a < r; ++a)
        for (std::size_t b = 0; b < r; ++b)
          bar_h_ij[pid][a * r + b] = bar_r2_in[pid][a * r + b] + bar_r2_in[pid][b * r + a];
    } else {
      bar_h_ji[pid].assign(r * r, 0.0);
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          bar_h_ij[pid][a * r + b] = bar_r2_in[pid][a * r + b];
          bar_h_ji[pid][b * r + a] = bar_r2_in[pid][a * r + b];
        }
      }
    }
  }

  std::vector<double> aot_arena;

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4e: Local Exchange W1_ex & W2 ring + bare g_vvoo!
  // --------------------------------------------------------------------------------------------
  std::vector<std::size_t> all_aos_vec(nbf);
  std::iota(all_aos_vec.begin(), all_aos_vec.end(), 0);
  // Strictly O(N) factored pullback for BOTH fast Lambda iterations AND final integral VJP
  // (works identically regardless of use_ao_ring since U_v^T U_v = I implies U_p^T U_q = Q_p^T
  // Q_q).
  if (true) {
    // Strictly O(N) factored pullback for BOTH fast Lambda iterations AND final integral VJP!
    std::vector<std::vector<double>> bar_c_eff(n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      if (pairs[pid].r_pno > 0) bar_c_eff[pid].assign(nbf * pairs[pid].r_pno, 0.0);
    }
#if GENERATIVEQC_HAS_CUDA
    std::vector<SparseCudaExchKey> rev_exch_resident_keys;
    if (options.use_cuda && st.cuda_ctx != nullptr && ctx.exch_total_keys > 0) {
      rev_exch_resident_keys.resize(ctx.exch_total_keys);
      for (std::size_t ko = 0; ko < n_occ; ++ko) {
        const std::size_t mko = ctx.orb_fit[ko].active_aux.size();
        const std::size_t rko = ctx.exch_i_rtot[ko];
        const std::size_t base = ctx.exch_key_offsets[ko];
        for (std::size_t ls = 0; ls < ctx.exch_e_kl[ko].size(); ++ls) {
          const auto& ek = ctx.exch_e_kl[ko][ls];
          rev_exch_resident_keys[base + ls] = SparseCudaExchKey{
              .m = ek.empty() ? 0 : mko, .r = ek.empty() ? 0 : rko, .e_kl = ek.data()};
        }
      }
    }
#endif
    for (std::size_t k = 0; k < n_occ; ++k) {
      const auto& j_list = (*st.two_hop_neighbors)[k];
      const std::size_t nj = j_list.size();
      const auto& ofit = ctx.orb_fit[k];
      const std::size_t mk = ofit.active_aux.size();
      const auto& ao_hk = ctx.ao_h_orb[k];
      const std::size_t d_hk = ao_hk.size();
      if (nj == 0 || mk == 0 || d_hk == 0) continue;
      const double* lk = fit_l_ptr(ofit, ref);

      const auto& nz_pairs = c.exch_nz_pairs[k];
      const std::size_t n_nz = nz_pairs.size();
      const auto& ao_rho_k = c.exch_ao_rho_k[k];
      const std::size_t d_rho_k = ao_rho_k.size();
      std::vector<std::size_t> rho_pos(nbf, kInvalidSlot);
      for (std::size_t u = 0; u < d_rho_k; ++u) rho_pos[ao_rho_k[u]] = u;
      const auto& g_nz_all = c.exch_g_nz_all[k];
      const auto& g1_ksl = c.exch_g1_ksl[k];
      const auto& g2_ksl = c.exch_g2_ksl[k];
      const std::size_t r_k_tot = ctx.exch_i_rtot[k];

      // Optional O(1) VJP caches when need_integral_vjp == true (zero nbf x nbf matrices!).
      std::vector<std::vector<double>> bar_e_kl;
      std::vector<unsigned char> bar_e_kl_touched;
      std::vector<std::vector<double>> bar_g_kq;
      std::vector<unsigned char> bar_g_kq_touched;
      std::vector<double> h_k_sub, lp_j_sub, e_kj_all, m_kj_all, g_kj_all;
      std::vector<std::pair<std::size_t, std::size_t>> vjp_pairs_k;
      std::vector<std::size_t> vjp_rho_k, vjp_rho_pos;
      std::vector<double> g_vjp_all;
      if (need_integral_vjp) {
        bar_e_kl.resize(ctx.exch_l_list[k].size());
        bar_e_kl_touched.assign(ctx.exch_l_list[k].size(), 0);
        for (std::size_t ls = 0; ls < ctx.exch_l_list[k].size(); ++ls) {
          bar_e_kl[ls].assign(mk * r_k_tot, 0.0);
        }
        bar_g_kq.resize(ctx.exch_g_qids[k].size());
        bar_g_kq_touched.assign(ctx.exch_g_qids[k].size(), 0);
        for (std::size_t qi = 0; qi < ctx.exch_g_qids[k].size(); ++qi) {
          bar_g_kq[qi].assign(mk * pairs[ctx.exch_g_qids[k][qi]].r_pno, 0.0);
        }
        gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, k, ofit.active_aux, ao_hk, h_k_sub,
                          flops_acc);
        lp_j_sub.assign(nj * d_hk, 0.0);
        for (std::size_t s = 0; s < nj; ++s) {
          const double* lpr = c.lam_p_ao.data() + j_list[s] * nbf;
          for (std::size_t u = 0; u < d_hk; ++u) lp_j_sub[s * d_hk + u] = lpr[ao_hk[u]];
        }
        e_kj_all.assign(mk * nj, 0.0);
        m_kj_all.assign(mk * nj, 0.0);
        g_kj_all.assign(mk * nj, 0.0);
        tensor::cpu_gemm('N', 'T', mk, nj, d_hk, h_k_sub.data(), lp_j_sub.data(), e_kj_all.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', mk, nj, mk, lk, e_kj_all.data(), m_kj_all.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('T', 'N', mk, nj, mk, lk, m_kj_all.data(), g_kj_all.data(), 1.0, 0.0,
                         plan);
        flops_acc += 2 * mk * nj * (d_hk + 2 * mk);

        // Exact active (rho, nu) pairs with |(rho nu | active_aux_k)| > 1e-15 (strictly O(1)!).
        std::vector<unsigned char> mark_vrho(nbf, 0);
        for (std::size_t rho = 0; rho < nbf; ++rho) {
          const std::size_t row_off = rho * nbf;
          for (std::size_t nu : ctx.ao_ovlp_nbrs[rho]) {
            const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
            double tmax = 0.0;
            for (std::size_t q = 0; q < mk; ++q)
              tmax = std::max(tmax, std::abs(src[ofit.active_aux[q]]));
            if (tmax > 1.0e-15) {
              vjp_pairs_k.emplace_back(rho, nu);
              mark_vrho[rho] = 1;
            }
          }
        }
        vjp_rho_pos.assign(nbf, kInvalidSlot);
        for (std::size_t rho = 0; rho < nbf; ++rho) {
          if (mark_vrho[rho]) {
            vjp_rho_pos[rho] = vjp_rho_k.size();
            vjp_rho_k.push_back(rho);
          }
        }
        const std::size_t n_vjp = vjp_pairs_k.size();
        if (n_vjp > 0) {
          std::vector<double> t_k_vjp(n_vjp * mk, 0.0);
          for (std::size_t idx = 0; idx < n_vjp; ++idx) {
            const auto [rho, nu] = vjp_pairs_k[idx];
            const double* src = ref.df.three_center.data() + (rho * nbf + nu) * naux;
            double* dst = t_k_vjp.data() + idx * mk;
            for (std::size_t q = 0; q < mk; ++q) dst[q] = src[ofit.active_aux[q]];
          }
          g_vjp_all.assign(nj * n_vjp, 0.0);
          tensor::cpu_gemm('T', 'T', nj, n_vjp, mk, g_kj_all.data(), t_k_vjp.data(),
                           g_vjp_all.data(), 1.0, 0.0, plan);
          flops_acc += 2 * nj * n_vjp * mk;
        }
      }

      std::vector<double> bar_g_nz_all(nj * n_nz, 0.0);
      std::vector<std::vector<std::vector<double>>> bar_g1_ksl(nj), bar_g2_ksl(nj);
      for (std::size_t s = 0; s < nj; ++s) {
        const auto& nbrs_j = (*st.cc_neighbors)[j_list[s]];
        bar_g1_ksl[s].resize(nbrs_j.size());
        bar_g2_ksl[s].resize(nbrs_j.size());
        for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
          if (!g1_ksl[s][l_idx].empty()) {
            bar_g1_ksl[s][l_idx].assign(g1_ksl[s][l_idx].size(), 0.0);
            bar_g2_ksl[s][l_idx].assign(g2_ksl[s][l_idx].size(), 0.0);
          }
        }
      }

      // Build batched column layout across all (s, l_idx) per unique ls for orbital k so both
      // forward M_cat = E_kl^T * G_cat (when need_integral_vjp) and reverse bar_G_cat = E_kl *
      // BM_cat execute as single batched BLAS-3 / resident-E_kl GPU calls per orbital k!
      const std::size_t n_ls = ctx.exch_e_kl[k].size();
      struct RevExchColSlice {
        std::size_t ls{kInvalidSlot};
        std::size_t col_off{0};
        std::size_t qid{kInvalidPair};
        std::size_t rl{0};
      };
      std::vector<std::size_t> ls_ncols(n_ls, 0);
      std::vector<std::vector<RevExchColSlice>> sl_slices(nj);
      for (std::size_t s = 0; s < nj; ++s) {
        const std::size_t j = j_list[s];
        const auto& nbrs_j = (*st.cc_neighbors)[j];
        sl_slices[s].resize(nbrs_j.size());
        for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
          if (g1_ksl[s][l_idx].empty()) continue;
          const std::size_t l = nbrs_j[l_idx];
          const std::size_t ls = ctx.exch_l_pos[k][l];
          if (ls == kInvalidSlot || ls >= n_ls || ctx.exch_e_kl[k][ls].empty()) continue;
          const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
          const std::size_t rl = pairs[qid].r_pno;
          sl_slices[s][l_idx] = RevExchColSlice{ls, ls_ncols[ls], qid, rl};
          ls_ncols[ls] += 2 * rl;
        }
      }

      const bool have_cached_w = (!need_integral_vjp && k < c.exch_w1_p.size() &&
                                  c.exch_w1_p[k].size() == nj && c.exch_w2_p[k].size() == nj);
      std::vector<std::vector<double>> g_cat(n_ls), m_cat(n_ls);
      if (!have_cached_w && r_k_tot > 0 && n_ls > 0) {
        for (std::size_t ls = 0; ls < n_ls; ++ls) {
          if (ls_ncols[ls] > 0) {
            g_cat[ls].assign(mk * ls_ncols[ls], 0.0);
            m_cat[ls].assign(r_k_tot * ls_ncols[ls], 0.0);
          }
        }
        for (std::size_t s = 0; s < nj; ++s) {
          const auto& nbrs_j = (*st.cc_neighbors)[j_list[s]];
          for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
            const auto& sl = sl_slices[s][l_idx];
            if (sl.ls == kInvalidSlot || g_cat[sl.ls].empty()) continue;
            const std::size_t ncol = ls_ncols[sl.ls];
            const double* g1p = g1_ksl[s][l_idx].data();
            const double* g2p = g2_ksl[s][l_idx].data();
            double* dst = g_cat[sl.ls].data();
            for (std::size_t q = 0; q < mk; ++q) {
              std::copy_n(g1p + q * sl.rl, sl.rl, dst + q * ncol + sl.col_off);
              std::copy_n(g2p + q * sl.rl, sl.rl, dst + q * ncol + sl.col_off + sl.rl);
            }
          }
        }
#if GENERATIVEQC_HAS_CUDA
        if (options.use_cuda && st.cuda_ctx != nullptr) {
          std::vector<SparseCudaExchGemmItem> gpu_fwd_items;
          gpu_fwd_items.reserve(n_ls);
          const std::size_t key_base = ctx.exch_key_offsets[k];
          for (std::size_t ls = 0; ls < n_ls; ++ls) {
            if (ls_ncols[ls] == 0 || m_cat[ls].empty()) continue;
            gpu_fwd_items.push_back(SparseCudaExchGemmItem{
                .key_idx = key_base + ls,
                .m = mk,
                .r = r_k_tot,
                .n_cols = ls_ncols[ls],
                .e_kl = ctx.exch_e_kl[k][ls].data(),
                .rhs = g_cat[ls].data(),
                .out = m_cat[ls].data(),
            });
          }
          if (!gpu_fwd_items.empty()) {
            flops_acc += run_sparse_dlpno_exch_ring_batch_cuda(
                /*transpose_e=*/true, ctx.cuda_exch_e_generation, rev_exch_resident_keys,
                gpu_fwd_items, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
          }
        } else
#endif
        {
          for (std::size_t ls = 0; ls < n_ls; ++ls) {
            if (ls_ncols[ls] == 0 || m_cat[ls].empty()) continue;
            tensor::cpu_gemm('T', 'N', r_k_tot, ls_ncols[ls], mk, ctx.exch_e_kl[k][ls].data(),
                             g_cat[ls].data(), m_cat[ls].data(), 1.0, 0.0, plan);
            flops_acc += 2 * r_k_tot * mk * ls_ncols[ls];
          }
        }
      }

      std::vector<std::vector<double>> bm_cat(n_ls);
      for (std::size_t ls = 0; ls < n_ls; ++ls) {
        if (ls_ncols[ls] > 0 && r_k_tot > 0) {
          bm_cat[ls].assign(r_k_tot * ls_ncols[ls], 0.0);
        }
      }

      std::vector<double> m1_i, m2_i, bm1, bm2;
      for (std::size_t s = 0; s < nj; ++s) {
        const std::size_t j = j_list[s];
        const double* g_nz_s = g_nz_all.data() + s * n_nz;
        double* bg_nz_s = bar_g_nz_all.data() + s * n_nz;
        const auto& nbrs_j = (*st.cc_neighbors)[j];
        std::size_t act_ii = 0;
        for (std::size_t i : nbrs_j) {
          const std::size_t pid_ik = (*st.cc_pair_lookup)[i * n_occ + k];
          const std::size_t pid_ij = (*st.cc_pair_lookup)[i * n_occ + j];
          if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
          const auto& sp_ij = pairs[pid_ij];
          const auto& sp_ik = pairs[pid_ik];
          const std::size_t r_ij = sp_ij.r_pno, r_ik = sp_ik.r_pno;
          if (r_ij == 0 || r_ik == 0 || pair_cc_weight_of(sp_ik, options) <= 0.0) continue;
          const std::size_t k_idx = ctx.exch_i_pos[k][i];
          if (k_idx == kInvalidSlot) continue;
          const std::size_t k_off = ctx.exch_i_offs[k][k_idx];
          const std::size_t ii_cur = act_ii++;

          std::vector<double> gc_ik, ceff_sub;
          if (n_nz > 0) {
            gc_ik.assign(d_rho_k * r_ik, 0.0);
            ceff_sub.assign(d_rho_k * r_ij, 0.0);
            const double* cik_full = ctx.c_pno_ao[pid_ik].data();
            for (std::size_t idx = 0; idx < n_nz; ++idx) {
              const double gval = g_nz_s[idx];
              if (gval == 0.0) continue;
              const auto [rho, nu] = nz_pairs[idx];
              const std::size_t rp = rho_pos[rho];
              const double* src = cik_full + nu * r_ik;
              double* dst = gc_ik.data() + rp * r_ik;
              for (std::size_t a = 0; a < r_ik; ++a) dst[a] += gval * src[a];
            }
            const double* ceff_full = c.c_pno_eff[pid_ij].data();
            for (std::size_t u = 0; u < d_rho_k; ++u) {
              std::copy_n(ceff_full + ao_rho_k[u] * r_ij, r_ij, ceff_sub.data() + u * r_ij);
            }
          }

          std::vector<double> w1_local, w2_local;
          const double* w1_ptr = nullptr;
          const double* w2_ptr = nullptr;
          if (have_cached_w && ii_cur < c.exch_w1_p[k][s].size()) {
            w1_ptr = c.exch_w1_p[k][s][ii_cur].data();
            w2_ptr = c.exch_w2_p[k][s][ii_cur].data();
          } else {
            w1_local.assign(r_ik * r_ij, 0.0);
            w2_local.assign(r_ik * r_ij, 0.0);
            for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
              const auto& sl = sl_slices[s][l_idx];
              if (sl.ls == kInvalidSlot || m_cat[sl.ls].empty()) continue;
              const auto& s_ql = compute_pno_overlap(sl.qid, pid_ij);
              const std::size_t ncol = ls_ncols[sl.ls];
              const double* mbase = m_cat[sl.ls].data();
              m1_i.resize(r_ik * sl.rl);
              m2_i.resize(r_ik * sl.rl);
              for (std::size_t a = 0; a < r_ik; ++a) {
                const double* mrow = mbase + (k_off + a) * ncol + sl.col_off;
                std::copy_n(mrow, sl.rl, m1_i.data() + a * sl.rl);
                std::copy_n(mrow + sl.rl, sl.rl, m2_i.data() + a * sl.rl);
              }
              tensor::cpu_gemm('N', 'N', r_ik, r_ij, sl.rl, m1_i.data(), s_ql.data(),
                               w1_local.data(), 1.0, 1.0, plan);
              tensor::cpu_gemm('N', 'N', r_ik, r_ij, sl.rl, m2_i.data(), s_ql.data(),
                               w2_local.data(), 1.0, 1.0, plan);
              flops_acc += 4 * r_ik * r_ij * sl.rl;
            }
            if (n_nz > 0) {
              tensor::cpu_gemm('T', 'N', r_ik, r_ij, d_rho_k, gc_ik.data(), ceff_sub.data(),
                               w2_local.data(), 1.0, 1.0, plan);
            }
            w1_ptr = w1_local.data();
            w2_ptr = w2_local.data();
          }

          const auto& s_ij_ik = compute_pno_overlap(pid_ij, pid_ik);
          std::vector<double> tc_ik, t_ik(r_ik * r_ik, 0.0);
          build_coupled_t2_local(sp_ik, options, tc_ik);
          for (std::size_t a = 0; a < r_ik; ++a)
            for (std::size_t cc = 0; cc < r_ik; ++cc)
              t_ik[a * r_ik + cc] = (i <= k) ? tc_ik[a * r_ik + cc] : tc_ik[cc * r_ik + a];

          const auto& bh_ij = (i <= j) ? bar_h_ij[pid_ij] : bar_h_ji[pid_ij];
          const auto& bh_ji = (j <= i) ? bar_h_ij[pid_ij] : bar_h_ji[pid_ij];
          const std::size_t req_exv =
              sparse_aot::sparse_cc_pair_exchange_ring_vjp_arena_elements(1, 1, r_ij, r_ik);
          ensure_arena(aot_arena, req_exv);
          const auto exv = sparse_aot::run_sparse_cc_pair_exchange_ring_vjp_cpu(
              1, 1, r_ij, r_ik,
              sparse_aot::sparse_cc_pair_exchange_ring_vjp_Inputs{.bar_h_ij = bh_ij.data(),
                                                                  .bar_h_ji = bh_ji.data(),
                                                                  .s_pq = s_ij_ik.data(),
                                                                  .t_q = t_ik.data(),
                                                                  .w1_qp = w1_ptr,
                                                                  .w2_qp = w2_ptr},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          flops_acc +=
              sparse_aot::sparse_cc_pair_exchange_ring_vjp_contraction_work(1, 1, r_ij, r_ik);
          accum_bar_s_pq(pid_ij, pid_ik, exv.bar_s_pq);
          accum_bar_tc(pid_ik, exv.bar_t_q, /*transposed=*/(i > k));

          // Accumulate bm1, bm2 into batched bm_cat[ls][k_off:k_off+r_ik, col_off:col_off+2*rl]!
          for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
            const auto& sl = sl_slices[s][l_idx];
            if (sl.ls == kInvalidSlot || bm_cat[sl.ls].empty()) continue;
            const auto& s_ql = compute_pno_overlap(sl.qid, pid_ij);
            bm1.assign(r_ik * sl.rl, 0.0);
            bm2.assign(r_ik * sl.rl, 0.0);
            tensor::cpu_gemm('N', 'T', r_ik, sl.rl, r_ij, exv.bar_w1_qp, s_ql.data(), bm1.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', r_ik, sl.rl, r_ij, exv.bar_w2_qp, s_ql.data(), bm2.data(),
                             1.0, 0.0, plan);
            flops_acc += 4 * r_ik * r_ij * sl.rl;
            const std::size_t ncol = ls_ncols[sl.ls];
            double* bbase = bm_cat[sl.ls].data();
            for (std::size_t a = 0; a < r_ik; ++a) {
              double* brow = bbase + (k_off + a) * ncol + sl.col_off;
              const double* s1 = bm1.data() + a * sl.rl;
              const double* s2 = bm2.data() + a * sl.rl;
              for (std::size_t c_idx = 0; c_idx < sl.rl; ++c_idx) {
                brow[c_idx] += s1[c_idx];
                brow[sl.rl + c_idx] += s2[c_idx];
              }
            }
            if (need_integral_vjp) {
              const double* mbase = m_cat[sl.ls].data();
              m1_i.resize(r_ik * sl.rl);
              m2_i.resize(r_ik * sl.rl);
              for (std::size_t a = 0; a < r_ik; ++a) {
                const double* mrow = mbase + (k_off + a) * ncol + sl.col_off;
                std::copy_n(mrow, sl.rl, m1_i.data() + a * sl.rl);
                std::copy_n(mrow + sl.rl, sl.rl, m2_i.data() + a * sl.rl);
              }
              std::vector<double> bar_s_ql(sl.rl * r_ij, 0.0);
              tensor::cpu_gemm('T', 'N', sl.rl, r_ij, r_ik, m1_i.data(), exv.bar_w1_qp,
                               bar_s_ql.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('T', 'N', sl.rl, r_ij, r_ik, m2_i.data(), exv.bar_w2_qp,
                               bar_s_ql.data(), 1.0, 1.0, plan);
              accum_bar_s_pq(sl.qid, pid_ij, bar_s_ql.data());
              flops_acc += 4 * r_ik * sl.rl * r_ij;
            }
          }

          // Reverse sparse C_ik^T * g_ao_bare^T * C_ij_eff -> bar_g_nz_all, bar_c_eff, bar_c_ik!
          if (n_nz > 0) {
            std::vector<double> bceff_sub(d_rho_k * r_ij, 0.0), ceff_bw(d_rho_k * r_ik, 0.0);
            tensor::cpu_gemm('N', 'N', d_rho_k, r_ij, r_ik, gc_ik.data(), exv.bar_w2_qp,
                             bceff_sub.data(), 1.0, 0.0, plan);
            for (std::size_t u = 0; u < d_rho_k; ++u) {
              double* dst = bar_c_eff[pid_ij].data() + ao_rho_k[u] * r_ij;
              const double* src = bceff_sub.data() + u * r_ij;
              for (std::size_t a = 0; a < r_ij; ++a) dst[a] += src[a];
            }
            tensor::cpu_gemm('N', 'T', d_rho_k, r_ik, r_ij, ceff_sub.data(), exv.bar_w2_qp,
                             ceff_bw.data(), 1.0, 0.0, plan);
            const double* cik_full = ctx.c_pno_ao[pid_ik].data();
            for (std::size_t idx = 0; idx < n_nz; ++idx) {
              const auto [rho, nu] = nz_pairs[idx];
              const double* lhs = ceff_bw.data() + rho_pos[rho] * r_ik;
              const double* rhs = cik_full + nu * r_ik;
              double acc = 0.0;
              for (std::size_t a = 0; a < r_ik; ++a) acc += lhs[a] * rhs[a];
              bg_nz_s[idx] += acc;
            }
            flops_acc += 2 * (2 * d_rho_k * r_ik * r_ij + n_nz * r_ik);
          }
          if (need_integral_vjp && !vjp_pairs_k.empty()) {
            const std::size_t d_vrho = vjp_rho_k.size();
            const std::size_t n_vjp = vjp_pairs_k.size();
            std::vector<double> ceff_v(d_vrho * r_ij, 0.0), ceff_bw_v(d_vrho * r_ik, 0.0);
            const double* ceff_full = c.c_pno_eff[pid_ij].data();
            for (std::size_t u = 0; u < d_vrho; ++u) {
              std::copy_n(ceff_full + vjp_rho_k[u] * r_ij, r_ij, ceff_v.data() + u * r_ij);
            }
            tensor::cpu_gemm('N', 'T', d_vrho, r_ik, r_ij, ceff_v.data(), exv.bar_w2_qp,
                             ceff_bw_v.data(), 1.0, 0.0, plan);
            const double* gv_s = g_vjp_all.data() + s * n_vjp;
            double* bcik_full = bar_c_pno_ao[pid_ik].data();
            for (std::size_t idx = 0; idx < n_vjp; ++idx) {
              const double gv = gv_s[idx];
              if (gv == 0.0) continue;
              const auto [rho, nu] = vjp_pairs_k[idx];
              const double* src = ceff_bw_v.data() + vjp_rho_pos[rho] * r_ik;
              double* dst = bcik_full + nu * r_ik;
              for (std::size_t a = 0; a < r_ik; ++a) dst[a] += gv * src[a];
            }
            flops_acc += 2 * (d_vrho * r_ik * r_ij + n_vjp * r_ik);
          }
        }
      }

      // Batched E_kl * bm_cat -> bar_g1_ksl, bar_g2_ksl (+ single-GEMM bar_e_kl when VJP)!
      if (r_k_tot > 0 && n_ls > 0) {
        std::vector<std::vector<double>> bar_g_cat(n_ls);
        for (std::size_t ls = 0; ls < n_ls; ++ls) {
          if (ls_ncols[ls] > 0 && !bm_cat[ls].empty()) {
            bar_g_cat[ls].assign(mk * ls_ncols[ls], 0.0);
          }
        }
#if GENERATIVEQC_HAS_CUDA
        if (options.use_cuda && st.cuda_ctx != nullptr) {
          std::vector<SparseCudaExchGemmItem> gpu_rev_items;
          gpu_rev_items.reserve(n_ls);
          const std::size_t key_base = ctx.exch_key_offsets[k];
          for (std::size_t ls = 0; ls < n_ls; ++ls) {
            if (ls_ncols[ls] == 0 || bar_g_cat[ls].empty()) continue;
            gpu_rev_items.push_back(SparseCudaExchGemmItem{
                .key_idx = key_base + ls,
                .m = mk,
                .r = r_k_tot,
                .n_cols = ls_ncols[ls],
                .e_kl = ctx.exch_e_kl[k][ls].data(),
                .rhs = bm_cat[ls].data(),
                .out = bar_g_cat[ls].data(),
            });
          }
          if (!gpu_rev_items.empty()) {
            flops_acc += run_sparse_dlpno_exch_ring_batch_cuda(
                /*transpose_e=*/false, ctx.cuda_exch_e_generation, rev_exch_resident_keys,
                gpu_rev_items, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
          }
        } else
#endif
        {
          for (std::size_t ls = 0; ls < n_ls; ++ls) {
            if (ls_ncols[ls] == 0 || bar_g_cat[ls].empty()) continue;
            tensor::cpu_gemm('N', 'N', mk, ls_ncols[ls], r_k_tot, ctx.exch_e_kl[k][ls].data(),
                             bm_cat[ls].data(), bar_g_cat[ls].data(), 1.0, 0.0, plan);
            flops_acc += 2 * mk * r_k_tot * ls_ncols[ls];
          }
        }
        for (std::size_t s = 0; s < nj; ++s) {
          const auto& nbrs_j = (*st.cc_neighbors)[j_list[s]];
          for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
            const auto& sl = sl_slices[s][l_idx];
            if (sl.ls == kInvalidSlot || bar_g_cat[sl.ls].empty()) continue;
            const std::size_t ncol = ls_ncols[sl.ls];
            const double* src = bar_g_cat[sl.ls].data();
            double* bg1 = bar_g1_ksl[s][l_idx].data();
            double* bg2 = bar_g2_ksl[s][l_idx].data();
            for (std::size_t q = 0; q < mk; ++q) {
              const double* srow = src + q * ncol + sl.col_off;
              std::copy_n(srow, sl.rl, bg1 + q * sl.rl);
              std::copy_n(srow + sl.rl, sl.rl, bg2 + q * sl.rl);
            }
          }
        }
        if (need_integral_vjp) {
          for (std::size_t ls = 0; ls < n_ls; ++ls) {
            if (ls_ncols[ls] == 0 || g_cat[ls].empty() || bm_cat[ls].empty()) continue;
            tensor::cpu_gemm('N', 'T', mk, r_k_tot, ls_ncols[ls], g_cat[ls].data(),
                             bm_cat[ls].data(), bar_e_kl[ls].data(), 1.0, 1.0, plan);
            bar_e_kl_touched[ls] = 1;
            flops_acc += 2 * mk * r_k_tot * ls_ncols[ls];
          }
        }
      }

      std::vector<double> bar_h_k_acc(need_integral_vjp ? (mk * nbf) : 0, 0.0);
      bool bar_h_k_touched = false;

      // Batched BLAS-3 pullback bar_g_nz_all -> bar_t1_ao (+ bar_3c, bar_l_fit_orb, bar_h_k,
      // bar_l_occ)!
      if (n_nz > 0) {
        std::vector<double> t_k_nz(n_nz * mk, 0.0);
        for (std::size_t idx = 0; idx < n_nz; ++idx) {
          const auto [rho, nu] = nz_pairs[idx];
          const double* src = ref.df.three_center.data() + (rho * nbf + nu) * naux;
          double* dst = t_k_nz.data() + idx * mk;
          for (std::size_t q = 0; q < mk; ++q) dst[q] = src[ofit.active_aux[q]];
        }
        std::vector<double> bar_g_all(nj * mk, 0.0), bar_lp_sub(nj * d_hk, 0.0);
        tensor::cpu_gemm('N', 'N', nj, mk, n_nz, bar_g_nz_all.data(), t_k_nz.data(),
                         bar_g_all.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nj, d_hk, mk, bar_g_all.data(), ctx.g_h_k_sub[k].data(),
                         bar_lp_sub.data(), 1.0, 0.0, plan);
        for (std::size_t s = 0; s < nj; ++s) {
          const std::size_t j = j_list[s];
          double* dst = bar_t1_ao.data() + j * nbf;
          const double* src = bar_lp_sub.data() + s * d_hk;
          for (std::size_t u = 0; u < d_hk; ++u) {
            const std::size_t mu = ao_hk[u];
            dst[mu] += src[u];
            if (need_integral_vjp) cot_out->bar_l_occ[mu * n_occ + j] += src[u];
          }
        }
        flops_acc += 2 * nj * (n_nz * mk + mk * d_hk);
        if (need_integral_vjp) {
          std::vector<double> bar_t_nz(n_nz * mk, 0.0);
          tensor::cpu_gemm('T', 'T', n_nz, mk, nj, bar_g_nz_all.data(), g_kj_all.data(),
                           bar_t_nz.data(), 1.0, 0.0, plan);
          for (std::size_t idx = 0; idx < n_nz; ++idx) {
            const auto [rho, nu] = nz_pairs[idx];
            double* dst3 = cot_out->bar_3c_ao_extra.data() + (rho * nbf + nu) * naux;
            const double* src = bar_t_nz.data() + idx * mk;
            for (std::size_t q = 0; q < mk; ++q) dst3[ofit.active_aux[q]] += src[q];
          }
          std::vector<double> bar_m_all(mk * nj, 0.0), bar_e_all(mk * nj, 0.0);
          tensor::cpu_gemm('N', 'T', mk, nj, mk, lk, bar_g_all.data(), bar_m_all.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', mk, nj, mk, lk, bar_m_all.data(), bar_e_all.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', mk, mk, nj, m_kj_all.data(), bar_g_all.data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'T', mk, mk, nj, bar_m_all.data(), e_kj_all.data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          def_cot.orb_fit_touched[k] = 1;
          std::vector<double> lp_j_full(nj * nbf, 0.0);
          for (std::size_t s = 0; s < nj; ++s) {
            std::copy_n(c.lam_p_ao.data() + j_list[s] * nbf, nbf, lp_j_full.data() + s * nbf);
          }
          tensor::cpu_gemm('N', 'N', mk, nbf, nj, bar_e_all.data(), lp_j_full.data(),
                           bar_h_k_acc.data(), 1.0, 1.0, plan);
          bar_h_k_touched = true;
          flops_acc += 2 * (n_nz * mk * nj + 4 * mk * mk * nj + mk * nbf * nj);
        }
      }

      // Pull back bar_g1_ksl, bar_g2_ksl -> bar_tc[qid] (+ bar_g_kq[qi] when VJP!).
      for (std::size_t s = 0; s < nj; ++s) {
        const std::size_t j = j_list[s];
        const auto& nbrs_j = (*st.cc_neighbors)[j];
        for (std::size_t l_idx = 0; l_idx < nbrs_j.size(); ++l_idx) {
          if (bar_g1_ksl[s][l_idx].empty()) continue;
          const std::size_t l = nbrs_j[l_idx];
          const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
          const std::size_t qi = ctx.exch_g_qpos[k][qid];
          const std::size_t rl = pairs[qid].r_pno;
          const double* g_jl = ctx.exch_g_kq[k][qi].data();
          std::vector<double> bar_tc(rl * rl, 0.0);
          if (j <= l) {
            tensor::cpu_gemm('T', 'N', rl, rl, mk, bar_g1_ksl[s][l_idx].data(), g_jl, bar_tc.data(),
                             -0.5, 1.0, plan);
            tensor::cpu_gemm('T', 'N', rl, rl, mk, g_jl, bar_g2_ksl[s][l_idx].data(), bar_tc.data(),
                             -0.5, 1.0, plan);
          } else {
            tensor::cpu_gemm('T', 'N', rl, rl, mk, g_jl, bar_g1_ksl[s][l_idx].data(), bar_tc.data(),
                             -0.5, 1.0, plan);
            tensor::cpu_gemm('T', 'N', rl, rl, mk, bar_g2_ksl[s][l_idx].data(), g_jl, bar_tc.data(),
                             -0.5, 1.0, plan);
          }
          accum_bar_tc(qid, bar_tc.data(), false);
          flops_acc += 4 * mk * rl * rl;
          if (need_integral_vjp) {
            std::vector<double> sq_tc;
            build_coupled_t2_local(pairs[qid], options, sq_tc);
            const char tr1 = (j <= l) ? 'N' : 'T';
            const char tr2 = (j <= l) ? 'T' : 'N';
            tensor::cpu_gemm('N', tr1, mk, rl, rl, bar_g1_ksl[s][l_idx].data(), sq_tc.data(),
                             bar_g_kq[qi].data(), -0.5, 1.0, plan);
            tensor::cpu_gemm('N', tr2, mk, rl, rl, bar_g2_ksl[s][l_idx].data(), sq_tc.data(),
                             bar_g_kq[qi].data(), -0.5, 1.0, plan);
            bar_g_kq_touched[qi] = 1;
            flops_acc += 4 * mk * rl * rl;
          }
        }
      }

      if (need_integral_vjp) {
        // Flush deferred bar_e_kl[ls] ONCE per (k, l) -> bar_h_l & bar_c_pno_ao[pid_ik]!
        std::vector<double> h_l_sub;
        for (std::size_t ls = 0; ls < ctx.exch_l_list[k].size(); ++ls) {
          if (!bar_e_kl_touched[ls]) continue;
          const std::size_t l = ctx.exch_l_list[k][ls];
          const auto& ao_hl = ctx.ao_h_orb[l];
          const std::size_t d_hl = ao_hl.size();
          if (d_hl > 0) {
            gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, l, ofit.active_aux, ao_hl,
                              h_l_sub, flops_acc);
          }
          std::vector<double> bar_h_l(mk * nbf, 0.0);
          const auto& bek = bar_e_kl[ls];
          for (std::size_t ii = 0; ii < ctx.exch_i_list[k].size(); ++ii) {
            const std::size_t i = ctx.exch_i_list[k][ii];
            const std::size_t pid_ik = (*st.cc_pair_lookup)[i * n_occ + k];
            const std::size_t r_ik = pairs[pid_ik].r_pno;
            const std::size_t off = ctx.exch_i_offs[k][ii];
            std::vector<double> be_i(mk * r_ik, 0.0);
            for (std::size_t q = 0; q < mk; ++q) {
              std::copy_n(bek.data() + q * r_k_tot + off, r_ik, be_i.data() + q * r_ik);
            }
            const auto& ao_p = ctx.ao_pno[pid_ik];
            const std::size_t d_p = ao_p.size();
            if (d_p > 0) {
              std::vector<double> cp_sub(d_p * r_ik, 0.0), bh_sub(mk * d_p, 0.0);
              for (std::size_t u = 0; u < d_p; ++u) {
                std::copy_n(ctx.c_pno_ao[pid_ik].data() + ao_p[u] * r_ik, r_ik,
                            cp_sub.data() + u * r_ik);
              }
              tensor::cpu_gemm('N', 'T', mk, d_p, r_ik, be_i.data(), cp_sub.data(), bh_sub.data(),
                               1.0, 0.0, plan);
              for (std::size_t q = 0; q < mk; ++q) {
                double* dst = bar_h_l.data() + q * nbf;
                const double* src = bh_sub.data() + q * d_p;
                for (std::size_t u = 0; u < d_p; ++u) dst[ao_p[u]] += src[u];
              }
              flops_acc += 2 * mk * d_p * r_ik;
            }
            if (d_hl > 0) {
              std::vector<double> bc_sub(d_hl * r_ik, 0.0);
              tensor::cpu_gemm('T', 'N', d_hl, r_ik, mk, h_l_sub.data(), be_i.data(), bc_sub.data(),
                               1.0, 0.0, plan);
              for (std::size_t u = 0; u < d_hl; ++u) {
                double* dst = bar_c_pno_ao[pid_ik].data() + ao_hl[u] * r_ik;
                const double* src = bc_sub.data() + u * r_ik;
                for (std::size_t a = 0; a < r_ik; ++a) dst[a] += src[a];
              }
              flops_acc += 2 * d_hl * r_ik * mk;
            }
          }
          def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, l, ofit.active_aux, bar_h_l.data(),
                                 *cot_out, flops_acc);
        }

        // Flush deferred bar_g_kq[qi] ONCE per (k, qid) -> bar_l_fit_orb[k], bar_h_k_acc,
        // bar_c_pno!
        for (std::size_t qi = 0; qi < ctx.exch_g_qids[k].size(); ++qi) {
          if (!bar_g_kq_touched[qi]) continue;
          const std::size_t qid = ctx.exch_g_qids[k][qi];
          const std::size_t rl = pairs[qid].r_pno;
          std::vector<double> cq_hk(d_hk * rl, 0.0), e_jl(mk * rl, 0.0), m_jl(mk * rl, 0.0);
          for (std::size_t u = 0; u < d_hk; ++u) {
            std::copy_n(ctx.c_pno_ao[qid].data() + ao_hk[u] * rl, rl, cq_hk.data() + u * rl);
          }
          tensor::cpu_gemm('N', 'N', mk, rl, d_hk, h_k_sub.data(), cq_hk.data(), e_jl.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', mk, rl, mk, lk, e_jl.data(), m_jl.data(), 1.0, 0.0, plan);
          std::vector<double> bar_m_jl(mk * rl, 0.0), bar_e_jl(mk * rl, 0.0);
          tensor::cpu_gemm('N', 'N', mk, rl, mk, lk, bar_g_kq[qi].data(), bar_m_jl.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', mk, rl, mk, lk, bar_m_jl.data(), bar_e_jl.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', mk, mk, rl, m_jl.data(), bar_g_kq[qi].data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'T', mk, mk, rl, bar_m_jl.data(), e_jl.data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          def_cot.orb_fit_touched[k] = 1;
          const auto& ao_q = ctx.ao_pno[qid];
          const std::size_t d_q = ao_q.size();
          if (d_q > 0) {
            std::vector<double> cq_sub(d_q * rl, 0.0), bh_sub(mk * d_q, 0.0);
            for (std::size_t u = 0; u < d_q; ++u) {
              std::copy_n(ctx.c_pno_ao[qid].data() + ao_q[u] * rl, rl, cq_sub.data() + u * rl);
            }
            tensor::cpu_gemm('N', 'T', mk, d_q, rl, bar_e_jl.data(), cq_sub.data(), bh_sub.data(),
                             1.0, 0.0, plan);
            for (std::size_t q = 0; q < mk; ++q) {
              double* dst = bar_h_k_acc.data() + q * nbf;
              const double* src = bh_sub.data() + q * d_q;
              for (std::size_t u = 0; u < d_q; ++u) dst[ao_q[u]] += src[u];
            }
            bar_h_k_touched = true;
            flops_acc += 2 * mk * d_q * rl;
          }
          std::vector<double> bc_sub(d_hk * rl, 0.0);
          tensor::cpu_gemm('T', 'N', d_hk, rl, mk, h_k_sub.data(), bar_e_jl.data(), bc_sub.data(),
                           1.0, 0.0, plan);
          for (std::size_t u = 0; u < d_hk; ++u) {
            double* dst = bar_c_pno_ao[qid].data() + ao_hk[u] * rl;
            const double* src = bc_sub.data() + u * rl;
            for (std::size_t a = 0; a < rl; ++a) dst[a] += src[a];
          }
          flops_acc += 2 * rl * (2 * d_hk * mk + 5 * mk * mk);
        }
        if (bar_h_k_touched) {
          def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, k, ofit.active_aux, bar_h_k_acc.data(),
                                 *cot_out, flops_acc);
        }
      }
    }
    // Exact O(N) pullback of c_pno_eff[pid] = C_pno[pid] - L_occ * (T1 * Q_p) -> bar_t1, bar_c_pno,
    // bar_l_occ, bar_q_pno!
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      if (r == 0) continue;
      if (need_integral_vjp) {
        for (std::size_t u = 0; u < nbf * r; ++u) bar_c_pno_ao[pid][u] += bar_c_eff[pid][u];
      }
      std::vector<std::size_t> nz_rho;
      nz_rho.reserve(ctx.ao_pno[pid].size() * 2);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double* row = bar_c_eff[pid].data() + mu * r;
        double rmax = 0.0;
        for (std::size_t a = 0; a < r; ++a) rmax = std::max(rmax, std::abs(row[a]));
        if (rmax > 1.0e-16) nz_rho.push_back(mu);
      }
      const std::size_t dr = nz_rho.size();
      if (dr == 0) continue;
      std::vector<double> bce_sub(dr * r, 0.0);
      for (std::size_t u = 0; u < dr; ++u) {
        std::copy_n(bar_c_eff[pid].data() + nz_rho[u] * r, r, bce_sub.data() + u * r);
      }
      if (need_integral_vjp && c.t1_nonzero) {
        const auto& ao_sp = ctx.ao_s_pno[pid];
        const std::size_t d_sp = ao_sp.size();
        std::vector<double> t1_q(n_occ * r, 0.0);
        if (d_sp > 0) {
          std::vector<double> t1_ao_sub(n_occ * d_sp, 0.0), sp_sub(d_sp * r, 0.0);
          for (std::size_t o = 0; o < n_occ; ++o) {
            const double* t1r = c.t1_ao.data() + o * nbf;
            for (std::size_t u = 0; u < d_sp; ++u) t1_ao_sub[o * d_sp + u] = t1r[ao_sp[u]];
          }
          for (std::size_t u = 0; u < d_sp; ++u) {
            std::copy_n(ctx.s_c_pno[pid].data() + ao_sp[u] * r, r, sp_sub.data() + u * r);
          }
          tensor::cpu_gemm('N', 'N', n_occ, r, d_sp, t1_ao_sub.data(), sp_sub.data(), t1_q.data(),
                           1.0, 0.0, plan);
          flops_acc += 2 * n_occ * r * d_sp;
        }
        std::vector<double> bl_sub(dr * n_occ, 0.0);
        tensor::cpu_gemm('N', 'T', dr, n_occ, r, bce_sub.data(), t1_q.data(), bl_sub.data(), -1.0,
                         0.0, plan);
        for (std::size_t u = 0; u < dr; ++u) {
          double* dst = cot_out->bar_l_occ.data() + nz_rho[u] * n_occ;
          const double* src = bl_sub.data() + u * n_occ;
          for (std::size_t o = 0; o < n_occ; ++o) dst[o] += src[o];
        }
        flops_acc += 2 * dr * n_occ * r;
      }
      std::vector<std::size_t> act_o;
      std::vector<double> l_sub;
      act_o.reserve(n_occ);
      for (std::size_t o = 0; o < n_occ; ++o) {
        const double* lo = ctx.l_occ_cols.data() + o * nbf;
        double lmax = 0.0;
        for (std::size_t u = 0; u < dr; ++u) lmax = std::max(lmax, std::abs(lo[nz_rho[u]]));
        if (lmax > 1.0e-15) {
          act_o.push_back(o);
          const std::size_t base = l_sub.size();
          l_sub.resize(base + dr);
          for (std::size_t u = 0; u < dr; ++u) l_sub[base + u] = lo[nz_rho[u]];
        }
      }
      const std::size_t no_act = act_o.size();
      if (no_act == 0) continue;
      std::vector<double> bar_t1_q(no_act * r, 0.0);
      tensor::cpu_gemm('N', 'N', no_act, r, dr, l_sub.data(), bce_sub.data(), bar_t1_q.data(), -1.0,
                       0.0, plan);
      flops_acc += 2 * no_act * r * dr;
      accum_bar_t1_q_to_ao_s(pid, act_o, bar_t1_q.data());
      if (need_integral_vjp && c.t1_nonzero) {
        std::vector<double> t1_sub(no_act * n_vir, 0.0);
        for (std::size_t idx = 0; idx < no_act; ++idx) {
          std::copy_n(t1.data() + act_o[idx] * n_vir, n_vir, t1_sub.data() + idx * n_vir);
        }
        tensor::cpu_gemm('T', 'N', n_vir, r, no_act, t1_sub.data(), bar_t1_q.data(),
                         pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
        flops_acc += 2 * n_vir * r * no_act;
      }
    }
  } else {
    std::vector<std::vector<double>> bar_c_eff_full(n_pairs);
    std::vector<std::vector<std::size_t>> ao_c_eff(n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      if (r == 0) continue;
      bar_c_eff_full[pid].assign(nbf * r, 0.0);
      const auto& ce = c.c_pno_eff[pid];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double rm = 0.0;
        for (std::size_t a = 0; a < r; ++a) rm = std::max(rm, std::abs(ce[mu * r + a]));
        if (rm > 1.0e-12) ao_c_eff[pid].push_back(mu);
      }
    }
    for (std::size_t k = 0; k < n_occ; ++k) {
      const auto& j_list = (*st.two_hop_neighbors)[k];
      const std::size_t nj = j_list.size();
      const auto& ofit = ctx.orb_fit[k];
      const std::size_t mk = ofit.active_aux.size();
      if (nj == 0 || mk == 0 || ctx.ao_k_exch[k].empty()) continue;
      const double* lk = fit_l_ptr(ofit, ref);

      std::vector<std::size_t> j_slot(n_occ, kInvalidSlot);
      std::vector<unsigned char> need_l(n_occ, 0);
      for (std::size_t s = 0; s < nj; ++s) {
        j_slot[j_list[s]] = s;
        for (std::size_t l : (*st.cc_neighbors)[j_list[s]]) need_l[l] = 1;
      }

      // Build exact local AO support for the single need_integral_vjp pass: union of ao_h_orb[k],
      // ao_h_orb[l] (l in need_l), ao_k_exch[k], and ao_ovlp_nbrs of ao_c_eff[pid_ij] so every
      // nonzero gradient entry in bar_c_pno_ao, bar_u_pno, and bar_c_eff_full is captured in O(1)
      // dimension per orbital k.
      std::vector<unsigned char> mark_ao_k(nbf, 0);
      for (std::size_t mu : ctx.ao_h_orb[k]) mark_ao_k[mu] = 1;
      for (std::size_t mu : ctx.ao_k_exch[k]) mark_ao_k[mu] = 1;
      for (std::size_t l = 0; l < n_occ; ++l) {
        if (!need_l[l]) continue;
        for (std::size_t mu : ctx.ao_h_orb[l]) mark_ao_k[mu] = 1;
      }
      for (std::size_t s = 0; s < nj; ++s) {
        const std::size_t j = j_list[s];
        for (std::size_t i : (*st.cc_neighbors)[j]) {
          const std::size_t pid_ij = (*st.cc_pair_lookup)[i * n_occ + j];
          if (pid_ij == kInvalidPair || pairs[pid_ij].r_pno == 0) continue;
          for (std::size_t rho : ao_c_eff[pid_ij]) {
            for (std::size_t nu : ctx.ao_ovlp_nbrs[rho]) mark_ao_k[nu] = 1;
          }
        }
      }
      std::vector<std::size_t> ao_k_local;
      ao_k_local.reserve(nbf);
      std::vector<unsigned char> mark_ao_rho(nbf, 0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (!mark_ao_k[mu]) continue;
        ao_k_local.push_back(mu);
        for (std::size_t rho : ctx.ao_ovlp_nbrs[mu]) mark_ao_rho[rho] = 1;
      }
      std::vector<std::size_t> ao_rho_local;
      ao_rho_local.reserve(nbf);
      for (std::size_t rho = 0; rho < nbf; ++rho) {
        if (mark_ao_rho[rho]) ao_rho_local.push_back(rho);
      }
      const std::vector<std::size_t>& ao_k = (ao_k_local.size() == nbf) ? all_aos_vec : ao_k_local;
      const std::vector<std::size_t>& ao_rho =
          (ao_rho_local.size() == nbf) ? all_aos_vec : ao_rho_local;
      const std::size_t dk = ao_k.size();
      const std::size_t d_rho = ao_rho.size();
      const bool ao_k_is_full = (dk == nbf);
      const bool ao_rho_is_full = (d_rho == nbf);
      const bool do_u_right = st.use_ao_ring && !ctx.u_k_exch[k].empty();
      const std::vector<std::size_t>& u_k =
          (do_u_right && ctx.u_k_exch[k].size() < nbf) ? ctx.u_k_exch[k] : all_aos_vec;
      const std::size_t dr = do_u_right ? u_k.size() : n_vir;
      const bool u_k_is_full = (u_k.size() == nbf);

      auto gather_c_sub = [&](std::size_t pid, std::vector<double>& out) {
        const std::size_t r = pairs[pid].r_pno;
        if (ao_k_is_full) {
          out = ctx.c_pno_ao[pid];
          return;
        }
        out.assign(dk * r, 0.0);
        const auto& full = ctx.c_pno_ao[pid];
        for (std::size_t u = 0; u < dk; ++u) {
          std::copy_n(full.data() + ao_k[u] * r, r, out.data() + u * r);
        }
      };
      auto accum_bar_c_sub = [&](std::size_t pid, const double* bar_sub) {
        if (!need_integral_vjp) return;
        const std::size_t r = pairs[pid].r_pno;
        if (ao_k_is_full) {
          for (std::size_t u = 0; u < nbf * r; ++u) bar_c_pno_ao[pid][u] += bar_sub[u];
          return;
        }
        double* dst = bar_c_pno_ao[pid].data();
        for (std::size_t u = 0; u < dk; ++u) {
          double* drow = dst + ao_k[u] * r;
          const double* srow = bar_sub + u * r;
          for (std::size_t a = 0; a < r; ++a) drow[a] += srow[a];
        }
      };
      auto gather_r_sub = [&](std::size_t pid, std::vector<double>& out) {
        const std::size_t r = pairs[pid].r_pno;
        if (!do_u_right) {
          out = pairs[pid].q_pno;
          return;
        }
        if (u_k_is_full) {
          out = (*st.u_pno)[pid];
          return;
        }
        out.assign(dr * r, 0.0);
        const auto& full = (*st.u_pno)[pid];
        for (std::size_t u = 0; u < dr; ++u) {
          std::copy_n(full.data() + u_k[u] * r, r, out.data() + u * r);
        }
      };
      auto accum_bar_r_sub = [&](std::size_t pid, const double* bar_sub) {
        if (!need_integral_vjp) return;
        const std::size_t r = pairs[pid].r_pno;
        if (do_u_right) {
          if (u_k_is_full) {
            for (std::size_t u = 0; u < nbf * r; ++u) bar_u_pno[pid][u] += bar_sub[u];
          } else {
            double* dst = bar_u_pno[pid].data();
            for (std::size_t u = 0; u < dr; ++u) {
              double* drow = dst + u_k[u] * r;
              const double* srow = bar_sub + u * r;
              for (std::size_t a = 0; a < r; ++a) drow[a] += srow[a];
            }
          }
        } else {
          for (std::size_t u = 0; u < n_vir * r; ++u) pno_adj_out->bar_q_pno[pid][u] += bar_sub[u];
        }
      };

      std::vector<double> h_k_sub, b_k_sub, bar_b_k_sub;
      std::vector<std::vector<double>> w1_ex_j_local, w2_j_local;
      if (need_integral_vjp) {
        b_k_sub.assign(mk * dk, 0.0);
        bar_b_k_sub.assign(mk * dk, 0.0);
        gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, k, ofit.active_aux, ao_k, h_k_sub,
                          flops_acc);
        tensor::cpu_gemm('N', 'N', mk, dk, mk, lk, h_k_sub.data(), b_k_sub.data(), 1.0, 0.0, plan);

        w1_ex_j_local.assign(nj, std::vector<double>(dk * dr, 0.0));
        w2_j_local.assign(nj, std::vector<double>(dk * dr, 0.0));
        // Recompute w1_ex_j and w2_j for full AO/MO set when need_integral_vjp.
        std::vector<double> h_l_sub, b_l_sub(mk * dk, 0.0), k_kl_ao(dk * dk, 0.0);
        for (std::size_t l = 0; l < n_occ; ++l) {
          if (!need_l[l]) continue;
          gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, l, ofit.active_aux, ao_k, h_l_sub,
                            flops_acc);
          tensor::cpu_gemm('N', 'N', mk, dk, mk, lk, h_l_sub.data(), b_l_sub.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', dk, dk, mk, b_l_sub.data(), b_k_sub.data(), k_kl_ao.data(),
                           1.0, 0.0, plan);
          for (std::size_t j : (*st.cc_neighbors)[l]) {
            const std::size_t s = j_slot[j];
            if (s == kInvalidSlot) continue;
            const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
            if (qid == kInvalidPair) continue;
            const auto& sq = pairs[qid];
            const std::size_t rl = sq.r_pno;
            if (rl == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
            std::vector<double> c_jl, r_jl, sq_tc;
            gather_c_sub(qid, c_jl);
            gather_r_sub(qid, r_jl);
            build_coupled_t2_local(sq, options, sq_tc);
            std::vector<double> kq(dk * rl, 0.0), e1(dk * rl, 0.0), e2(dk * rl, 0.0);
            tensor::cpu_gemm('N', 'N', dk, rl, dk, k_kl_ao.data(), c_jl.data(), kq.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemm('N', (j <= l) ? 'T' : 'N', dk, rl, rl, kq.data(), sq_tc.data(),
                             e1.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', (j <= l) ? 'N' : 'T', dk, rl, rl, kq.data(), sq_tc.data(),
                             e2.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', dk, dr, rl, e1.data(), r_jl.data(), w1_ex_j_local[s].data(),
                             -0.5, 1.0, plan);
            tensor::cpu_gemm('N', 'T', dk, dr, rl, e2.data(), r_jl.data(), w2_j_local[s].data(),
                             -0.5, 1.0, plan);
          }
        }
      }
      const auto& w1_ex_j = w1_ex_j_local;
      const auto& w2_j = w2_j_local;
      std::vector<std::vector<double>> bar_w1_ex_j(nj, std::vector<double>(dk * dr, 0.0));
      std::vector<std::vector<double>> bar_w2_j(nj, std::vector<double>(dk * dr, 0.0));

      // Reverse exchange ring + bare g_vvoo for each j in j_list!
      std::vector<std::size_t> rho_pos(nbf, kInvalidSlot);
      for (std::size_t u = 0; u < d_rho; ++u) rho_pos[ao_rho[u]] = u;
      std::vector<double> h_k_full;
      gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, k, ofit.active_aux, h_k_full,
                        flops_acc);

      for (std::size_t s = 0; s < nj; ++s) {
        const std::size_t j = j_list[s];
        std::vector<double> e_kj(mk, 0.0), m_kj(mk, 0.0), g_kj(mk, 0.0);
        tensor::cpu_gemv('N', mk, nbf, h_k_full.data(), c.lam_p_ao.data() + j * nbf, e_kj.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemv('N', mk, mk, lk, e_kj.data(), m_kj.data(), 1.0, 0.0, plan);
        tensor::cpu_gemv('T', mk, mk, lk, m_kj.data(), g_kj.data(), 1.0, 0.0, plan);

        std::vector<double> g_ao_bare(d_rho * dk, 0.0);
        for (std::size_t col = 0; col < dk; ++col) {
          const std::size_t nu = ao_k[col];
          for (std::size_t rho : ctx.ao_ovlp_nbrs[nu]) {
            const std::size_t rp = rho_pos[rho];
            if (rp == kInvalidSlot) continue;
            const double* src = ref.df.three_center.data() + (rho * nbf + nu) * naux;
            double acc = 0.0;
            for (std::size_t q = 0; q < mk; ++q) acc += g_kj[q] * src[ofit.active_aux[q]];
            g_ao_bare[rp * dk + col] = acc;
          }
        }

        std::vector<double> bar_g_bare(d_rho * dk, 0.0);
        for (std::size_t i : (*st.cc_neighbors)[j]) {
          const std::size_t pid_ik = (*st.cc_pair_lookup)[i * n_occ + k];
          const std::size_t pid_ij = (*st.cc_pair_lookup)[i * n_occ + j];
          if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
          const auto& sp_ij = pairs[pid_ij];
          const auto& sp_ik = pairs[pid_ik];
          const std::size_t r_ij = sp_ij.r_pno, r_ik = sp_ik.r_pno;
          if (r_ij == 0 || r_ik == 0 || pair_cc_weight_of(sp_ik, options) <= 0.0) continue;

          std::vector<double> c_ik, r_ij_mat, c_ij_eff_buf;
          gather_c_sub(pid_ik, c_ik);
          if (!ao_rho_is_full) {
            c_ij_eff_buf.assign(d_rho * r_ij, 0.0);
            const auto& full_eff = c.c_pno_eff[pid_ij];
            for (std::size_t u = 0; u < d_rho; ++u) {
              std::copy_n(full_eff.data() + ao_rho[u] * r_ij, r_ij, c_ij_eff_buf.data() + u * r_ij);
            }
          }
          const auto& c_ij_eff = ao_rho_is_full ? c.c_pno_eff[pid_ij] : c_ij_eff_buf;
          gather_r_sub(pid_ij, r_ij_mat);

          std::vector<double> tmp_d(dk * r_ij, 0.0), w1_p(r_ik * r_ij, 0.0), w2_p(r_ik * r_ij, 0.0);
          tensor::cpu_gemm('N', 'N', dk, r_ij, dr, w1_ex_j[s].data(), r_ij_mat.data(), tmp_d.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', r_ik, r_ij, dk, c_ik.data(), tmp_d.data(), w1_p.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', dk, r_ij, dr, w2_j[s].data(), r_ij_mat.data(), tmp_d.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', r_ik, r_ij, dk, c_ik.data(), tmp_d.data(), w2_p.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('T', 'N', dk, r_ij, d_rho, g_ao_bare.data(), c_ij_eff.data(),
                           tmp_d.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', r_ik, r_ij, dk, c_ik.data(), tmp_d.data(), w2_p.data(), 1.0,
                           1.0, plan);

          const auto s_ij_ik = compute_pno_overlap(pid_ij, pid_ik);
          std::vector<double> tc_ik, t_ik(r_ik * r_ik, 0.0);
          build_coupled_t2_local(sp_ik, options, tc_ik);
          for (std::size_t a = 0; a < r_ik; ++a)
            for (std::size_t cc = 0; cc < r_ik; ++cc)
              t_ik[a * r_ik + cc] = (i <= k) ? tc_ik[a * r_ik + cc] : tc_ik[cc * r_ik + a];

          const auto& bh_ij = (i <= j) ? bar_h_ij[pid_ij] : bar_h_ji[pid_ij];
          const auto& bh_ji = (j <= i) ? bar_h_ij[pid_ij] : bar_h_ji[pid_ij];
          const std::size_t req_exv =
              sparse_aot::sparse_cc_pair_exchange_ring_vjp_arena_elements(1, 1, r_ij, r_ik);
          ensure_arena(aot_arena, req_exv);
          const auto exv = sparse_aot::run_sparse_cc_pair_exchange_ring_vjp_cpu(
              1, 1, r_ij, r_ik,
              sparse_aot::sparse_cc_pair_exchange_ring_vjp_Inputs{.bar_h_ij = bh_ij.data(),
                                                                  .bar_h_ji = bh_ji.data(),
                                                                  .s_pq = s_ij_ik.data(),
                                                                  .t_q = t_ik.data(),
                                                                  .w1_qp = w1_p.data(),
                                                                  .w2_qp = w2_p.data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          flops_acc +=
              sparse_aot::sparse_cc_pair_exchange_ring_vjp_contraction_work(1, 1, r_ij, r_ik);

          accum_bar_s_pq(pid_ij, pid_ik, exv.bar_s_pq);
          accum_bar_tc(pid_ik, exv.bar_t_q, /*transposed=*/(i > k));

          // Reverse w1_p = c_ik^T * W1 * r_ij_mat and w2_p = c_ik^T * W2 * r_ij_mat + c_ik^T *
          // g_ao_bare^T * c_ij_eff.
          auto pull_w = [&](const std::vector<double>& w_mat, const double* bar_wp,
                            std::vector<double>& bar_w_mat) {
            std::vector<double> cb(dk * r_ij, 0.0);
            tensor::cpu_gemm('N', 'N', dk, r_ij, r_ik, c_ik.data(), bar_wp, cb.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemm('N', 'T', dk, dr, r_ij, cb.data(), r_ij_mat.data(), bar_w_mat.data(),
                             1.0, 1.0, plan);
            std::vector<double> wr(dk * r_ij, 0.0), b_cik(dk * r_ik, 0.0);
            tensor::cpu_gemm('N', 'N', dk, r_ij, dr, w_mat.data(), r_ij_mat.data(), wr.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'T', dk, r_ik, r_ij, wr.data(), bar_wp, b_cik.data(), 1.0, 0.0,
                             plan);
            accum_bar_c_sub(pid_ik, b_cik.data());
            std::vector<double> wtc(dr * r_ik, 0.0), b_rij(dr * r_ij, 0.0);
            tensor::cpu_gemm('T', 'N', dr, r_ik, dk, w_mat.data(), c_ik.data(), wtc.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'N', dr, r_ij, r_ik, wtc.data(), bar_wp, b_rij.data(), 1.0, 0.0,
                             plan);
            accum_bar_r_sub(pid_ij, b_rij.data());
          };
          pull_w(w1_ex_j[s], exv.bar_w1_qp, bar_w1_ex_j[s]);
          pull_w(w2_j[s], exv.bar_w2_qp, bar_w2_j[s]);

          // Reverse c_ik^T * g_ao_bare^T * c_ij_eff!
          {
            std::vector<double> cb(dk * r_ij, 0.0);
            tensor::cpu_gemm('N', 'N', dk, r_ij, r_ik, c_ik.data(), exv.bar_w2_qp, cb.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'T', d_rho, dk, r_ij, c_ij_eff.data(), cb.data(),
                             bar_g_bare.data(), 1.0, 1.0, plan);
            std::vector<double> gtc(dk * r_ij, 0.0), b_cik(dk * r_ik, 0.0);
            tensor::cpu_gemm('T', 'N', dk, r_ij, d_rho, g_ao_bare.data(), c_ij_eff.data(),
                             gtc.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', dk, r_ik, r_ij, gtc.data(), exv.bar_w2_qp, b_cik.data(), 1.0,
                             0.0, plan);
            accum_bar_c_sub(pid_ik, b_cik.data());
            std::vector<double> gc(d_rho * r_ik, 0.0);
            tensor::cpu_gemm('N', 'N', d_rho, r_ik, dk, g_ao_bare.data(), c_ik.data(), gc.data(),
                             1.0, 0.0, plan);
            if (ao_rho_is_full) {
              tensor::cpu_gemm('N', 'N', d_rho, r_ij, r_ik, gc.data(), exv.bar_w2_qp,
                               bar_c_eff_full[pid_ij].data(), 1.0, 1.0, plan);
            } else {
              std::vector<double> b_ceff_sub(d_rho * r_ij, 0.0);
              tensor::cpu_gemm('N', 'N', d_rho, r_ij, r_ik, gc.data(), exv.bar_w2_qp,
                               b_ceff_sub.data(), 1.0, 0.0, plan);
              double* dst = bar_c_eff_full[pid_ij].data();
              for (std::size_t u = 0; u < d_rho; ++u) {
                double* drow = dst + ao_rho[u] * r_ij;
                const double* srow = b_ceff_sub.data() + u * r_ij;
                for (std::size_t a = 0; a < r_ij; ++a) drow[a] += srow[a];
              }
            }
          }
        }

        {
          std::vector<double> bar_g_kj(mk, 0.0);
          for (std::size_t col = 0; col < dk; ++col) {
            const std::size_t nu = ao_k[col];
            for (std::size_t rho : ctx.ao_ovlp_nbrs[nu]) {
              const std::size_t rp = rho_pos[rho];
              if (rp == kInvalidSlot) continue;
              const double bg = bar_g_bare[rp * dk + col];
              if (bg == 0.0) continue;
              const std::size_t idx3 = (rho * nbf + nu) * naux;
              const double* src = ref.df.three_center.data() + idx3;
              double* dst3 = cot_out->bar_3c_ao_extra.data() + idx3;
              for (std::size_t q = 0; q < mk; ++q) {
                const std::size_t sa = ofit.active_aux[q];
                bar_g_kj[q] += bg * src[sa];
                dst3[sa] += bg * g_kj[q];
              }
            }
          }
          std::vector<double> bar_m_kj(mk, 0.0), bar_e_kj(mk, 0.0);
          tensor::cpu_gemv('N', mk, mk, lk, bar_g_kj.data(), bar_m_kj.data(), 1.0, 0.0, plan);
          tensor::cpu_gemv('T', mk, mk, lk, bar_m_kj.data(), bar_e_kj.data(), 1.0, 0.0, plan);
          std::vector<double> bar_lp_j(nbf, 0.0);
          tensor::cpu_gemv('T', mk, nbf, h_k_full.data(), bar_e_kj.data(), bar_lp_j.data(), 1.0,
                           0.0, plan);
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            bar_t1_ao[j * nbf + mu] += bar_lp_j[mu];
            cot_out->bar_l_occ[mu * n_occ + j] += bar_lp_j[mu];
          }
          auto& bl = def_cot.bar_l_fit_orb[k];
          def_cot.orb_fit_touched[k] = 1;
          for (std::size_t q = 0; q < mk; ++q) {
            for (std::size_t r = 0; r < mk; ++r) {
              bl[q * mk + r] += m_kj[q] * bar_g_kj[r] + bar_m_kj[q] * e_kj[r];
            }
          }
          std::vector<double> bh_k(mk * nbf, 0.0);
          const double* lpj = c.lam_p_ao.data() + j * nbf;
          for (std::size_t q = 0; q < mk; ++q) {
            for (std::size_t mu = 0; mu < nbf; ++mu) bh_k[q * nbf + mu] = bar_e_kj[q] * lpj[mu];
          }
          def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, k, ofit.active_aux, bh_k.data(), *cot_out,
                                 flops_acc);
        }
      }

      // Reverse w1_ex_j / w2_j assembly over l -> bar_tc, bar_c/r/b (need_integral_vjp == true)!
      {
        std::vector<double> h_l_sub, b_l_sub(mk * dk, 0.0), k_kl_ao(dk * dk, 0.0);
        for (std::size_t l = 0; l < n_occ; ++l) {
          if (!need_l[l]) continue;
          gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, l, ofit.active_aux, ao_k, h_l_sub,
                            flops_acc);
          tensor::cpu_gemm('N', 'N', mk, dk, mk, lk, h_l_sub.data(), b_l_sub.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', dk, dk, mk, b_l_sub.data(), b_k_sub.data(), k_kl_ao.data(),
                           1.0, 0.0, plan);
          std::vector<double> bar_k_kl(dk * dk, 0.0);
          for (std::size_t j : (*st.cc_neighbors)[l]) {
            const std::size_t s = j_slot[j];
            if (s == kInvalidSlot) continue;
            const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
            if (qid == kInvalidPair) continue;
            const auto& sq = pairs[qid];
            const std::size_t rl = sq.r_pno;
            if (rl == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
            std::vector<double> c_jl, r_jl, sq_tc;
            gather_c_sub(qid, c_jl);
            gather_r_sub(qid, r_jl);
            build_coupled_t2_local(sq, options, sq_tc);
            std::vector<double> kq(dk * rl, 0.0), e1(dk * rl, 0.0), e2(dk * rl, 0.0);
            tensor::cpu_gemm('N', 'N', dk, rl, dk, k_kl_ao.data(), c_jl.data(), kq.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemm('N', (j <= l) ? 'T' : 'N', dk, rl, rl, kq.data(), sq_tc.data(),
                             e1.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', (j <= l) ? 'N' : 'T', dk, rl, rl, kq.data(), sq_tc.data(),
                             e2.data(), 1.0, 0.0, plan);

            std::vector<double> bar_e1(dk * rl, 0.0), bar_e2(dk * rl, 0.0);
            tensor::cpu_gemm('N', 'N', dk, rl, dr, bar_w1_ex_j[s].data(), r_jl.data(),
                             bar_e1.data(), -0.5, 0.0, plan);
            tensor::cpu_gemm('N', 'N', dk, rl, dr, bar_w2_j[s].data(), r_jl.data(), bar_e2.data(),
                             -0.5, 0.0, plan);
            std::vector<double> b_rjl(dr * rl, 0.0);
            tensor::cpu_gemm('T', 'N', dr, rl, dk, bar_w1_ex_j[s].data(), e1.data(), b_rjl.data(),
                             -0.5, 0.0, plan);
            tensor::cpu_gemm('T', 'N', dr, rl, dk, bar_w2_j[s].data(), e2.data(), b_rjl.data(),
                             -0.5, 1.0, plan);
            accum_bar_r_sub(qid, b_rjl.data());
            std::vector<double> bar_tc(rl * rl, 0.0), bar_kq(dk * rl, 0.0);
            if (j <= l) {
              tensor::cpu_gemm('T', 'N', rl, rl, dk, bar_e1.data(), kq.data(), bar_tc.data(), 1.0,
                               1.0, plan);
              tensor::cpu_gemm('N', 'N', dk, rl, rl, bar_e1.data(), sq_tc.data(), bar_kq.data(),
                               1.0, 1.0, plan);
              tensor::cpu_gemm('T', 'N', rl, rl, dk, kq.data(), bar_e2.data(), bar_tc.data(), 1.0,
                               1.0, plan);
              tensor::cpu_gemm('N', 'T', dk, rl, rl, bar_e2.data(), sq_tc.data(), bar_kq.data(),
                               1.0, 1.0, plan);
            } else {
              tensor::cpu_gemm('T', 'N', rl, rl, dk, kq.data(), bar_e1.data(), bar_tc.data(), 1.0,
                               1.0, plan);
              tensor::cpu_gemm('N', 'T', dk, rl, rl, bar_e1.data(), sq_tc.data(), bar_kq.data(),
                               1.0, 1.0, plan);
              tensor::cpu_gemm('T', 'N', rl, rl, dk, bar_e2.data(), kq.data(), bar_tc.data(), 1.0,
                               1.0, plan);
              tensor::cpu_gemm('N', 'N', dk, rl, rl, bar_e2.data(), sq_tc.data(), bar_kq.data(),
                               1.0, 1.0, plan);
            }
            accum_bar_tc(qid, bar_tc.data(), false);
            tensor::cpu_gemm('N', 'T', dk, dk, rl, bar_kq.data(), c_jl.data(), bar_k_kl.data(), 1.0,
                             1.0, plan);
            std::vector<double> b_cjl(dk * rl, 0.0);
            tensor::cpu_gemm('T', 'N', dk, rl, dk, k_kl_ao.data(), bar_kq.data(), b_cjl.data(), 1.0,
                             0.0, plan);
            accum_bar_c_sub(qid, b_cjl.data());
          }
          std::vector<double> bar_b_l(mk * dk, 0.0);
          tensor::cpu_gemm('N', 'T', mk, dk, dk, b_k_sub.data(), bar_k_kl.data(), bar_b_l.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', mk, dk, dk, b_l_sub.data(), bar_k_kl.data(),
                           bar_b_k_sub.data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'T', mk, mk, dk, bar_b_l.data(), h_l_sub.data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          def_cot.orb_fit_touched[k] = 1;
          std::vector<double> bar_h_l(mk * dk, 0.0);
          tensor::cpu_gemm('T', 'N', mk, dk, mk, lk, bar_b_l.data(), bar_h_l.data(), 1.0, 0.0,
                           plan);
          def_cot.add_bar_h_cols(ref, ctx, orb_aux_slot, l, ofit.active_aux, ao_k, bar_h_l.data(),
                                 *cot_out, flops_acc);
        }
        tensor::cpu_gemm('N', 'T', mk, mk, dk, bar_b_k_sub.data(), h_k_sub.data(),
                         def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
        def_cot.orb_fit_touched[k] = 1;
        std::vector<double> bar_h_k(mk * dk, 0.0);
        tensor::cpu_gemm('T', 'N', mk, dk, mk, lk, bar_b_k_sub.data(), bar_h_k.data(), 1.0, 0.0,
                         plan);
        def_cot.add_bar_h_cols(ref, ctx, orb_aux_slot, k, ofit.active_aux, ao_k, bar_h_k.data(),
                               *cot_out, flops_acc);
      }
    }
    // Exact pullback of c_pno_eff[pid] = C_pno[pid] - L_occ * (T1 * Q_p) for need_integral_vjp!
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      if (r == 0) continue;
      for (std::size_t u = 0; u < nbf * r; ++u) bar_c_pno_ao[pid][u] += bar_c_eff_full[pid][u];
      std::vector<double> bar_t1_q(n_occ * r, 0.0);
      tensor::cpu_gemm('T', 'N', n_occ, r, nbf, l_occ.data(), bar_c_eff_full[pid].data(),
                       bar_t1_q.data(), -1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_occ, n_vir, r, bar_t1_q.data(), pairs[pid].q_pno.data(),
                       bar_t1_out.data(), 1.0, 1.0, plan);
      if (c.t1_nonzero) {
        std::vector<double> t1_q(n_occ * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, r, n_vir, t1.data(), pairs[pid].q_pno.data(), t1_q.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, n_occ, r, bar_c_eff_full[pid].data(), t1_q.data(),
                         cot_out->bar_l_occ.data(), -1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, r, n_occ, t1.data(), bar_t1_q.data(),
                         pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      }
    }
  }  // end if (!need_integral_vjp) / else

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4d: Coulomb ring, F_oo transfer, F_vv * T2_self!
  // --------------------------------------------------------------------------------------------
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (r == 0) continue;

    if (mp > 0) {
      const std::size_t req_crv =
          sparse_aot::sparse_cc_pair_coulomb_ring_vjp_arena_elements(mp, 1, r, 1);
      ensure_arena(aot_arena, req_crv);
      const auto crv_ij = sparse_aot::run_sparse_cc_pair_coulomb_ring_vjp_cpu(
          mp, 1, r, 1,
          sparse_aot::sparse_cc_pair_coulomb_ring_vjp_Inputs{.bar_h_coul = bar_h_ij[pid].data(),
                                                             .bvo_q = c.bvo_q_j[pid].data(),
                                                             .xa_q = c.xa_q[pid].data(),
                                                             .xb_q = c.xb_q[pid].data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      auto& bar_bvo_j_dst = (sp.i == sp.j) ? bar_bvo_q_i[pid] : bar_bvo_q_j[pid];
      for (std::size_t u = 0; u < mp * r; ++u) {
        bar_bvo_j_dst[u] += crv_ij.bar_bvo_q[u];
        bar_xa_q[pid][u] += crv_ij.bar_xa_q[u];
        bar_xb_q[pid][u] += crv_ij.bar_xb_q[u];
      }
      flops_acc += sparse_aot::sparse_cc_pair_coulomb_ring_vjp_contraction_work(mp, 1, r, 1);
      if (sp.i != sp.j) {
        const auto crv_ji = sparse_aot::run_sparse_cc_pair_coulomb_ring_vjp_cpu(
            mp, 1, r, 1,
            sparse_aot::sparse_cc_pair_coulomb_ring_vjp_Inputs{.bar_h_coul = bar_h_ji[pid].data(),
                                                               .bvo_q = c.bvo_q_i[pid].data(),
                                                               .xa_q = c.xb_q[pid].data(),
                                                               .xb_q = c.xa_q[pid].data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t u = 0; u < mp * r; ++u) {
          bar_bvo_q_i[pid][u] += crv_ji.bar_bvo_q[u];
          bar_xb_q[pid][u] += crv_ji.bar_xa_q[u];
          bar_xa_q[pid][u] += crv_ji.bar_xb_q[u];
        }
        flops_acc += sparse_aot::sparse_cc_pair_coulomb_ring_vjp_contraction_work(mp, 1, r, 1);
      }
    }

    auto rev_foo = [&](std::size_t occ_a, std::size_t occ_b, const std::vector<double>& bh) {
      for (std::size_t k : (*st.cc_neighbors)[occ_b]) {
        const double fki = c.f_oo[k * n_occ + occ_a];
        const std::size_t qid = (*st.cc_pair_lookup)[k * n_occ + occ_b];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rq = sq.r_pno;
        if (rq == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
        const auto s_pq = compute_pno_overlap(pid, qid);
        std::vector<double> sq_tc, sq_dir(rq * rq, 0.0);
        build_coupled_t2_local(sq, options, sq_tc);
        if (k <= occ_b) {
          sq_dir = std::move(sq_tc);
        } else {
          for (std::size_t a = 0; a < rq; ++a)
            for (std::size_t b = 0; b < rq; ++b) sq_dir[a * rq + b] = sq_tc[b * rq + a];
        }
        const std::size_t req_tr =
            sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_tr);
        const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_dir.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        double dot_fy = 0.0;
        for (std::size_t idx = 0; idx < r * r; ++idx) dot_fy += bh[idx] * tr.y_p[idx];
        bar_f_oo[k * n_occ + occ_a] -= dot_fy;
        if (std::abs(fki) <= 1.0e-16) continue;
        std::vector<double> bar_y(r * r, 0.0);
        for (std::size_t idx = 0; idx < r * r; ++idx) bar_y[idx] = -fki * bh[idx];
        const std::size_t req_trv =
            sparse_aot::sparse_cc_pair_transfer_contract_vjp_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_trv);
        const auto trv = sparse_aot::run_sparse_cc_pair_transfer_contract_vjp_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_vjp_Inputs{
                .bar_y_p = bar_y.data(), .m_q = sq_dir.data(), .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc += sparse_aot::sparse_cc_pair_transfer_contract_vjp_contraction_work(1, 1, r, rq);
        accum_bar_s_pq(pid, qid, trv.bar_s_pq);
        accum_bar_tc(qid, trv.bar_m_q, /*transposed=*/(k > occ_b));
      }
    };
    rev_foo(sp.i, sp.j, bar_h_ij[pid]);
    if (sp.i != sp.j) rev_foo(sp.j, sp.i, bar_h_ji[pid]);

    std::vector<double> t2_self, bar_ts(r * r, 0.0);
    build_self_weighted_t2_local(sp, options, t2_self);
    tensor::cpu_gemm('N', 'T', r, r, r, bar_h_ij[pid].data(), t2_self.data(),
                     bar_f_vv_pairs[pid].data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('T', 'N', r, r, r, c.f_vv_pairs[pid].data(), bar_h_ij[pid].data(),
                     bar_ts.data(), 1.0, 1.0, plan);
    if (sp.i != sp.j) {
      tensor::cpu_gemm('N', 'N', r, r, r, bar_h_ji[pid].data(), t2_self.data(),
                       bar_f_vv_pairs[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', r, r, r, bar_h_ji[pid].data(), c.f_vv_pairs[pid].data(),
                       bar_ts.data(), 1.0, 1.0, plan);
    }
    accum_bar_t2_self(pid, bar_ts.data());
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4c (W_oooo) + Step 4.4b (g_vovo) + Step 4.4a (PP ladder & b_vv0)!
  // --------------------------------------------------------------------------------------------
#if GENERATIVEQC_HAS_CUDA
  std::vector<std::vector<double>> cuda_bar_bt_vv(options.use_cuda ? n_pairs : 0);
  std::vector<std::vector<double>> cuda_bar_t2_pp(options.use_cuda ? n_pairs : 0);
  // bar_bt_vv is always needed for d(bt_vv)/d(t1) = -b_ov (even at t1==0) and integral VJP.
  constexpr bool need_pp_bar_bt_vv = true;
  if (options.use_cuda && st.cuda_ctx != nullptr) {
    const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
    struct VjpBucketKey {
      std::size_t r_pad;
      std::size_t m_pad;
      bool operator<(const VjpBucketKey& o) const noexcept {
        return std::tie(r_pad, m_pad) < std::tie(o.r_pad, o.m_pad);
      }
    };
    auto checked_mul_vjp = [](std::size_t a, std::size_t b, const char* what) -> std::size_t {
      if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("SparseDlpno CUDA VJP overflow in ") + what);
      }
      return a * b;
    };
    auto checked_ceil_vjp = [&](std::size_t x, std::size_t a) -> std::size_t {
      if (x == 0) return 0;
      if (a - 1 > std::numeric_limits<std::size_t>::max() - x) {
        throw std::overflow_error("SparseDlpno CUDA VJP bucket alignment overflow");
      }
      return checked_mul_vjp((x + a - 1) / a, a, "vjp bucket align");
    };
    std::map<VjpBucketKey, std::vector<std::size_t>> bucket_map;
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      const std::size_t m = pairs[pid].fit.active_aux.size();
      if (r == 0 || m == 0) continue;
      const std::size_t r_pad = checked_ceil_vjp(r, align);
      const std::size_t m_pad = checked_ceil_vjp(m, align);
      const std::size_t rr_chk = checked_mul_vjp(r_pad, r_pad, "vjp r_pad^2");
      (void)checked_mul_vjp(m_pad, rr_chk, "vjp m_pad*r_pad^2");
      bucket_map[{r_pad, m_pad}].push_back(pid);
    }
    const std::uint64_t bvv_gen = c.cuda_btvv_generation;
    const bool bvv_already_resident =
        (bvv_gen != 0) && has_resident_ladder_vjp_cuda(st.cuda_ctx, bvv_gen, need_pp_bar_bt_vv,
                                                       options.device_memory_budget_bytes);
    std::vector<SparseCudaLadderVjpBucket> gpu_buckets;
    std::vector<std::vector<std::size_t>> bucket_pids;
    for (const auto& [key, pids] : bucket_map) {
      SparseCudaLadderVjpBucket b{};
      b.n_pairs = pids.size();
      b.r_pad = key.r_pad;
      b.m_pad = key.m_pad;
      b.b_vv_generation = bvv_gen;
      b.need_bar_bt_vv = need_pp_bar_bt_vv;
      const std::size_t rr_pad = b.r_pad * b.r_pad;
      const std::size_t mrr_pad = b.m_pad * rr_pad;
      if (!bvv_already_resident) b.b_vv.assign(b.n_pairs * mrr_pad, 0.0);
      b.bar_r_pp.assign(b.n_pairs * rr_pad, 0.0);
      if (need_pp_bar_bt_vv) b.t2.assign(b.n_pairs * rr_pad, 0.0);
      for (std::size_t slot = 0; slot < pids.size(); ++slot) {
        const std::size_t pid = pids[slot];
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno, m = sp.fit.active_aux.size();
        double* dst_br = b.bar_r_pp.data() + slot * rr_pad;
        for (std::size_t a = 0; a < r; ++a) {
          std::copy_n(bar_r2_in[pid].data() + a * r, r, dst_br + a * b.r_pad);
        }
        if (need_pp_bar_bt_vv) {
          std::vector<double> t2_self;
          build_self_weighted_t2_local(sp, options, t2_self);
          double* dst_t = b.t2.data() + slot * rr_pad;
          for (std::size_t a = 0; a < r; ++a) {
            std::copy_n(t2_self.data() + a * r, r, dst_t + a * b.r_pad);
          }
        }
        if (!bvv_already_resident) {
          double* dst_b = b.b_vv.data() + slot * mrr_pad;
          for (std::size_t q = 0; q < m; ++q) {
            for (std::size_t a = 0; a < r; ++a) {
              std::copy_n(c.bt_vv_p[pid].data() + (q * r + a) * r, r,
                          dst_b + q * rr_pad + a * b.r_pad);
            }
          }
        }
      }
      gpu_buckets.push_back(std::move(b));
      bucket_pids.push_back(pids);
    }
    flops_acc += run_sparse_dlpno_ladder_vjp_buckets_cuda(
        gpu_buckets, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
    for (std::size_t bi = 0; bi < gpu_buckets.size(); ++bi) {
      const auto& b = gpu_buckets[bi];
      const auto& pids = bucket_pids[bi];
      const std::size_t rr_pad = b.r_pad * b.r_pad;
      const std::size_t mrr_pad = b.m_pad * rr_pad;
      for (std::size_t slot = 0; slot < pids.size(); ++slot) {
        const std::size_t pid = pids[slot];
        const std::size_t r = pairs[pid].r_pno, m = pairs[pid].fit.active_aux.size();
        cuda_bar_t2_pp[pid].assign(r * r, 0.0);
        const double* src_t = b.bar_t2.data() + slot * rr_pad;
        for (std::size_t a = 0; a < r; ++a) {
          std::copy_n(src_t + a * b.r_pad, r, cuda_bar_t2_pp[pid].data() + a * r);
        }
        if (need_pp_bar_bt_vv) {
          cuda_bar_bt_vv[pid].assign(m * r * r, 0.0);
          const double* src_b = b.bar_bt_vv.data() + slot * mrr_pad;
          for (std::size_t q = 0; q < m; ++q) {
            for (std::size_t a = 0; a < r; ++a) {
              std::copy_n(src_b + q * rr_pad + a * b.r_pad, r,
                          cuda_bar_bt_vv[pid].data() + (q * r + a) * r);
            }
          }
        }
      }
    }
  }
#endif

  std::vector<double> h_lam_i, h_lam_j;
  std::vector<std::vector<double>> bar_h_t1_orb(n_occ);
  for (std::size_t o = 0; o < n_occ; ++o) {
    bar_h_t1_orb[o].assign(ctx.aux_union_k[o].size() * nbf, 0.0);
  }
  auto add_cached_h_t1_rev = [&](std::size_t o, const std::vector<std::size_t>& active_aux,
                                 double* h_out) {
    if (!c.t1_nonzero || c.h_t1_orb[o].empty()) return;
    const std::size_t m = active_aux.size();
    const auto& pos_row = ctx.aux_pos_k[o];
    const auto& src_orb = c.h_t1_orb[o];
    for (std::size_t q = 0; q < m; ++q) {
      const std::size_t pos = pos_row[active_aux[q]];
      const double* src = src_orb.data() + pos * nbf;
      double* dst = h_out + q * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) dst[mu] += src[mu];
    }
  };
  auto accum_bar_h_t1_rev = [&](std::size_t o, const std::vector<std::size_t>& active_aux,
                                const double* bh_in) {
    const std::size_t m = active_aux.size();
    const auto& pos_row = ctx.aux_pos_k[o];
    auto& dst_orb = bar_h_t1_orb[o];
    for (std::size_t q = 0; q < m; ++q) {
      const std::size_t pos = pos_row[active_aux[q]];
      double* dst = dst_orb.data() + pos * nbf;
      const double* src = bh_in + q * nbf;
      for (std::size_t mu = 0; mu < nbf; ++mu) dst[mu] += src[mu];
    }
  };

  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (r == 0 || mp == 0) continue;
    const double* lp = fit_l_ptr(sp.fit, ref);

    // Reuse cached lam_h_pno = c.c_pno_eff[pid] when !need_integral_vjp (zero O(N^3) t1*Q_p!).
    std::vector<double> t1_q;
    if (c.t1_nonzero && need_integral_vjp) {
      t1_q.assign(n_occ * r, 0.0);
      tensor::cpu_gemm('N', 'N', n_occ, r, n_vir, t1.data(), sp.q_pno.data(), t1_q.data(), 1.0, 0.0,
                       plan);
    }
    const std::vector<double>& lam_h_pno = c.c_pno_eff[pid];
    gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, sp.i, sp.fit.active_aux, h_lam_i,
                      flops_acc);
    if (c.t1_nonzero) add_cached_h_t1_rev(sp.i, sp.fit.active_aux, h_lam_i.data());
    if (sp.i != sp.j) {
      gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, sp.j, sp.fit.active_aux, h_lam_j,
                        flops_acc);
      if (c.t1_nonzero) add_cached_h_t1_rev(sp.j, sp.fit.active_aux, h_lam_j.data());
    }
    std::vector<double> bar_h_lam_i(mp * nbf, 0.0), bar_h_lam_j(sp.i == sp.j ? 0 : (mp * nbf), 0.0);

    // (4.4c) Reverse W_oooo using static ctx.b_ov_pair[pid] & cached c.bt_oo_i/j via BLAS-3 W_mat!
    const auto& occ_list = ctx.pair_occ_list[pid];
    const auto& occ_pos = ctx.pair_occ_pos[pid];
    const std::size_t n_loc_occ = occ_list.size();
    if (n_loc_occ > 0) {
      {
        std::vector<double> l_sub;
        if (need_integral_vjp) {
          l_sub.assign(nbf * n_loc_occ, 0.0);
          for (std::size_t cc = 0; cc < n_loc_occ; ++cc) {
            const double* lo = ctx.l_occ_cols.data() + occ_list[cc] * nbf;
            for (std::size_t mu = 0; mu < nbf; ++mu) l_sub[mu * n_loc_occ + cc] = lo[mu];
          }
        }
        std::vector<double> e_oo_i, e_oo_j, bt_oo_i_local, bt_oo_j_local;
        if (need_integral_vjp) {
          e_oo_i.assign(mp * n_loc_occ, 0.0);
          bt_oo_i_local.assign(mp * n_loc_occ, 0.0);
          tensor::cpu_gemm('N', 'N', mp, n_loc_occ, nbf, h_lam_i.data(), l_sub.data(),
                           e_oo_i.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', mp, n_loc_occ, mp, lp, e_oo_i.data(), bt_oo_i_local.data(),
                           1.0, 0.0, plan);
          if (sp.i != sp.j) {
            e_oo_j.assign(mp * n_loc_occ, 0.0);
            bt_oo_j_local.assign(mp * n_loc_occ, 0.0);
            tensor::cpu_gemm('N', 'N', mp, n_loc_occ, nbf, h_lam_j.data(), l_sub.data(),
                             e_oo_j.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', mp, n_loc_occ, mp, lp, e_oo_j.data(), bt_oo_j_local.data(),
                             1.0, 0.0, plan);
          }
        }
        const auto& bt_oo_i = need_integral_vjp ? bt_oo_i_local : c.bt_oo_i[pid];
        const auto& bt_oo_j =
            (sp.i == sp.j) ? bt_oo_i : (need_integral_vjp ? bt_oo_j_local : c.bt_oo_j[pid]);
        const auto& b_kq = ctx.b_ov_pair[pid];
        std::vector<double> e_kq;
        std::vector<double> h_ko;
        if (need_integral_vjp) {
          e_kq.assign(n_loc_occ * mp * r, 0.0);
          for (std::size_t idx = 0; idx < n_loc_occ; ++idx) {
            gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, occ_list[idx], sp.fit.active_aux,
                              h_ko, flops_acc);
            tensor::cpu_gemm('N', 'N', mp, r, nbf, h_ko.data(), ctx.c_pno_ao[pid].data(),
                             e_kq.data() + idx * mp * r, 1.0, 0.0, plan);
          }
        }
        std::vector<double> b_kqt(n_loc_occ * mp * r, 0.0);
        std::vector<double> t2_self;
        build_self_weighted_t2_local(sp, options, t2_self);
        tensor::cpu_gemm('N', 'N', n_loc_occ * mp, r, r, b_kq.data(), t2_self.data(), b_kqt.data(),
                         1.0, 0.0, plan);

        // Precompute full [n_loc_occ, n_loc_occ] W_mat = bt_oo_i^T bt_oo_j + b_kqt * b_kq^T!
        std::vector<double> w_mat(n_loc_occ * n_loc_occ, 0.0);
        tensor::cpu_gemm('T', 'N', n_loc_occ, n_loc_occ, mp, bt_oo_i.data(), bt_oo_j.data(),
                         w_mat.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_loc_occ, n_loc_occ, mp * r, b_kqt.data(), b_kq.data(),
                         w_mat.data(), 1.0, 1.0, plan);
        flops_acc += 2 * n_loc_occ * n_loc_occ * (mp + mp * r);

        std::vector<double> bar_w_mat(n_loc_occ * n_loc_occ, 0.0);

        for (std::size_t qid : (*st.overlapping_pairs)[pid]) {
          const auto& sq = pairs[qid];
          const std::size_t rq = sq.r_pno;
          if (rq == 0 || pair_cc_weight_of(sq, options) <= 0.0) continue;
          const auto& s_pq = compute_pno_overlap(pid, qid);
          std::vector<double> sq_tc;
          build_coupled_t2_local(sq, options, sq_tc);
          auto rev_one_w = [&](std::size_t k_o, std::size_t l_o, const std::vector<double>& m_q,
                               bool trans_q) {
            const std::size_t pk = occ_pos[k_o], pl = occ_pos[l_o];
            const double w_val = w_mat[pk * n_loc_occ + pl];
            const std::size_t req_tr =
                sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
            ensure_arena(aot_arena, req_tr);
            const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
                1, 1, r, rq,
                sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = m_q.data(),
                                                                    .s_pq = s_pq.data()},
                aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
            double bw = 0.0;
            for (std::size_t idx = 0; idx < r * r; ++idx) bw += bar_r2_in[pid][idx] * tr.y_p[idx];
            bar_w_mat[pk * n_loc_occ + pl] += bw;
            if (std::abs(w_val) <= 1.0e-16) return;
            std::vector<double> bar_y(r * r, 0.0);
            for (std::size_t idx = 0; idx < r * r; ++idx) bar_y[idx] = w_val * bar_r2_in[pid][idx];
            const std::size_t req_trv =
                sparse_aot::sparse_cc_pair_transfer_contract_vjp_arena_elements(1, 1, r, rq);
            ensure_arena(aot_arena, req_trv);
            const auto trv = sparse_aot::run_sparse_cc_pair_transfer_contract_vjp_cpu(
                1, 1, r, rq,
                sparse_aot::sparse_cc_pair_transfer_contract_vjp_Inputs{
                    .bar_y_p = bar_y.data(), .m_q = m_q.data(), .s_pq = s_pq.data()},
                aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
            flops_acc +=
                sparse_aot::sparse_cc_pair_transfer_contract_vjp_contraction_work(1, 1, r, rq);
            accum_bar_s_pq(pid, qid, trv.bar_s_pq);
            accum_bar_tc(qid, trv.bar_m_q, trans_q);
          };
          rev_one_w(sq.i, sq.j, sq_tc, false);
          if (sq.i != sq.j) {
            std::vector<double> sq_tc_t(rq * rq, 0.0);
            for (std::size_t a = 0; a < rq; ++a)
              for (std::size_t b = 0; b < rq; ++b) sq_tc_t[a * rq + b] = sq_tc[b * rq + a];
            rev_one_w(sq.j, sq.i, sq_tc_t, true);
          }
        }

        // Batched BLAS-3 pullback of bar_w_mat into bar_bt_oo_i/j, bar_b_kqt, bar_b_kq!
        std::vector<double> bar_bt_oo_i(mp * n_loc_occ, 0.0),
            bar_bt_oo_j(sp.i == sp.j ? 0 : (mp * n_loc_occ), 0.0);
        std::vector<double> bar_b_kqt(n_loc_occ * mp * r, 0.0);
        std::vector<double> bar_b_kq(need_integral_vjp ? (n_loc_occ * mp * r) : 0, 0.0);
        tensor::cpu_gemm('N', 'T', mp, n_loc_occ, n_loc_occ, bt_oo_j.data(), bar_w_mat.data(),
                         bar_bt_oo_i.data(), 1.0, 0.0, plan);
        if (sp.i == sp.j) {
          tensor::cpu_gemm('N', 'N', mp, n_loc_occ, n_loc_occ, bt_oo_i.data(), bar_w_mat.data(),
                           bar_bt_oo_i.data(), 1.0, 1.0, plan);
        } else {
          tensor::cpu_gemm('N', 'N', mp, n_loc_occ, n_loc_occ, bt_oo_i.data(), bar_w_mat.data(),
                           bar_bt_oo_j.data(), 1.0, 0.0, plan);
        }
        tensor::cpu_gemm('N', 'N', n_loc_occ, mp * r, n_loc_occ, bar_w_mat.data(), b_kq.data(),
                         bar_b_kqt.data(), 1.0, 0.0, plan);
        if (need_integral_vjp) {
          tensor::cpu_gemm('T', 'N', n_loc_occ, mp * r, n_loc_occ, bar_w_mat.data(), b_kqt.data(),
                           bar_b_kq.data(), 1.0, 0.0, plan);
        }
        flops_acc += 2 * n_loc_occ * n_loc_occ * (2 * mp + (need_integral_vjp ? 2 : 1) * mp * r);

        // Reverse bt_oo_i/j -> bar_h_lam_i/j, bar_l_occ, bar_l_fit_pair!
        std::vector<double> l_sub_ol;
        const auto& ao_ol = ctx.pair_ao_ol[pid];
        const std::size_t d_ol = ao_ol.size();
        if (!need_integral_vjp && d_ol > 0) {
          l_sub_ol.assign(d_ol * n_loc_occ, 0.0);
          for (std::size_t cc = 0; cc < n_loc_occ; ++cc) {
            const double* lo = ctx.l_occ_cols.data() + occ_list[cc] * nbf;
            for (std::size_t u = 0; u < d_ol; ++u) l_sub_ol[u * n_loc_occ + cc] = lo[ao_ol[u]];
          }
        }
        auto pull_bt_oo = [&](const std::vector<double>& bar_btoo, const std::vector<double>& e_oo,
                              const std::vector<double>& h_lam, std::vector<double>& bar_h_lam) {
          std::vector<double> bar_eoo(mp * n_loc_occ, 0.0);
          tensor::cpu_gemm('T', 'N', mp, n_loc_occ, mp, lp, bar_btoo.data(), bar_eoo.data(), 1.0,
                           0.0, plan);
          if (!need_integral_vjp) {
            if (d_ol > 0) {
              std::vector<double> bh_sub(mp * d_ol, 0.0);
              tensor::cpu_gemm('N', 'T', mp, d_ol, n_loc_occ, bar_eoo.data(), l_sub_ol.data(),
                               bh_sub.data(), 1.0, 0.0, plan);
              for (std::size_t q = 0; q < mp; ++q) {
                double* dst = bar_h_lam.data() + q * nbf;
                const double* src = bh_sub.data() + q * d_ol;
                for (std::size_t u = 0; u < d_ol; ++u) dst[ao_ol[u]] += src[u];
              }
              flops_acc += 2 * mp * d_ol * n_loc_occ;
            }
          } else {
            tensor::cpu_gemm('N', 'T', mp, nbf, n_loc_occ, bar_eoo.data(), l_sub.data(),
                             bar_h_lam.data(), 1.0, 1.0, plan);
            tensor::cpu_gemm('N', 'T', mp, mp, n_loc_occ, bar_btoo.data(), e_oo.data(),
                             def_cot.bar_l_fit_pair[pid].data(), 1.0, 1.0, plan);
            def_cot.pair_fit_touched[pid] = 1;
            std::vector<double> bar_lsub(nbf * n_loc_occ, 0.0);
            tensor::cpu_gemm('T', 'N', nbf, n_loc_occ, mp, h_lam.data(), bar_eoo.data(),
                             bar_lsub.data(), 1.0, 0.0, plan);
            for (std::size_t cc = 0; cc < n_loc_occ; ++cc) {
              const std::size_t ko = occ_list[cc];
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                cot_out->bar_l_occ[mu * n_occ + ko] += bar_lsub[mu * n_loc_occ + cc];
              }
            }
          }
        };
        pull_bt_oo(bar_bt_oo_i, e_oo_i, h_lam_i, bar_h_lam_i);
        if (sp.i != sp.j) pull_bt_oo(bar_bt_oo_j, e_oo_j, h_lam_j, bar_h_lam_j);

        // Reverse b_kqt = b_kq * t2_self -> bar_t2_self, bar_b_kq!
        std::vector<double> bar_ts(r * r, 0.0);
        tensor::cpu_gemm('T', 'N', r, r, n_loc_occ * mp, b_kq.data(), bar_b_kqt.data(),
                         bar_ts.data(), 1.0, 0.0, plan);
        accum_bar_t2_self(pid, bar_ts.data());
        if (need_integral_vjp) {
          tensor::cpu_gemm('N', 'T', n_loc_occ * mp, r, r, bar_b_kqt.data(), t2_self.data(),
                           bar_b_kq.data(), 1.0, 1.0, plan);
          for (std::size_t idx = 0; idx < n_loc_occ; ++idx) {
            const double* bb = bar_b_kq.data() + idx * mp * r;
            const double* ee = e_kq.data() + idx * mp * r;
            tensor::cpu_gemm('N', 'T', mp, mp, r, bb, ee, def_cot.bar_l_fit_pair[pid].data(), 1.0,
                             1.0, plan);
            def_cot.pair_fit_touched[pid] = 1;
            std::vector<double> bar_e(mp * r, 0.0);
            tensor::cpu_gemm('T', 'N', mp, r, mp, lp, bb, bar_e.data(), 1.0, 0.0, plan);
            gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, occ_list[idx], sp.fit.active_aux,
                              h_ko, flops_acc);
            tensor::cpu_gemm('T', 'N', nbf, r, mp, h_ko.data(), bar_e.data(),
                             bar_c_pno_ao[pid].data(), 1.0, 1.0, plan);
            std::vector<double> bar_h(mp * nbf, 0.0);
            tensor::cpu_gemm('N', 'T', mp, nbf, r, bar_e.data(), ctx.c_pno_ao[pid].data(),
                             bar_h.data(), 1.0, 0.0, plan);
            def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, occ_list[idx], sp.fit.active_aux,
                                   bar_h.data(), *cot_out, flops_acc);
          }
        }
      }
    }

    // (4.4b) Reverse r2[pid] += bvo_q_i^T * bvo_q_j + bvo_q_i/j = L_p * (h_lam_i/j * lam_h_pno)!
    if (sp.i == sp.j) {
      tensor::cpu_gemm('N', 'T', mp, r, r, c.bvo_q_i[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_i[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', mp, r, r, c.bvo_q_i[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_i[pid].data(), 1.0, 1.0, plan);
    } else {
      tensor::cpu_gemm('N', 'T', mp, r, r, c.bvo_q_j[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_i[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', mp, r, r, c.bvo_q_i[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_j[pid].data(), 1.0, 1.0, plan);
    }
    std::vector<double> bar_lam_h_pno(nbf * r, 0.0);
    auto pull_bvo = [&](const std::vector<double>& bar_bvo, const std::vector<double>& h_lam,
                        std::vector<double>& bar_h_lam) {
      std::vector<double> bar_e_vo(mp * r, 0.0);
      tensor::cpu_gemm('T', 'N', mp, r, mp, lp, bar_bvo.data(), bar_e_vo.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', mp, nbf, r, bar_e_vo.data(), lam_h_pno.data(), bar_h_lam.data(),
                       1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', nbf, r, mp, h_lam.data(), bar_e_vo.data(), bar_lam_h_pno.data(),
                       1.0, 1.0, plan);
      if (need_integral_vjp) {
        std::vector<double> e_vo(mp * r, 0.0);
        tensor::cpu_gemm('N', 'N', mp, r, nbf, h_lam.data(), lam_h_pno.data(), e_vo.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'T', mp, mp, r, bar_bvo.data(), e_vo.data(),
                         def_cot.bar_l_fit_pair[pid].data(), 1.0, 1.0, plan);
        def_cot.pair_fit_touched[pid] = 1;
      }
    };
    pull_bvo(bar_bvo_q_i[pid], h_lam_i, bar_h_lam_i);
    if (sp.i != sp.j) pull_bvo(bar_bvo_q_j[pid], h_lam_j, bar_h_lam_j);

    // Reverse lam_h_pno = c_pno_ao[pid] - L_occ * (t1 * Q_p) -> compact active AO/occ pullback!
    {
      std::vector<std::size_t> nz_ao;
      nz_ao.reserve(nbf);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double rmax = 0.0;
        const double* row = bar_lam_h_pno.data() + mu * r;
        for (std::size_t a = 0; a < r; ++a) rmax = std::max(rmax, std::abs(row[a]));
        if (rmax > 1.0e-16) nz_ao.push_back(mu);
      }
      const std::size_t d_nz = nz_ao.size();
      if (d_nz > 0) {
        std::vector<std::size_t> act_o;
        std::vector<double> l_sub;
        act_o.reserve(n_occ);
        for (std::size_t o = 0; o < n_occ; ++o) {
          const double* lo = ctx.l_occ_cols.data() + o * nbf;
          double lmax = 0.0;
          for (std::size_t u = 0; u < d_nz; ++u) lmax = std::max(lmax, std::abs(lo[nz_ao[u]]));
          if (lmax > 1.0e-15) {
            act_o.push_back(o);
            const std::size_t base = l_sub.size();
            l_sub.resize(base + d_nz);
            for (std::size_t u = 0; u < d_nz; ++u) l_sub[base + u] = lo[nz_ao[u]];
          }
        }
        const std::size_t no_act = act_o.size();
        if (no_act > 0) {
          std::vector<double> blam_sub(d_nz * r, 0.0), bar_t1_q_sub(no_act * r, 0.0);
          for (std::size_t u = 0; u < d_nz; ++u) {
            std::copy_n(bar_lam_h_pno.data() + nz_ao[u] * r, r, blam_sub.data() + u * r);
          }
          tensor::cpu_gemm('N', 'N', no_act, r, d_nz, l_sub.data(), blam_sub.data(),
                           bar_t1_q_sub.data(), -1.0, 0.0, plan);
          flops_acc += 2 * no_act * r * d_nz;
          accum_bar_t1_q_to_ao_s(pid, act_o, bar_t1_q_sub.data());
          if (need_integral_vjp && c.t1_nonzero) {
            std::vector<double> t1_sub(no_act * n_vir, 0.0);
            for (std::size_t idx = 0; idx < no_act; ++idx) {
              std::copy_n(t1.data() + act_o[idx] * n_vir, n_vir, t1_sub.data() + idx * n_vir);
            }
            tensor::cpu_gemm('T', 'N', n_vir, r, no_act, t1_sub.data(), bar_t1_q_sub.data(),
                             pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
          }
        }
      }
      if (need_integral_vjp) {
        for (std::size_t u = 0; u < nbf * r; ++u) bar_c_pno_ao[pid][u] += bar_lam_h_pno[u];
        if (c.t1_nonzero) {
          tensor::cpu_gemm('N', 'T', nbf, n_occ, r, bar_lam_h_pno.data(), t1_q.data(),
                           cot_out->bar_l_occ.data(), -1.0, 1.0, plan);
        }
      }
    }

    // Reverse h_lam_i/j -> accumulate into per-orbital bar_h_t1_orb[o] (flushed once per orb!).
    accum_bar_h_t1_rev(sp.i, sp.fit.active_aux, bar_h_lam_i.data());
    if (need_integral_vjp) {
      def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, sp.i, sp.fit.active_aux, bar_h_lam_i.data(),
                             *cot_out, flops_acc);
    }
    if (sp.i != sp.j) {
      accum_bar_h_t1_rev(sp.j, sp.fit.active_aux, bar_h_lam_j.data());
      if (need_integral_vjp) {
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, sp.j, sp.fit.active_aux, bar_h_lam_j.data(),
                               *cot_out, flops_acc);
      }
    }

    // (4.4a) Reverse PP ladder & dress_bvv & b_vv_pno0!
    std::vector<double> bar_bt_vv;
#if GENERATIVEQC_HAS_CUDA
    if (options.use_cuda && st.cuda_ctx != nullptr) {
      accum_bar_t2_self(pid, cuda_bar_t2_pp[pid].data());
      bar_bt_vv = std::move(cuda_bar_bt_vv[pid]);
    } else
#endif
    {
      std::vector<double> t2_self;
      build_self_weighted_t2_local(sp, options, t2_self);
      const std::size_t req_ppv =
          sparse_aot::sparse_cc_pair_pp_ladder_vjp_arena_elements(mp, 1, r, 1);
      ensure_arena(aot_arena, req_ppv);
      const auto ppv = sparse_aot::run_sparse_cc_pair_pp_ladder_vjp_cpu(
          mp, 1, r, 1,
          sparse_aot::sparse_cc_pair_pp_ladder_vjp_Inputs{.bar_r_pp = bar_r2_in[pid].data(),
                                                          .bt_vv = c.bt_vv_p[pid].data(),
                                                          .t2 = t2_self.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      flops_acc += sparse_aot::sparse_cc_pair_pp_ladder_vjp_contraction_work(mp, 1, r, 1);
      accum_bar_t2_self(pid, ppv.bar_t2);
      bar_bt_vv.assign(ppv.bar_bt_vv, ppv.bar_bt_vv + mp * r * r);
    }

    std::vector<double> bar_b_vv0(mp * r * r, 0.0);
    if (!c.dress_act_k[pid].empty()) {
      const auto& act_k = c.dress_act_k[pid];
      const std::size_t nk = act_k.size();
      std::vector<double> t1_act(nk * r, 0.0);
      if (need_integral_vjp) {
        for (std::size_t idx = 0; idx < nk; ++idx) {
          std::copy_n(t1_q.data() + act_k[idx] * r, r, t1_act.data() + idx * r);
        }
      } else {
        const auto& ao_sp = ctx.ao_s_pno[pid];
        const std::size_t d_sp = ao_sp.size();
        if (d_sp > 0) {
          std::vector<double> t1_ao_sub(nk * d_sp, 0.0), sp_sub(d_sp * r, 0.0);
          for (std::size_t idx = 0; idx < nk; ++idx) {
            const double* t1r = c.t1_ao.data() + act_k[idx] * nbf;
            for (std::size_t u = 0; u < d_sp; ++u) t1_ao_sub[idx * d_sp + u] = t1r[ao_sp[u]];
          }
          for (std::size_t u = 0; u < d_sp; ++u) {
            std::copy_n(ctx.s_c_pno[pid].data() + ao_sp[u] * r, r, sp_sub.data() + u * r);
          }
          tensor::cpu_gemm('N', 'N', nk, r, d_sp, t1_ao_sub.data(), sp_sub.data(), t1_act.data(),
                           1.0, 0.0, plan);
          flops_acc += 2 * nk * r * d_sp;
        }
      }
      const std::size_t req_drv =
          sparse_aot::sparse_cc_pair_dress_bvv_vjp_arena_elements(mp, nk, r, 1);
      ensure_arena(aot_arena, req_drv);
      const auto drv = sparse_aot::run_sparse_cc_pair_dress_bvv_vjp_cpu(
          mp, nk, r, 1,
          sparse_aot::sparse_cc_pair_dress_bvv_vjp_Inputs{.b_ov_q = c.b_ov_loc_kq[pid].data(),
                                                          .bar_bt_vv = bar_bt_vv.data(),
                                                          .t1_q = t1_act.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      flops_acc += sparse_aot::sparse_cc_pair_dress_bvv_vjp_contraction_work(mp, nk, r, 1);
      std::copy_n(drv.bar_b_vv0, mp * r * r, bar_b_vv0.data());

      std::vector<double> bar_t1_act(drv.bar_t1_q, drv.bar_t1_q + nk * r);
      accum_bar_t1_q_to_ao_s(pid, act_k, bar_t1_act.data());
      if (need_integral_vjp) {
        std::vector<double> t1_sub(nk * n_vir, 0.0);
        for (std::size_t idx = 0; idx < nk; ++idx) {
          std::copy_n(t1.data() + act_k[idx] * n_vir, n_vir, t1_sub.data() + idx * n_vir);
        }
        tensor::cpu_gemm('T', 'N', n_vir, r, nk, t1_sub.data(), bar_t1_act.data(),
                         pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
        std::vector<double> bar_bov_kq(drv.bar_b_ov_q, drv.bar_b_ov_q + mp * nk * r);
        std::vector<double> eov_raw(mp * nk * r, 0.0), h_ko, eov_k(mp * r, 0.0);
        for (std::size_t idx = 0; idx < nk; ++idx) {
          const auto& ao_hk = ctx.ao_h_orb[act_k[idx]];
          const std::size_t d_hk = ao_hk.size();
          if (d_hk == 0) continue;
          gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, act_k[idx], sp.fit.active_aux,
                            ao_hk, h_ko, flops_acc);
          std::vector<double> c_sub(d_hk * r, 0.0);
          for (std::size_t u = 0; u < d_hk; ++u) {
            std::copy_n(ctx.c_pno_ao[pid].data() + ao_hk[u] * r, r, c_sub.data() + u * r);
          }
          tensor::cpu_gemm('N', 'N', mp, r, d_hk, h_ko.data(), c_sub.data(), eov_k.data(), 1.0, 0.0,
                           plan);
          for (std::size_t q = 0; q < mp; ++q) {
            std::copy_n(eov_k.data() + q * r, r, eov_raw.data() + (q * nk + idx) * r);
          }
        }
        tensor::cpu_gemm('N', 'T', mp, mp, nk * r, bar_bov_kq.data(), eov_raw.data(),
                         def_cot.bar_l_fit_pair[pid].data(), 1.0, 1.0, plan);
        def_cot.pair_fit_touched[pid] = 1;
        std::vector<double> bar_eov_raw(mp * nk * r, 0.0);
        tensor::cpu_gemm('T', 'N', mp, nk * r, mp, lp, bar_bov_kq.data(), bar_eov_raw.data(), 1.0,
                         0.0, plan);
        std::vector<double> bar_eov_k(mp * r, 0.0);
        for (std::size_t idx = 0; idx < nk; ++idx) {
          const auto& ao_hk = ctx.ao_h_orb[act_k[idx]];
          const std::size_t d_hk = ao_hk.size();
          if (d_hk == 0) continue;
          for (std::size_t q = 0; q < mp; ++q) {
            std::copy_n(bar_eov_raw.data() + (q * nk + idx) * r, r, bar_eov_k.data() + q * r);
          }
          gather_h_orb_cols(ref, ctx, orb_half_ao, orb_aux_slot, act_k[idx], sp.fit.active_aux,
                            ao_hk, h_ko, flops_acc);
          std::vector<double> bc_sub(d_hk * r, 0.0);
          tensor::cpu_gemm('T', 'N', d_hk, r, mp, h_ko.data(), bar_eov_k.data(), bc_sub.data(), 1.0,
                           0.0, plan);
          for (std::size_t u = 0; u < d_hk; ++u) {
            double* dst = bar_c_pno_ao[pid].data() + ao_hk[u] * r;
            const double* src = bc_sub.data() + u * r;
            for (std::size_t a = 0; a < r; ++a) dst[a] += src[a];
          }
          const auto& ao_p = ctx.ao_pno[pid];
          const std::size_t dp = ao_p.size();
          if (dp > 0) {
            std::vector<double> c_p(dp * r, 0.0), bar_h_p(mp * dp, 0.0);
            for (std::size_t u = 0; u < dp; ++u) {
              std::copy_n(ctx.c_pno_ao[pid].data() + ao_p[u] * r, r, c_p.data() + u * r);
            }
            tensor::cpu_gemm('N', 'T', mp, dp, r, bar_eov_k.data(), c_p.data(), bar_h_p.data(), 1.0,
                             0.0, plan);
            def_cot.add_bar_h_cols(ref, ctx, orb_aux_slot, act_k[idx], sp.fit.active_aux, ao_p,
                                   bar_h_p.data(), *cot_out, flops_acc);
          }
        }
      }
    } else {
      bar_b_vv0 = bar_bt_vv;
      if (!c.t1_nonzero && !ctx.pair_bov_occ[pid].empty()) {
        // Exact Jacobian d(bt_vv)/d(t1) at t1 == 0 on compact O(1) pair_bov_occ[pid]!
        const auto& bov_occ = ctx.pair_bov_occ[pid];
        const std::size_t nb = bov_occ.size();
        std::vector<double> b_ov_loc(mp * nb * r, 0.0);
        for (std::size_t idx = 0; idx < nb; ++idx) {
          const double* src_b = ctx.b_ov_dress[pid].data() + idx * mp * r;
          for (std::size_t q = 0; q < mp; ++q) {
            std::copy_n(src_b + q * r, r, b_ov_loc.data() + (q * nb + idx) * r);
          }
        }
        std::vector<double> zero_t1(nb * r, 0.0);
        const std::size_t req_drv =
            sparse_aot::sparse_cc_pair_dress_bvv_vjp_arena_elements(mp, nb, r, 1);
        ensure_arena(aot_arena, req_drv);
        const auto drv = sparse_aot::run_sparse_cc_pair_dress_bvv_vjp_cpu(
            mp, nb, r, 1,
            sparse_aot::sparse_cc_pair_dress_bvv_vjp_Inputs{
                .b_ov_q = b_ov_loc.data(), .bar_bt_vv = bar_bt_vv.data(), .t1_q = zero_t1.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        accum_bar_t1_q_to_ao_s(pid, bov_occ, drv.bar_t1_q);
      }
    }

    // Pull back bar_b_vv0 [mp, r, r] via fast sparse AO-overlap contraction when need_integral_vjp!
    if (need_integral_vjp) {
      const auto& ao_p = ctx.ao_pno[pid];
      const std::size_t m_r = mp * r;
      // Recompute tmp_half[mu, q * r + b] = sum_{nu in ovlp(mu)} (mu nu | A_p[q]) * c_pno[nu, b]
      // for mu in ao_u = union_{nu in ao_p} ovlp(nu) U ao_p!
      std::vector<unsigned char> is_ao_p(nbf, 0), mark_u(nbf, 0);
      for (std::size_t nu : ao_p) {
        is_ao_p[nu] = 1;
        mark_u[nu] = 1;
        for (std::size_t mu : ctx.ao_ovlp_nbrs[nu]) mark_u[mu] = 1;
      }
      std::vector<std::size_t> ao_u;
      ao_u.reserve(nbf);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (mark_u[mu]) ao_u.push_back(mu);
      }
      const std::size_t m_u = ao_u.size();
      if (m_u > 0 && !ao_p.empty()) {
        std::vector<double> tmp_half(m_u * m_r, 0.0);
        std::vector<std::size_t> active_nbrs;
        std::vector<double> g_mat, cp_mat;
        for (std::size_t u = 0; u < m_u; ++u) {
          const std::size_t mu = ao_u[u];
          active_nbrs.clear();
          for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
            if (is_ao_p[nu]) active_nbrs.push_back(nu);
          }
          const std::size_t deg = active_nbrs.size();
          if (deg == 0) continue;
          g_mat.resize(deg * mp);
          cp_mat.resize(deg * r);
          const std::size_t row_off = mu * nbf;
          for (std::size_t d = 0; d < deg; ++d) {
            const std::size_t nu = active_nbrs[d];
            const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
            double* gd = g_mat.data() + d * mp;
            for (std::size_t q = 0; q < mp; ++q) gd[q] = src[sp.fit.active_aux[q]];
            std::copy_n(ctx.c_pno_ao[pid].data() + nu * r, r, cp_mat.data() + d * r);
          }
          tensor::cpu_gemm('T', 'N', mp, r, deg, g_mat.data(), cp_mat.data(),
                           tmp_half.data() + u * m_r, 1.0, 0.0, plan);
          flops_acc += 2 * deg * mp * r;
        }
        std::vector<double> c_u(m_u * r, 0.0);
        for (std::size_t u = 0; u < m_u; ++u) {
          std::copy_n(ctx.c_pno_ao[pid].data() + ao_u[u] * r, r, c_u.data() + u * r);
        }
        std::vector<double> e3_r_qr(r * m_r, 0.0), e3_vv(mp * r * r, 0.0);
        tensor::cpu_gemm('T', 'N', r, m_r, m_u, c_u.data(), tmp_half.data(), e3_r_qr.data(), 1.0,
                         0.0, plan);
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t q = 0; q < mp; ++q) {
            std::copy_n(e3_r_qr.data() + a * m_r + q * r, r, e3_vv.data() + (q * r + a) * r);
          }
        }
        tensor::cpu_gemm('N', 'T', mp, mp, r * r, bar_b_vv0.data(), e3_vv.data(),
                         def_cot.bar_l_fit_pair[pid].data(), 1.0, 1.0, plan);
        def_cot.pair_fit_touched[pid] = 1;
        std::vector<double> bar_e3(mp * r * r, 0.0), bar_e3_r_qr(r * m_r, 0.0);
        tensor::cpu_gemm('T', 'N', mp, r * r, mp, lp, bar_b_vv0.data(), bar_e3.data(), 1.0, 0.0,
                         plan);
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t q = 0; q < mp; ++q) {
            std::copy_n(bar_e3.data() + (q * r + a) * r, r, bar_e3_r_qr.data() + a * m_r + q * r);
          }
        }
        std::vector<double> bar_c_u(m_u * r, 0.0), z_half(m_u * m_r, 0.0);
        tensor::cpu_gemm('N', 'T', m_u, r, m_r, tmp_half.data(), bar_e3_r_qr.data(), bar_c_u.data(),
                         1.0, 0.0, plan);
        for (std::size_t u = 0; u < m_u; ++u) {
          double* dst = bar_c_pno_ao[pid].data() + ao_u[u] * r;
          const double* src = bar_c_u.data() + u * r;
          for (std::size_t a = 0; a < r; ++a) dst[a] += src[a];
        }
        tensor::cpu_gemm('N', 'N', m_u, m_r, r, c_u.data(), bar_e3_r_qr.data(), z_half.data(), 1.0,
                         0.0, plan);
        std::vector<double> bar_ct_sub, bar_3c_sub;
        for (std::size_t u = 0; u < m_u; ++u) {
          const std::size_t mu = ao_u[u];
          const auto& nbrs = ctx.ao_ovlp_nbrs[mu];
          const std::size_t deg = nbrs.size();
          if (deg == 0) continue;
          const double* z_u = z_half.data() + u * m_r;
          g_mat.resize(deg * mp);
          cp_mat.resize(deg * r);
          const std::size_t row_off = mu * nbf;
          for (std::size_t d = 0; d < deg; ++d) {
            const std::size_t nu = nbrs[d];
            const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
            double* gd = g_mat.data() + d * mp;
            for (std::size_t q = 0; q < mp; ++q) gd[q] = src[sp.fit.active_aux[q]];
            std::copy_n(ctx.c_pno_ao[pid].data() + nu * r, r, cp_mat.data() + d * r);
          }
          bar_ct_sub.assign(deg * r, 0.0);
          tensor::cpu_gemm('N', 'N', deg, r, mp, g_mat.data(), z_u, bar_ct_sub.data(), 1.0, 0.0,
                           plan);
          for (std::size_t d = 0; d < deg; ++d) {
            double* dst = bar_c_pno_ao[pid].data() + nbrs[d] * r;
            const double* src = bar_ct_sub.data() + d * r;
            for (std::size_t b = 0; b < r; ++b) dst[b] += src[b];
          }
          bar_3c_sub.assign(deg * mp, 0.0);
          tensor::cpu_gemm('N', 'T', deg, mp, r, cp_mat.data(), z_u, bar_3c_sub.data(), 1.0, 0.0,
                           plan);
          for (std::size_t d = 0; d < deg; ++d) {
            double* dst3 = cot_out->bar_3c_ao_extra.data() + (row_off + nbrs[d]) * naux;
            const double* src3 = bar_3c_sub.data() + d * mp;
            for (std::size_t q = 0; q < mp; ++q) dst3[sp.fit.active_aux[q]] += src3[q];
          }
          flops_acc += 4 * deg * mp * r;
        }
      }
    }
  }

  // Flush accumulated per-orbital bar_h_t1_orb[o] ONCE per orbital o (14x fewer calls!).
  for (std::size_t o = 0; o < n_occ; ++o) {
    if (ctx.aux_union_k[o].empty()) continue;
    pullback_h_t1_sparse(ref, ctx, ctx.aux_union_k[o], c.t1_ao.data() + o * nbf,
                         bar_h_t1_orb[o].data(), need_integral_vjp, c.t1_nonzero,
                         bar_t1_ao.data() + o * nbf, cot_out, flops_acc);
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.3: xa_q, xb_q, f_oo, -df_oo^T * t1, R1, df_oo, F_vv_pairs!
  // --------------------------------------------------------------------------------------------
  // Reverse xa_q[pid], xb_q[pid] -> bar_e_x_pair_ij/ji, bar_s_pq, bar_l_fit_pair!
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t rp = sp.r_pno;
    const std::size_t mp = sp.fit.active_aux.size();
    if (rp == 0 || mp == 0) continue;
    const double* lp = fit_l_ptr(sp.fit, ref);
    auto pull_x_occ = [&](std::size_t occ_o, const std::vector<double>& bar_x) {
      std::vector<double> bar_e_xp(mp * rp, 0.0);
      tensor::cpu_gemm('T', 'N', mp, rp, mp, lp, bar_x.data(), bar_e_xp.data(), 1.0, 0.0, plan);
      std::vector<double> e_xp(need_integral_vjp ? (mp * rp) : 0, 0.0);
      for (std::size_t l : (*st.cc_neighbors)[occ_o]) {
        const std::size_t qid = (*st.cc_pair_lookup)[occ_o * n_occ + l];
        if (qid == kInvalidPair) continue;
        const bool use_ij = (occ_o <= l);
        const auto& full_blk = use_ij ? c.e_x_pair_ij[qid] : c.e_x_pair_ji[qid];
        if (full_blk.empty()) continue;
        auto& bar_full = use_ij ? bar_e_x_pair_ij[qid] : bar_e_x_pair_ji[qid];
        const std::size_t rq = pairs[qid].r_pno;
        const auto s_qp = compute_pno_overlap(qid, pid);
        std::vector<double> bar_sub(mp * rq, 0.0);
        tensor::cpu_gemm('N', 'T', mp, rq, rp, bar_e_xp.data(), s_qp.data(), bar_sub.data(), 1.0,
                         0.0, plan);
        for (std::size_t q = 0; q < mp; ++q) {
          const std::size_t pos = ctx.aux_pos_k[occ_o][sp.fit.active_aux[q]];
          double* dst = bar_full.data() + pos * rq;
          const double* src = bar_sub.data() + q * rq;
          for (std::size_t a = 0; a < rq; ++a) dst[a] += src[a];
        }
        if (need_integral_vjp) {
          std::vector<double> sub_blk(mp * rq, 0.0);
          for (std::size_t q = 0; q < mp; ++q) {
            const std::size_t pos = ctx.aux_pos_k[occ_o][sp.fit.active_aux[q]];
            std::copy_n(full_blk.data() + pos * rq, rq, sub_blk.data() + q * rq);
          }
          tensor::cpu_gemm('N', 'N', mp, rp, rq, sub_blk.data(), s_qp.data(), e_xp.data(), 1.0, 1.0,
                           plan);
          std::vector<double> bar_s(rq * rp, 0.0);
          tensor::cpu_gemm('T', 'N', rq, rp, mp, sub_blk.data(), bar_e_xp.data(), bar_s.data(), 1.0,
                           0.0, plan);
          accum_bar_s_pq(qid, pid, bar_s.data());
        }
      }
      if (need_integral_vjp) {
        tensor::cpu_gemm('N', 'T', mp, mp, rp, bar_x.data(), e_xp.data(),
                         def_cot.bar_l_fit_pair[pid].data(), 1.0, 1.0, plan);
        def_cot.pair_fit_touched[pid] = 1;
      }
    };
    if (sp.i == sp.j) {
      std::vector<double> bar_both(mp * rp, 0.0);
      for (std::size_t u = 0; u < mp * rp; ++u) bar_both[u] = bar_xa_q[pid][u] + bar_xb_q[pid][u];
      pull_x_occ(sp.i, bar_both);
    } else {
      pull_x_occ(sp.i, bar_xa_q[pid]);
      pull_x_occ(sp.j, bar_xb_q[pid]);
    }
  }

  // Reverse f_oo = f_t[oo] + df_oo.
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double bf = bar_f_oo[k * n_occ + i];
      bar_f_t[k * n_mo + i] += bf;
      bar_df_oo[k * n_occ + i] += bf;
    }
  }
  // Reverse r1 -= df_oo^T * t1 (ALWAYS compute bar_t1 -= df_oo * bar_r1 even at t1 == 0!).
  tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, c.df_oo.data(), bar_r1_in.data(),
                   bar_t1_out.data(), -1.0, 1.0, plan);
  if (c.t1_nonzero) {
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, t1.data(), bar_r1_in.data(), bar_df_oo.data(),
                     -1.0, 1.0, plan);
  }

  // Precompute bar_r1_ao = bar_r1_in * C_vir^T ONCE for O(N) Step 4.3(2) & 4.3(1) when
  // !need_integral_vjp!
  std::vector<double> bar_r1_ao;
  if (!need_integral_vjp) {
    bar_r1_ao.assign(n_occ * nbf, 0.0);
    tensor::cpu_gemm('N', 'T', n_occ, nbf, n_vir, bar_r1_in.data(), c_vir.data(), bar_r1_ao.data(),
                     1.0, 0.0, plan);
    flops_acc += 2 * n_occ * nbf * n_vir;
  }

  // Reverse per-orbital k X_k reductions (F_vv_pairs, R1[i,:], R1[k,:], df_oo[:,k])!
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& ofit = ctx.orb_fit[k];
    const std::size_t mk = ofit.active_aux.size();
    if (mk == 0) continue;
    const double* lk = fit_l_ptr(ofit, ref);

    std::vector<std::pair<std::size_t, bool>> k_terms;
    for (std::size_t l : (*st.cc_neighbors)[k]) {
      const std::size_t qid = (*st.cc_pair_lookup)[k * n_occ + l];
      if (qid == kInvalidPair) continue;
      const bool use_ij = (k <= l);
      const auto& blk = use_ij ? c.e_x_pair_ij[qid] : c.e_x_pair_ji[qid];
      if (!blk.empty()) k_terms.emplace_back(qid, use_ij);
    }
    if (k_terms.empty()) continue;

    std::vector<std::vector<double>> ex_k_terms(k_terms.size());
    std::vector<std::vector<double>> bar_ex_k_terms(k_terms.size());
    for (std::size_t t = 0; t < k_terms.size(); ++t) {
      const std::size_t qid = k_terms[t].first;
      const bool use_ij = k_terms[t].second;
      const auto& full_blk = use_ij ? c.e_x_pair_ij[qid] : c.e_x_pair_ji[qid];
      const std::size_t rq = pairs[qid].r_pno;
      ex_k_terms[t].assign(mk * rq, 0.0);
      bar_ex_k_terms[t].assign(mk * rq, 0.0);
      for (std::size_t q = 0; q < mk; ++q) {
        const std::size_t pos = ctx.aux_pos_k[k][ofit.active_aux[q]];
        std::copy_n(full_blk.data() + pos * rq, rq, ex_k_terms[t].data() + q * rq);
      }
    }

    std::vector<double> h_k_full;
    if (need_integral_vjp) {
      gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, k, ofit.active_aux, h_k_full,
                        flops_acc);
    }

    // 3) Reverse F_vv_pairs[pid] -= x_kp^T * b_kp!
    std::vector<unsigned char> touched_p(n_pairs, 0);
    std::vector<std::size_t> ov_pids;
    for (const auto& [qid, use_ij] : k_terms) {
      (void)use_ij;
      for (std::size_t pid : (*st.overlapping_pairs)[qid]) {
        if (pairs[pid].r_pno > 0 && !touched_p[pid]) {
          touched_p[pid] = 1;
          ov_pids.push_back(pid);
        }
      }
    }
    if (!need_integral_vjp) {
      // Fast batched BLAS-3 O(N) Lambda VJP using static fvv_g_ov_kp & fvv_s_all[k] [r_sum_k,
      // r_tot]!
      const std::size_t r_tot = ctx.fvv_k_rtot[k];
      const std::size_t r_sum = ctx.fvv_k_rsum[k];
      if (r_tot > 0 && r_sum > 0) {
        const auto& fvv_pids = ctx.fvv_k_pids[k];
        const auto& fvv_offs = ctx.fvv_k_offs[k];
        const auto& fvv_gov = ctx.fvv_g_ov_kp[k];
        std::vector<double> z_all(mk * r_tot, 0.0), z_p;
        for (std::size_t idx = 0; idx < fvv_pids.size(); ++idx) {
          const std::size_t pid = fvv_pids[idx];
          const std::size_t rp = pairs[pid].r_pno;
          const std::size_t off = fvv_offs[idx];
          z_p.assign(mk * rp, 0.0);
          tensor::cpu_gemm('N', 'T', mk, rp, rp, fvv_gov[idx].data(), bar_f_vv_pairs[pid].data(),
                           z_p.data(), -1.0, 0.0, plan);
          for (std::size_t q = 0; q < mk; ++q) {
            std::copy_n(z_p.data() + q * rp, rp, z_all.data() + q * r_tot + off);
          }
          flops_acc += 2 * mk * rp * rp;
        }
        std::vector<double> bar_ex_pack(mk * r_sum, 0.0);
        tensor::cpu_gemm('N', 'T', mk, r_sum, r_tot, z_all.data(), ctx.fvv_s_all[k].data(),
                         bar_ex_pack.data(), 1.0, 0.0, plan);
        flops_acc += 2 * mk * r_sum * r_tot;
        for (std::size_t qi = 0; qi < ctx.fvv_k_qids[k].size(); ++qi) {
          const std::size_t qid = ctx.fvv_k_qids[k][qi];
          const std::size_t rq = pairs[qid].r_pno;
          const std::size_t qoff = ctx.fvv_k_qoffs[k][qi];
          for (std::size_t t = 0; t < k_terms.size(); ++t) {
            if (k_terms[t].first == qid) {
              for (std::size_t q = 0; q < mk; ++q) {
                const double* src = bar_ex_pack.data() + q * r_sum + qoff;
                double* dst = bar_ex_k_terms[t].data() + q * rq;
                for (std::size_t a = 0; a < rq; ++a) dst[a] += src[a];
              }
              break;
            }
          }
        }
      }
    } else {
      for (std::size_t pid : ov_pids) {
        const std::size_t rp = pairs[pid].r_pno;
        std::vector<double> e_x_kp(mk * rp, 0.0);
        for (std::size_t t = 0; t < k_terms.size(); ++t) {
          const std::size_t qid = k_terms[t].first;
          const std::size_t rq = pairs[qid].r_pno;
          const auto s_qp = compute_pno_overlap(qid, pid);
          tensor::cpu_gemm('N', 'N', mk, rp, rq, ex_k_terms[t].data(), s_qp.data(), e_x_kp.data(),
                           1.0, 1.0, plan);
        }
        std::vector<double> x_kp(mk * rp, 0.0), e_ov_kp(mk * rp, 0.0), b_kp(mk * rp, 0.0);
        tensor::cpu_gemm('N', 'N', mk, rp, mk, lk, e_x_kp.data(), x_kp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', mk, rp, nbf, h_k_full.data(), ctx.c_pno_ao[pid].data(),
                         e_ov_kp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', mk, rp, mk, lk, e_ov_kp.data(), b_kp.data(), 1.0, 0.0, plan);

        std::vector<double> bar_x_kp(mk * rp, 0.0), bar_b_kp(mk * rp, 0.0);
        tensor::cpu_gemm('N', 'T', mk, rp, rp, b_kp.data(), bar_f_vv_pairs[pid].data(),
                         bar_x_kp.data(), -1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', mk, rp, rp, x_kp.data(), bar_f_vv_pairs[pid].data(),
                         bar_b_kp.data(), -1.0, 0.0, plan);

        std::vector<double> bar_e_x_kp(mk * rp, 0.0);
        tensor::cpu_gemm('T', 'N', mk, rp, mk, lk, bar_x_kp.data(), bar_e_x_kp.data(), 1.0, 0.0,
                         plan);
        for (std::size_t t = 0; t < k_terms.size(); ++t) {
          const std::size_t qid = k_terms[t].first;
          const std::size_t rq = pairs[qid].r_pno;
          const auto s_qp = compute_pno_overlap(qid, pid);
          tensor::cpu_gemm('N', 'T', mk, rq, rp, bar_e_x_kp.data(), s_qp.data(),
                           bar_ex_k_terms[t].data(), 1.0, 1.0, plan);
          std::vector<double> bar_s(rq * rp, 0.0);
          tensor::cpu_gemm('T', 'N', rq, rp, mk, ex_k_terms[t].data(), bar_e_x_kp.data(),
                           bar_s.data(), 1.0, 0.0, plan);
          accum_bar_s_pq(qid, pid, bar_s.data());
        }
        tensor::cpu_gemm('N', 'T', mk, mk, rp, bar_x_kp.data(), e_x_kp.data(),
                         def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', mk, mk, rp, bar_b_kp.data(), e_ov_kp.data(),
                         def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
        def_cot.orb_fit_touched[k] = 1;
        std::vector<double> bar_e_ov_kp(mk * rp, 0.0);
        tensor::cpu_gemm('T', 'N', mk, rp, mk, lk, bar_b_kp.data(), bar_e_ov_kp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('T', 'N', nbf, rp, mk, h_k_full.data(), bar_e_ov_kp.data(),
                         bar_c_pno_ao[pid].data(), 1.0, 1.0, plan);
        std::vector<double> bar_h(mk * nbf, 0.0);
        tensor::cpu_gemm('N', 'T', mk, nbf, rp, bar_e_ov_kp.data(), ctx.c_pno_ao[pid].data(),
                         bar_h.data(), 1.0, 0.0, plan);
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, k, ofit.active_aux, bar_h.data(), *cot_out,
                               flops_acc);
      }
    }

    // 2) Reverse R1[i, a] -= (g_doo^T * ex_k_terms[t]) * Q_pno^T!
    if (!need_integral_vjp) {
      // Exact O(N) fast Lambda VJP using static g_h_k_sub[k] & bar_r1_ao * s_c_pno[qid]!
      const auto& ao_hk = ctx.ao_h_orb[k];
      const std::size_t d_hk = ao_hk.size();
      std::vector<double> g_doo(mk * n_occ, 0.0);
      if (d_hk > 0) {
        std::vector<double> lam_sub(n_occ * d_hk, 0.0);
        for (std::size_t o = 0; o < n_occ; ++o) {
          const double* lr = c.lam_p_ao.data() + o * nbf;
          for (std::size_t u = 0; u < d_hk; ++u) lam_sub[o * d_hk + u] = lr[ao_hk[u]];
        }
        tensor::cpu_gemm('N', 'T', mk, n_occ, d_hk, ctx.g_h_k_sub[k].data(), lam_sub.data(),
                         g_doo.data(), 1.0, 0.0, plan);
        flops_acc += 2 * mk * n_occ * d_hk;
      }
      std::vector<double> bar_g_doo(mk * n_occ, 0.0);
      for (std::size_t t = 0; t < k_terms.size(); ++t) {
        const std::size_t qid = k_terms[t].first;
        const std::size_t rq = pairs[qid].r_pno;
        const auto& ao_sp = ctx.ao_s_pno[qid];
        const std::size_t d_sp = ao_sp.size();
        if (d_sp == 0) continue;
        std::vector<double> br1_sub(n_occ * d_sp, 0.0), sp_sub(d_sp * rq, 0.0);
        for (std::size_t o = 0; o < n_occ; ++o) {
          const double* br = bar_r1_ao.data() + o * nbf;
          for (std::size_t u = 0; u < d_sp; ++u) br1_sub[o * d_sp + u] = br[ao_sp[u]];
        }
        for (std::size_t u = 0; u < d_sp; ++u) {
          std::copy_n(ctx.s_c_pno[qid].data() + ao_sp[u] * rq, rq, sp_sub.data() + u * rq);
        }
        std::vector<double> bar_r1_proj(n_occ * rq, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, rq, d_sp, br1_sub.data(), sp_sub.data(),
                         bar_r1_proj.data(), -1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', mk, n_occ, rq, ex_k_terms[t].data(), bar_r1_proj.data(),
                         bar_g_doo.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', mk, rq, n_occ, g_doo.data(), bar_r1_proj.data(),
                         bar_ex_k_terms[t].data(), 1.0, 1.0, plan);
        flops_acc += 2 * n_occ * rq * (d_sp + 2 * mk);
      }
      if (d_hk > 0) {
        std::vector<double> bar_lam_sub(n_occ * d_hk, 0.0);
        tensor::cpu_gemm('T', 'N', n_occ, d_hk, mk, bar_g_doo.data(), ctx.g_h_k_sub[k].data(),
                         bar_lam_sub.data(), 1.0, 0.0, plan);
        for (std::size_t o = 0; o < n_occ; ++o) {
          double* dst = bar_t1_ao.data() + o * nbf;
          const double* src = bar_lam_sub.data() + o * d_hk;
          for (std::size_t u = 0; u < d_hk; ++u) dst[ao_hk[u]] += src[u];
        }
        flops_acc += 2 * n_occ * d_hk * mk;
      }
    } else {
      std::vector<double> e_doo(mk * n_occ, 0.0), b_doo(mk * n_occ, 0.0), g_doo(mk * n_occ, 0.0);
      tensor::cpu_gemm('N', 'T', mk, n_occ, nbf, h_k_full.data(), c.lam_p_ao.data(), e_doo.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', mk, n_occ, mk, lk, e_doo.data(), b_doo.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', mk, n_occ, mk, lk, b_doo.data(), g_doo.data(), 1.0, 0.0, plan);
      std::vector<double> bar_g_doo(mk * n_occ, 0.0);
      for (std::size_t t = 0; t < k_terms.size(); ++t) {
        const std::size_t qid = k_terms[t].first;
        const std::size_t rq = pairs[qid].r_pno;
        std::vector<double> bar_r1_proj(n_occ * rq, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, rq, n_vir, bar_r1_in.data(), pairs[qid].q_pno.data(),
                         bar_r1_proj.data(), -1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', mk, n_occ, rq, ex_k_terms[t].data(), bar_r1_proj.data(),
                         bar_g_doo.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', mk, rq, n_occ, g_doo.data(), bar_r1_proj.data(),
                         bar_ex_k_terms[t].data(), 1.0, 1.0, plan);
        std::vector<double> r1_proj(n_occ * rq, 0.0);
        tensor::cpu_gemm('T', 'N', n_occ, rq, mk, g_doo.data(), ex_k_terms[t].data(),
                         r1_proj.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, rq, n_occ, bar_r1_in.data(), r1_proj.data(),
                         pno_adj_out->bar_q_pno[qid].data(), -1.0, 1.0, plan);
      }
      std::vector<double> bar_b_doo(mk * n_occ, 0.0), bar_e_doo(mk * n_occ, 0.0);
      tensor::cpu_gemm('N', 'N', mk, n_occ, mk, lk, bar_g_doo.data(), bar_b_doo.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', mk, n_occ, mk, lk, bar_b_doo.data(), bar_e_doo.data(), 1.0, 0.0,
                       plan);
      std::vector<double> bar_lam_p(n_occ * nbf, 0.0);
      tensor::cpu_gemm('T', 'N', n_occ, nbf, mk, bar_e_doo.data(), h_k_full.data(),
                       bar_lam_p.data(), 1.0, 0.0, plan);
      for (std::size_t o = 0; o < n_occ; ++o) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          bar_t1_ao[o * nbf + mu] += bar_lam_p[o * nbf + mu];
          cot_out->bar_l_occ[mu * n_occ + o] += bar_lam_p[o * nbf + mu];
        }
      }
      tensor::cpu_gemm('N', 'T', mk, mk, n_occ, b_doo.data(), bar_g_doo.data(),
                       def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'T', mk, mk, n_occ, bar_b_doo.data(), e_doo.data(),
                       def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
      def_cot.orb_fit_touched[k] = 1;
      std::vector<double> bar_h(mk * nbf, 0.0);
      tensor::cpu_gemm('N', 'N', mk, nbf, n_occ, bar_e_doo.data(), c.lam_p_ao.data(), bar_h.data(),
                       1.0, 0.0, plan);
      def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, k, ofit.active_aux, bar_h.data(), *cot_out,
                             flops_acc);
    }

    // 1) Reverse R1[k, :] += C_vir^T * v_ao_k and df_oo[:, k] += L_occ^T * v_ao_k!
    {
      const std::vector<std::size_t>& ao_k = need_integral_vjp ? all_aos_vec : ctx.ao_k_cc[k];
      const std::size_t m_ao_k = ao_k.size();
      if (m_ao_k > 0) {
        std::vector<double> bar_v_ao_k(nbf, 0.0);
        if (!need_integral_vjp) {
          std::copy_n(bar_r1_ao.data() + k * nbf, nbf, bar_v_ao_k.data());
        } else {
          tensor::cpu_gemv('N', nbf, n_vir, c_vir.data(), bar_r1_in.data() + k * n_vir,
                           bar_v_ao_k.data(), 1.0, 0.0, plan);
        }
        std::vector<double> bdf_col(n_occ, 0.0);
        for (std::size_t m = 0; m < n_occ; ++m) bdf_col[m] = bar_df_oo[m * n_occ + k];
        tensor::cpu_gemv('N', nbf, n_occ, l_occ.data(), bdf_col.data(), bar_v_ao_k.data(), 1.0, 1.0,
                         plan);

        std::vector<double> e_x_k_ao, x_k_ao, g_x_ao, v_ao_k;
        if (need_integral_vjp) {
          e_x_k_ao.assign(mk * m_ao_k, 0.0);
          for (std::size_t t = 0; t < k_terms.size(); ++t) {
            const std::size_t qid = k_terms[t].first;
            const std::size_t rq = pairs[qid].r_pno;
            tensor::cpu_gemm('N', 'T', mk, nbf, rq, ex_k_terms[t].data(), ctx.c_pno_ao[qid].data(),
                             e_x_k_ao.data(), 1.0, 1.0, plan);
          }
          x_k_ao.assign(mk * m_ao_k, 0.0);
          g_x_ao.assign(mk * m_ao_k, 0.0);
          tensor::cpu_gemm('N', 'N', mk, m_ao_k, mk, lk, e_x_k_ao.data(), x_k_ao.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', mk, m_ao_k, mk, lk, x_k_ao.data(), g_x_ao.data(), 1.0, 0.0,
                           plan);
          v_ao_k.assign(nbf, 0.0);
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const std::size_t row_off = mu * nbf;
            for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
              const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
              double acc = 0.0;
              for (std::size_t q = 0; q < mk; ++q)
                acc += g_x_ao[q * nbf + mu] * src[ofit.active_aux[q]];
              v_ao_k[nu] += acc;
            }
          }
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            const double vn = v_ao_k[nu];
            for (std::size_t a = 0; a < n_vir; ++a)
              cot_out->bar_c_vir[nu * n_vir + a] += vn * bar_r1_in[k * n_vir + a];
            for (std::size_t m = 0; m < n_occ; ++m)
              cot_out->bar_l_occ[nu * n_occ + m] += vn * bdf_col[m];
          }
        }

        std::vector<double> bar_g_x_ao(mk * m_ao_k, 0.0);
        for (std::size_t u = 0; u < m_ao_k; ++u) {
          const std::size_t mu = ao_k[u];
          const std::size_t row_off = mu * nbf;
          for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
            const double bv = bar_v_ao_k[nu];
            if (bv == 0.0) continue;
            const std::size_t idx3 = (row_off + nu) * naux;
            const double* src = ref.df.three_center.data() + idx3;
            double* dst3 = need_integral_vjp ? (cot_out->bar_3c_ao_extra.data() + idx3) : nullptr;
            for (std::size_t q = 0; q < mk; ++q) {
              const std::size_t sa = ofit.active_aux[q];
              bar_g_x_ao[q * m_ao_k + u] += src[sa] * bv;
              if (need_integral_vjp) dst3[sa] += g_x_ao[q * m_ao_k + u] * bv;
            }
          }
        }
        std::vector<double> bar_x_k_ao(mk * m_ao_k, 0.0), bar_e_x_k_ao(mk * m_ao_k, 0.0);
        tensor::cpu_gemm('N', 'N', mk, m_ao_k, mk, lk, bar_g_x_ao.data(), bar_x_k_ao.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('T', 'N', mk, m_ao_k, mk, lk, bar_x_k_ao.data(), bar_e_x_k_ao.data(), 1.0,
                         0.0, plan);
        if (need_integral_vjp) {
          tensor::cpu_gemm('N', 'T', mk, mk, m_ao_k, x_k_ao.data(), bar_g_x_ao.data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'T', mk, mk, m_ao_k, bar_x_k_ao.data(), e_x_k_ao.data(),
                           def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
          def_cot.orb_fit_touched[k] = 1;
        }
        for (std::size_t t = 0; t < k_terms.size(); ++t) {
          const std::size_t qid = k_terms[t].first;
          const std::size_t rq = pairs[qid].r_pno;
          if (need_integral_vjp) {
            tensor::cpu_gemm('N', 'N', mk, rq, nbf, bar_e_x_k_ao.data(), ctx.c_pno_ao[qid].data(),
                             bar_ex_k_terms[t].data(), 1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', nbf, rq, mk, bar_e_x_k_ao.data(), ex_k_terms[t].data(),
                             bar_c_pno_ao[qid].data(), 1.0, 1.0, plan);
          } else {
            std::vector<double> c_sub(m_ao_k * rq, 0.0);
            for (std::size_t u = 0; u < m_ao_k; ++u)
              std::copy_n(ctx.c_pno_ao[qid].data() + ao_k[u] * rq, rq, c_sub.data() + u * rq);
            tensor::cpu_gemm('N', 'N', mk, rq, m_ao_k, bar_e_x_k_ao.data(), c_sub.data(),
                             bar_ex_k_terms[t].data(), 1.0, 1.0, plan);
          }
        }
      }
    }

    // Scatter bar_ex_k_terms back into bar_e_x_pair_ij/ji on aux_union_k[k]!
    for (std::size_t t = 0; t < k_terms.size(); ++t) {
      const std::size_t qid = k_terms[t].first;
      const bool use_ij = k_terms[t].second;
      auto& bar_full = use_ij ? bar_e_x_pair_ij[qid] : bar_e_x_pair_ji[qid];
      const std::size_t rq = pairs[qid].r_pno;
      for (std::size_t q = 0; q < mk; ++q) {
        const std::size_t pos = ctx.aux_pos_k[k][ofit.active_aux[q]];
        double* dst = bar_full.data() + pos * rq;
        const double* src = bar_ex_k_terms[t].data() + q * rq;
        for (std::size_t a = 0; a < rq; ++a) dst[a] += src[a];
      }
    }
  }

  // Reverse f_vv_pairs[pid] = Q_p^T * F_t[vv] * Q_p!
  if (!need_integral_vjp) {
    // Exact O(N) AO-lift: sum_p Q_p B_p Q_p^T = (C_vir^T S) (sum_p C_pno B_p C_pno^T) (S C_vir)!
    std::vector<double> bar_fvv_ao(nbf * nbf, 0.0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      const auto& ao_p = ctx.ao_pno[pid];
      const std::size_t d_p = ao_p.size();
      if (r == 0 || d_p == 0) continue;
      std::vector<double> c_sub(d_p * r, 0.0), cb_sub(d_p * r, 0.0), block(d_p * d_p, 0.0);
      for (std::size_t u = 0; u < d_p; ++u) {
        std::copy_n(ctx.c_pno_ao[pid].data() + ao_p[u] * r, r, c_sub.data() + u * r);
      }
      tensor::cpu_gemm('N', 'N', d_p, r, r, c_sub.data(), bar_f_vv_pairs[pid].data(), cb_sub.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', d_p, d_p, r, cb_sub.data(), c_sub.data(), block.data(), 1.0, 0.0,
                       plan);
      for (std::size_t u = 0; u < d_p; ++u) {
        double* dst = bar_fvv_ao.data() + ao_p[u] * nbf;
        const double* src = block.data() + u * d_p;
        for (std::size_t v = 0; v < d_p; ++v) dst[ao_p[v]] += src[v];
      }
      flops_acc += 2 * d_p * r * (r + d_p);
    }
    std::vector<double> s_cvir(nbf * n_vir, 0.0), tmp_fv(nbf * n_vir, 0.0), bar_f_t_vv(vv, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, ref.one_e.overlap.data(), c_vir.data(),
                     s_cvir.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, bar_fvv_ao.data(), s_cvir.data(), tmp_fv.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_vir, n_vir, nbf, s_cvir.data(), tmp_fv.data(), bar_f_t_vv.data(),
                     1.0, 0.0, plan);
    for (std::size_t a = 0; a < n_vir; ++a)
      for (std::size_t b = 0; b < n_vir; ++b)
        bar_f_t[(n_occ + a) * n_mo + (n_occ + b)] += bar_f_t_vv[a * n_vir + b];
  } else {
    std::vector<double> f_t_vv(vv, 0.0), bar_f_t_vv(vv, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a)
      for (std::size_t b = 0; b < n_vir; ++b)
        f_t_vv[a * n_vir + b] = c.f_t[(n_occ + a) * n_mo + (n_occ + b)];
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      std::vector<double> qb(n_vir * r, 0.0);
      tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), bar_f_vv_pairs[pid].data(),
                       qb.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, qb.data(), sp.q_pno.data(), bar_f_t_vv.data(),
                       1.0, 1.0, plan);
      std::vector<double> fq(n_vir * r, 0.0), ftq(n_vir * r, 0.0);
      tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, f_t_vv.data(), sp.q_pno.data(), fq.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, r, r, fq.data(), bar_f_vv_pairs[pid].data(),
                       pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, f_t_vv.data(), sp.q_pno.data(), ftq.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', n_vir, r, r, ftq.data(), bar_f_vv_pairs[pid].data(),
                       pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
    }
    for (std::size_t a = 0; a < n_vir; ++a)
      for (std::size_t b = 0; b < n_vir; ++b)
        bar_f_t[(n_occ + a) * n_mo + (n_occ + b)] += bar_f_t_vv[a * n_vir + b];
  }

  // Reverse R1 += sum_{j, b} F_t[j, b] U2[i, j, a, b] and R1[i, a] = F_t[a, i]!
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight_of(sp, options) <= 0.0) continue;
    std::vector<double> t_c, u_ij(r * r, 0.0), bar_u_ij(r * r, 0.0);
    build_coupled_t2_local(sp, options, t_c);
    for (std::size_t a = 0; a < r; ++a)
      for (std::size_t b = 0; b < r; ++b) u_ij[a * r + b] = 2.0 * t_c[a * r + b] - t_c[b * r + a];
    auto rev_ft_u2 = [&](std::size_t occ_a, std::size_t occ_b, bool trans_u) {
      std::vector<double> f_b(n_vir, 0.0), fq(r, 0.0), ufq(r, 0.0);
      for (std::size_t b = 0; b < n_vir; ++b) f_b[b] = c.f_t[occ_b * n_mo + (n_occ + b)];
      tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), f_b.data(), fq.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv(trans_u ? 'T' : 'N', r, r, u_ij.data(), fq.data(), ufq.data(), 1.0, 0.0,
                       plan);
      const double* br = bar_r1_in.data() + occ_a * n_vir;
      std::vector<double> bar_ufq(r, 0.0), bar_fq(r, 0.0), bar_fb(n_vir, 0.0);
      tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), br, bar_ufq.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv(trans_u ? 'N' : 'T', r, r, u_ij.data(), bar_ufq.data(), bar_fq.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), bar_fq.data(), bar_fb.data(), 1.0, 0.0,
                       plan);
      for (std::size_t b = 0; b < n_vir; ++b) bar_f_t[occ_b * n_mo + (n_occ + b)] += bar_fb[b];
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          bar_u_ij[a * r + b] += trans_u ? (fq[a] * bar_ufq[b]) : (bar_ufq[a] * fq[b]);
        }
      }
      if (need_integral_vjp) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t col = 0; col < r; ++col) {
            pno_adj_out->bar_q_pno[pid][a * r + col] += br[a] * ufq[col] + f_b[a] * bar_fq[col];
          }
        }
      }
    };
    rev_ft_u2(sp.i, sp.j, false);
    if (sp.i != sp.j) rev_ft_u2(sp.j, sp.i, true);
    std::vector<double> bar_tc(r * r, 0.0);
    for (std::size_t a = 0; a < r; ++a)
      for (std::size_t b = 0; b < r; ++b)
        bar_tc[a * r + b] = 2.0 * bar_u_ij[a * r + b] - bar_u_ij[b * r + a];
    accum_bar_tc(pid, bar_tc.data(), false);
  }
  for (std::size_t i = 0; i < n_occ; ++i)
    for (std::size_t a = 0; a < n_vir; ++a)
      bar_f_t[(n_occ + a) * n_mo + i] += bar_r1_in[i * n_vir + a];

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.2: e_x_pair_ij & e_x_pair_ji via compiler run_sparse_cc_pair_x_block_vjp_cpu!
  // --------------------------------------------------------------------------------------------
  std::vector<double> h_tmp, eov_tmp;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight_of(sp, options) <= 0.0) continue;
    std::vector<double> t_c;
    build_coupled_t2_local(sp, options, t_c);

    auto rev_ex = [&](std::size_t occ_aux, std::size_t occ_b, bool is_dir,
                      const std::vector<double>& bar_ex) {
      if (bar_ex.empty()) return;
      const auto& aux_o = ctx.aux_union_k[occ_aux];
      const std::size_t mo = aux_o.size();
      if (mo == 0) return;
      eov_tmp.assign(mo * r, 0.0);
      if (!need_integral_vjp) {
        const auto& ao_p = ctx.ao_pno[pid];
        const std::size_t d_p = ao_p.size();
        if (d_p > 0) {
          std::vector<double> h_sub(mo * d_p, 0.0), c_sub(d_p * r, 0.0);
          const std::size_t* slot_row = orb_aux_slot.data() + occ_b * naux;
          const auto& h_orb = orb_half_ao[occ_b];
          for (std::size_t q = 0; q < mo; ++q) {
            const std::size_t slot = slot_row[aux_o[q]];
            const double* hrow = h_orb.data() + slot * nbf;
            double* dst = h_sub.data() + q * d_p;
            for (std::size_t u = 0; u < d_p; ++u) dst[u] = hrow[ao_p[u]];
          }
          for (std::size_t u = 0; u < d_p; ++u) {
            std::copy_n(ctx.c_pno_ao[pid].data() + ao_p[u] * r, r, c_sub.data() + u * r);
          }
          tensor::cpu_gemm('N', 'N', mo, r, d_p, h_sub.data(), c_sub.data(), eov_tmp.data(), 1.0,
                           0.0, plan);
          flops_acc += 2 * mo * r * d_p;
        }
      } else {
        gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, occ_b, aux_o, h_tmp, flops_acc);
        tensor::cpu_gemm('N', 'N', mo, r, nbf, h_tmp.data(), ctx.c_pno_ao[pid].data(),
                         eov_tmp.data(), 1.0, 0.0, plan);
      }
      std::vector<double> z_blk(mo * r, 0.0);
      const std::size_t req_xv = sparse_aot::sparse_cc_pair_x_block_vjp_arena_elements(mo, 1, r, 1);
      ensure_arena(aot_arena, req_xv);
      const auto xv = sparse_aot::run_sparse_cc_pair_x_block_vjp_cpu(
          mo, 1, r, 1,
          sparse_aot::sparse_cc_pair_x_block_vjp_Inputs{
              .b_ov_q = eov_tmp.data(),
              .bar_x_dir = is_dir ? bar_ex.data() : z_blk.data(),
              .bar_x_rev = is_dir ? z_blk.data() : bar_ex.data(),
              .t_c = t_c.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      flops_acc += sparse_aot::sparse_cc_pair_x_block_vjp_contraction_work(mo, 1, r, 1);
      accum_bar_tc(pid, xv.bar_t_c, false);
      if (need_integral_vjp) {
        tensor::cpu_gemm('T', 'N', nbf, r, mo, h_tmp.data(), xv.bar_b_ov_q,
                         bar_c_pno_ao[pid].data(), 1.0, 1.0, plan);
        std::vector<double> bar_h(mo * nbf, 0.0);
        tensor::cpu_gemm('N', 'T', mo, nbf, r, xv.bar_b_ov_q, ctx.c_pno_ao[pid].data(),
                         bar_h.data(), 1.0, 0.0, plan);
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, occ_b, aux_o, bar_h.data(), *cot_out,
                               flops_acc);
      }
    };
    rev_ex(sp.i, sp.j, true, bar_e_x_pair_ij[pid]);
    if (sp.i != sp.j) rev_ex(sp.j, sp.i, false, bar_e_x_pair_ji[pid]);
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.1: Local-fit F_t = L_bra^T F_loc L_ket + N_ao^T dF_ao M_ao!
  // --------------------------------------------------------------------------------------------
  {
    // 1) Reverse L_bra^T * f_loc * L_ket -> bar_t1 & cot.bar_f_loc!
    std::vector<double> tmp1(n_mo * n_mo, 0.0), tmp2(n_mo * n_mo, 0.0);
    std::vector<double> bar_l_bra(n_mo * n_mo, 0.0), bar_l_ket(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, f_loc.data(), c.l_ket.data(), tmp1.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), bar_f_t.data(), bar_l_bra.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), f_loc.data(), tmp2.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, tmp2.data(), bar_f_t.data(), bar_l_ket.data(), 1.0,
                     0.0, plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        bar_t1_out[i * n_vir + a] +=
            bar_l_ket[(n_occ + a) * n_mo + i] - bar_l_bra[i * n_mo + (n_occ + a)];
      }
    }
    if (need_integral_vjp) {
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), bar_f_t.data(), tmp1.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), c.l_ket.data(),
                       cot_out->bar_f_loc.data(), 1.0, 1.0, plan);
    }

    // 2) Reverse N_ao^T * df_ao * M_ao -> bar_df_ao, bar_n_ao, bar_m_ao!
    std::vector<double> nb(nbf * n_mo, 0.0), bar_df_ao(nbf * nbf, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, c.n_ao.data(), bar_f_t.data(), nb.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, nb.data(), c.m_ao.data(), bar_df_ao.data(), 1.0, 0.0,
                     plan);

    if (c.t1_nonzero) {
      std::vector<double> df_m(nbf * n_mo, 0.0), bar_n_ao(nbf * n_mo, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, c.df_ao.data(), c.m_ao.data(), df_m.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, n_mo, n_mo, df_m.data(), bar_f_t.data(), bar_n_ao.data(), 1.0,
                       0.0, plan);
      std::vector<double> dft_n(nbf * n_mo, 0.0), bar_m_ao(nbf * n_mo, 0.0);
      tensor::cpu_gemm('T', 'N', nbf, n_mo, nbf, c.df_ao.data(), c.n_ao.data(), dft_n.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, dft_n.data(), bar_f_t.data(), bar_m_ao.data(),
                       1.0, 0.0, plan);

      // Extract bar_lam_h_vir [nbf, n_vir] from bar_n_ao[:, n_occ..n_mo-1].
      std::vector<double> bar_lam_h(nbf * n_vir, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          bar_lam_h[mu * n_vir + a] = bar_n_ao[mu * n_mo + (n_occ + a)];
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          bar_t1_ao[i * nbf + mu] += bar_m_ao[mu * n_mo + i];
        }
      }
      tensor::cpu_gemm('T', 'N', n_occ, n_vir, nbf, l_occ.data(), bar_lam_h.data(),
                       bar_t1_out.data(), -1.0, 1.0, plan);
      if (need_integral_vjp) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            cot_out->bar_l_occ[mu * n_occ + i] += bar_n_ao[mu * n_mo + i] + bar_m_ao[mu * n_mo + i];
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            cot_out->bar_c_vir[mu * n_vir + a] +=
                bar_lam_h[mu * n_vir + a] + bar_m_ao[mu * n_mo + (n_occ + a)];
          }
        }
        tensor::cpu_gemm('N', 'T', nbf, n_occ, n_vir, bar_lam_h.data(), t1.data(),
                         cot_out->bar_l_occ.data(), -1.0, 1.0, plan);
      }
    }

    // 3) Reverse dJ_ao (ALWAYS run for exact Jacobian at t1 == 0!).
    std::vector<double> bar_c_aux(naux, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const std::size_t row_off = mu * nbf;
      for (std::size_t nu : ctx.ao_ovlp_nbrs[mu]) {
        const double bdf = bar_df_ao[row_off + nu];
        if (bdf == 0.0) continue;
        const std::size_t idx3 = (row_off + nu) * naux;
        const double* src = ref.df.three_center.data() + idx3;
        double* dst3 = (need_integral_vjp && c.t1_nonzero)
                           ? (cot_out->bar_3c_ao_extra.data() + idx3)
                           : nullptr;
        for (std::size_t s = 0; s < naux; ++s) {
          bar_c_aux[s] += bdf * src[s];
          if (dst3 != nullptr) dst3[s] += bdf * c.c_aux_ft[s];
        }
      }
    }

    // 4) Reverse per-orbital k Coulomb & Exchange in df_ao (ALWAYS run for exact Jacobian!).
    std::vector<double> h_k, u_ket, e_del, u_del;
    for (std::size_t k = 0; k < n_occ; ++k) {
      const auto& ofit = ctx.orb_fit[k];
      const std::size_t mk = ofit.active_aux.size();
      if (mk == 0) continue;
      const double* lk = fit_l_ptr(ofit, ref);
      const double* tk = c.t1_ao.data() + k * nbf;
      const auto& ao_hk = ctx.ao_h_orb[k];
      const std::size_t d_hk = ao_hk.size();
      if (d_hk == 0) continue;

      if (!need_integral_vjp) {
        // Fast O(1)-per-orbital Lambda iteration using precomputed g_h_k_sub[k] = (L_k^T L_k) H_k!
        std::vector<double> bar_gk(mk, 0.0), bt1_sub(d_hk, 0.0);
        for (std::size_t q = 0; q < mk; ++q) bar_gk[q] = 2.0 * bar_c_aux[ofit.active_aux[q]];
        tensor::cpu_gemv('T', mk, d_hk, ctx.g_h_k_sub[k].data(), bar_gk.data(), bt1_sub.data(), 1.0,
                         0.0, plan);
        for (std::size_t u = 0; u < d_hk; ++u) bar_t1_ao[k * nbf + ao_hk[u]] += bt1_sub[u];

        // Exchange shift: bar_e_del = -g_h_k_sub[k] * bar_df_ao[:, ao_hk]^T (compact O(1) cols!).
        std::vector<double> bdf_cols(nbf * d_hk, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double* brow = bar_df_ao.data() + mu * nbf;
          double* drow = bdf_cols.data() + mu * d_hk;
          for (std::size_t u = 0; u < d_hk; ++u) drow[u] = brow[ao_hk[u]];
        }
        std::vector<double> bar_e_del(mk * nbf, 0.0);
        tensor::cpu_gemm('N', 'T', mk, nbf, d_hk, ctx.g_h_k_sub[k].data(), bdf_cols.data(),
                         bar_e_del.data(), -1.0, 0.0, plan);
        flops_acc += 2 * mk * d_hk * (1 + nbf);
        pullback_h_t1_sparse(ref, ctx, ofit.active_aux, tk, bar_e_del.data(), false, c.t1_nonzero,
                             bar_t1_ao.data() + k * nbf, cot_out, flops_acc);
        continue;
      }

      gather_h_orb_full(ref, ctx, orb_half_ao, orb_aux_slot, k, ofit.active_aux, h_k, flops_acc);

      // Reverse Coulomb shift.
      std::vector<double> bar_gk(mk, 0.0), bar_dc_k(mk, 0.0), bar_de_k(mk, 0.0);
      for (std::size_t q = 0; q < mk; ++q) bar_gk[q] = 2.0 * bar_c_aux[ofit.active_aux[q]];
      tensor::cpu_gemv('N', mk, mk, lk, bar_gk.data(), bar_dc_k.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('T', mk, mk, lk, bar_dc_k.data(), bar_de_k.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('T', mk, nbf, h_k.data(), bar_de_k.data(), bar_t1_ao.data() + k * nbf, 1.0,
                       1.0, plan);
      if (c.t1_nonzero) {
        std::vector<double> de_k(mk, 0.0), dc_k(mk, 0.0);
        tensor::cpu_gemv('N', mk, nbf, h_k.data(), tk, de_k.data(), 1.0, 0.0, plan);
        tensor::cpu_gemv('N', mk, mk, lk, de_k.data(), dc_k.data(), 1.0, 0.0, plan);
        auto& bl = def_cot.bar_l_fit_orb[k];
        def_cot.orb_fit_touched[k] = 1;
        for (std::size_t q = 0; q < mk; ++q)
          for (std::size_t r = 0; r < mk; ++r)
            bl[q * mk + r] += dc_k[q] * bar_gk[r] + bar_dc_k[q] * de_k[r];
        std::vector<double> bh(mk * nbf, 0.0);
        for (std::size_t q = 0; q < mk; ++q)
          for (std::size_t mu = 0; mu < nbf; ++mu) bh[q * nbf + mu] = bar_de_k[q] * tk[mu];
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, k, ofit.active_aux, bh.data(), *cot_out,
                               flops_acc);
      }

      // Reverse Exchange shift: df_ao -= u_del^T * u_ket.
      u_ket.assign(mk * nbf, 0.0);
      tensor::cpu_gemm('N', 'N', mk, nbf, mk, lk, h_k.data(), u_ket.data(), 1.0, 0.0, plan);
      std::vector<double> bar_u_del(mk * nbf, 0.0), bar_e_del(mk * nbf, 0.0);
      tensor::cpu_gemm('N', 'T', mk, nbf, nbf, u_ket.data(), bar_df_ao.data(), bar_u_del.data(),
                       -1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', mk, nbf, mk, lk, bar_u_del.data(), bar_e_del.data(), 1.0, 0.0,
                       plan);
      pullback_h_t1_sparse(ref, ctx, ofit.active_aux, tk, bar_e_del.data(), true, c.t1_nonzero,
                           bar_t1_ao.data() + k * nbf, cot_out, flops_acc);
      if (c.t1_nonzero) {
        e_del.assign(mk * nbf, 0.0);
        add_h_t1_sparse(ref, ctx, ofit.active_aux, tk, e_del.data(), flops_acc);
        u_del.assign(mk * nbf, 0.0);
        tensor::cpu_gemm('N', 'N', mk, nbf, mk, lk, e_del.data(), u_del.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', mk, mk, nbf, bar_u_del.data(), e_del.data(),
                         def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
        std::vector<double> bar_u_ket(mk * nbf, 0.0), bar_h_k(mk * nbf, 0.0);
        tensor::cpu_gemm('N', 'N', mk, nbf, nbf, u_del.data(), bar_df_ao.data(), bar_u_ket.data(),
                         -1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', mk, mk, nbf, bar_u_ket.data(), h_k.data(),
                         def_cot.bar_l_fit_orb[k].data(), 1.0, 1.0, plan);
        def_cot.orb_fit_touched[k] = 1;
        tensor::cpu_gemm('T', 'N', mk, nbf, mk, lk, bar_u_ket.data(), bar_h_k.data(), 1.0, 0.0,
                         plan);
        def_cot.add_bar_h_full(ref, ctx, orb_aux_slot, k, ofit.active_aux, bar_h_k.data(), *cot_out,
                               flops_acc);
      }
    }
  }

  // Pull back bar_t1_ao_s (t1-only) and bar_t1_ao -> bar_t1_out & cot_out->bar_c_vir!
  tensor::cpu_gemm('N', 'N', n_occ, n_vir, nbf, bar_t1_ao_s.data(), c_vir.data(), bar_t1_out.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_occ, n_vir, nbf, bar_t1_ao.data(), c_vir.data(), bar_t1_out.data(),
                   1.0, 1.0, plan);
  if (need_integral_vjp) {
    if (c.t1_nonzero) {
      tensor::cpu_gemm('T', 'N', nbf, n_vir, n_occ, bar_t1_ao.data(), t1.data(),
                       cot_out->bar_c_vir.data(), 1.0, 1.0, plan);
    }
    // Pull back accumulated bar_c_pno_ao[pid] and bar_u_pno[pid]!
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      tensor::cpu_gemm('N', 'T', nbf, n_vir, r, bar_c_pno_ao[pid].data(), sp.q_pno.data(),
                       cot_out->bar_c_vir.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, r, nbf, c_vir.data(), bar_c_pno_ao[pid].data(),
                       pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      if (st.use_ao_ring) {
        tensor::cpu_gemm('N', 'T', nbf, n_vir, r, bar_u_pno[pid].data(), sp.q_pno.data(),
                         cot_out->bar_u_v.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, r, nbf, st.u_v->data(), bar_u_pno[pid].data(),
                         pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      }
    }
    // Single aux-outer BLAS-3 sweep flushing ALL deferred H(s, o, mu) & local-fit cotangents!
    def_cot.flush(ref, ctx, orb_aux_slot, pairs, *st.aux_atoms, *st.w_fit_atom, st.n_atoms,
                  *cot_out, plan, flops_acc);
  }
}

}  // namespace generativeqc::local_cc::sparse_detail
