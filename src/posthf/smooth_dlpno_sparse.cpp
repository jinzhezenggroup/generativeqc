#include "posthf/smooth_dlpno_sparse.hpp"

#include <algorithm>
#include <chrono>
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

#include "f12/generated_smooth_sparse_cc_cpu.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_sparse_internal.hpp"

namespace generativeqc::local_cc {
namespace sparse_detail {

// Thread-local CpuLinalgPlan binding so compiler-generated smooth_sparse_cc_aot HostGemmFn
// callbacks dispatch directly into generativeqc::tensor::cpu_gemm without closure overhead.
thread_local const tensor::CpuLinalgPlan* g_sparse_cc_linalg_plan = nullptr;

ScopedSparseCcLinalgPlan::ScopedSparseCcLinalgPlan(const tensor::CpuLinalgPlan& plan) noexcept
    : previous_(g_sparse_cc_linalg_plan) {
  g_sparse_cc_linalg_plan = &plan;
}

ScopedSparseCcLinalgPlan::~ScopedSparseCcLinalgPlan() noexcept {
  g_sparse_cc_linalg_plan = previous_;
}

void dispatch_sparse_aot_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                              std::size_t k, double alpha, const double* a, std::size_t lda,
                              const double* b, std::size_t ldb, double beta, double* c,
                              std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_sparse_cc_linalg_plan != nullptr ? *g_sparse_cc_linalg_plan : default_plan;
    tensor::cpu_gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k, a, b, c, alpha, beta, plan);
    return;
  }
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double av = trans_a ? a[p * lda + i] : a[i * lda + p];
        const double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
        acc += av * bv;
      }
      c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * acc;
    }
  }
}

}  // namespace sparse_detail

namespace {

using namespace detail;
using namespace sparse_detail;
using Clock = std::chrono::steady_clock;

void ensure_aot_arena(std::vector<double>& arena, std::size_t required) {
  if (arena.size() < required) arena.resize(required, 0.0);
}

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("SparseDlpno size overflow in ") + what);
  }
  return a * b;
}

std::size_t checked_add_size(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string("SparseDlpno size overflow in ") + what);
  }
  return a + b;
}

#if GENERATIVEQC_HAS_CUDA
std::size_t checked_ceil_align(std::size_t n, std::size_t align) {
  if (align <= 1 || n == 0) return n;
  const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  if (align - 1 > max_sz - n) {
    throw std::overflow_error("SparseDlpno gpu_bucket_alignment overflow");
  }
  const std::size_t q = (n + align - 1) / align;
  return checked_mul_size(q, align, "gpu_bucket_alignment padding");
}
#endif

void validate_smooth_window(bool enabled, double lo, double hi, const char* name) {
  if (enabled && (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo)) {
    throw std::invalid_argument(std::string("SparseDlpno ") + name + " requires finite lo < hi");
  }
}

std::size_t shell_ao_count_sparse(int l, core::BasisRepresentation rep) noexcept {
  return rep == core::kSphericalBasis ? static_cast<std::size_t>(2 * l + 1)
                                      : static_cast<std::size_t>((l + 1) * (l + 2) / 2);
}

std::vector<int> build_basis_atom_map_sparse(const core::System& sys) {
  std::vector<int> atoms;
  for (const auto& shell : sys.shells) {
    const std::size_t cnt = shell_ao_count_sparse(shell.angular_momentum, sys.basis_representation);
    for (std::size_t k = 0; k < cnt; ++k) {
      atoms.push_back(static_cast<int>(shell.atom_index));
    }
  }
  return atoms;
}

void validate_matching_ordered_atoms(const core::System& obs, const core::System& aux) {
  if (obs.atoms.size() != aux.atoms.size()) {
    throw std::invalid_argument(
        "SparseDlpno requires obs_system and df_aux_system to have the same atom count");
  }
  for (std::size_t a = 0; a < obs.atoms.size(); ++a) {
    const auto& oa = obs.atoms[a];
    const auto& aa = aux.atoms[a];
    if (oa.atomic_number != aa.atomic_number || oa.ecp_core != aa.ecp_core) {
      throw std::invalid_argument(
          "SparseDlpno requires obs_system and df_aux_system atoms to match in index order");
    }
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(oa.position[d]) || !std::isfinite(aa.position[d]) ||
          std::abs(oa.position[d] - aa.position[d]) > 1.0e-12) {
        throw std::invalid_argument(
            "SparseDlpno requires obs_system and df_aux_system atom coordinates to match in order");
      }
    }
  }
}

void check_host_budget(std::size_t required_bytes, std::size_t budget_bytes,
                       const char* stage_label) {
  if (budget_bytes > 0 && required_bytes > budget_bytes) {
    throw std::runtime_error(std::string("SparseDlpno host memory budget exceeded at ") +
                             stage_label + ": required=" + std::to_string(required_bytes) +
                             " bytes > budget=" + std::to_string(budget_bytes) + " bytes");
  }
}

/** Local Cholesky/spectral square-root factor L_fit [m, m] of regularized local DF metric:
 *    M = W J W + gamma (I - W^2),   L_fit^T L_fit = W M^{-1} W = K_fit.
 *  When enable_local_fitting is false (or all weights == 1), callers can reuse global J^{-1/2}.
 */
}  // namespace

namespace sparse_detail {

SparseRetainedMetricSubspace build_sparse_retained_subspace(
    const tensor::CpuSymmetricEigenResult& j_eig, const std::vector<std::size_t>& j_kept,
    std::size_t naux, const tensor::CpuLinalgPlan& plan) {
  SparseRetainedMetricSubspace sub{};
  sub.naux = naux;
  if (j_kept.size() >= naux || j_kept.empty()) {
    return sub;
  }
  sub.truncated = true;
  sub.r_kept = j_kept.size();
  std::vector<double> s_kept(naux * sub.r_kept, 0.0);
  std::vector<double> s_scaled(naux * sub.r_kept, 0.0);
  for (std::size_t col = 0; col < sub.r_kept; ++col) {
    const std::size_t k = j_kept[col];
    const double lam = j_eig.values[k];
    for (std::size_t p = 0; p < naux; ++p) {
      const double u = j_eig.vectors[p * naux + k];
      s_kept[p * sub.r_kept + col] = u;
      s_scaled[p * sub.r_kept + col] = u * lam;
    }
  }
  sub.p_proj.assign(naux * naux, 0.0);
  sub.j_kept.assign(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'T', naux, naux, sub.r_kept, s_kept.data(), s_kept.data(),
                   sub.p_proj.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', naux, naux, sub.r_kept, s_scaled.data(), s_kept.data(),
                   sub.j_kept.data(), 1.0, 0.0, plan);
  return sub;
}

LocalFitFactor build_local_fit_factor(const std::vector<double>& j_ao, std::size_t naux,
                                      const std::vector<double>& w_fit, double gamma,
                                      bool enable_local_fitting,
                                      const SparseRetainedMetricSubspace& sub,
                                      const tensor::CpuLinalgPlan& plan,
                                      bool allow_global_df_shortcut, bool record_reverse_cache) {
  LocalFitFactor out;
  out.gamma = gamma;
  if (!enable_local_fitting) {
    out.use_global_df = allow_global_df_shortcut;
    out.use_ref_w_metric = !allow_global_df_shortcut;
    out.active_aux.resize(naux);
    std::iota(out.active_aux.begin(), out.active_aux.end(), 0);
    return out;
  }

  bool all_unit = true;
  out.active_aux.reserve(naux);
  for (std::size_t p = 0; p < naux; ++p) {
    if (w_fit[p] > 0.0) {
      out.active_aux.push_back(p);
      if (w_fit[p] < 1.0 - 1.0e-14) all_unit = false;
    } else {
      all_unit = false;
    }
  }
  if (all_unit && out.active_aux.size() == naux) {
    if (allow_global_df_shortcut) {
      out.use_global_df = true;
    } else {
      out.use_ref_w_metric = true;
    }
    return out;
  }
  if (out.active_aux.empty()) {
    return out;
  }

  if (sub.truncated) {
    const std::size_t m = out.active_aux.size();
    std::vector<double> w_act(m, 0.0), g_sub(m * m, 0.0), wjw(m * m, 0.0), j_act(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      w_act[a] = w_fit[out.active_aux[a]];
    }
    for (std::size_t a = 0; a < m; ++a) {
      const std::size_t pa = out.active_aux[a];
      for (std::size_t b = 0; b < m; ++b) {
        const std::size_t pb = out.active_aux[b];
        g_sub[a * m + b] = 0.5 * (sub.p_proj[pa * naux + pb] + sub.p_proj[pb * naux + pa]);
        const double jab = 0.5 * (sub.j_kept[pa * naux + pb] + sub.j_kept[pb * naux + pa]);
        j_act[a * m + b] = jab;
        wjw[a * m + b] = w_act[a] * jab * w_act[b];
      }
    }
    const auto g_eig = tensor::cpu_symmetric_eigen(g_sub, m, plan);
    std::vector<double> v_s(m * m, 0.0), g_sqrt(m * m, 0.0);
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t k = 0; k < m; ++k) {
        const double sr = (g_eig.values[k] > 0.0) ? std::sqrt(g_eig.values[k]) : 0.0;
        v_s[row * m + k] = g_eig.vectors[row * m + k] * sr;
      }
    }
    tensor::cpu_gemm('N', 'T', m, m, m, v_s.data(), g_eig.vectors.data(), g_sqrt.data(), 1.0, 0.0,
                     plan);
    std::vector<double> tmp_hb(m * m, 0.0), h_mat(m * m, 0.0);
    tensor::cpu_gemm('N', 'N', m, m, m, g_sqrt.data(), wjw.data(), tmp_hb.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', m, m, m, tmp_hb.data(), g_sqrt.data(), h_mat.data(), 1.0, 0.0, plan);
    std::vector<double> g_reg(m * m, 0.0), reg_m(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      const double one_m_w2 = (1.0 - w_act[a]) * (1.0 + w_act[a]);
      for (std::size_t b = 0; b < m; ++b) {
        g_reg[a * m + b] = g_sqrt[a * m + b] * one_m_w2;
      }
    }
    tensor::cpu_gemm('T', 'N', m, m, m, g_sqrt.data(), g_reg.data(), reg_m.data(), 1.0, 0.0, plan);
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        const double id_m_g = ((a == b) ? 1.0 : 0.0) - g_sub[a * m + b];
        h_mat[a * m + b] += gamma * (id_m_g + reg_m[a * m + b]);
      }
    }
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = a + 1; b < m; ++b) {
        const double s = 0.5 * (h_mat[a * m + b] + h_mat[b * m + a]);
        h_mat[a * m + b] = h_mat[b * m + a] = s;
      }
    }
    std::vector<double> gw(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        gw[a * m + b] = g_sqrt[a * m + b] * w_act[b];
      }
    }
    std::vector<double> chol = h_mat;
    if (tensor::cpu_cholesky_lower(chol.data(), m, plan) == 0) {
      out.l_fit = std::move(gw);
      tensor::cpu_trsm('L', 'L', 'N', 'N', m, m, chol.data(), out.l_fit.data(), 1.0, plan);
      if (record_reverse_cache) {
        out.has_reverse_cache = true;
        out.is_truncated = true;
        out.used_cholesky = true;
        out.w_act = std::move(w_act);
        out.j_act = std::move(j_act);
        out.chol_l = std::move(chol);
        out.g_sub = std::move(g_sub);
        out.g_sqrt = std::move(g_sqrt);
        out.g_eig = g_eig;
      }
      return out;
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(h_mat), m, plan);
    double max_wjw = 0.0;
    for (std::size_t a = 0; a < m; ++a) max_wjw = std::max(max_wjw, std::abs(wjw[a * m + a]));
    const double cut = 1.0e-15 * std::max(1.0, max_wjw);
    std::vector<double> hs(m * m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      if (eig.values[k] <= cut) continue;
      const double inv_sqrt = 1.0 / std::sqrt(eig.values[k]);
      for (std::size_t row = 0; row < m; ++row) {
        hs[k * m + row] = inv_sqrt * eig.vectors[row * m + k];
      }
    }
    out.l_fit.assign(m * m, 0.0);
    tensor::cpu_gemm('N', 'N', m, m, m, hs.data(), gw.data(), out.l_fit.data(), 1.0, 0.0, plan);
    if (record_reverse_cache) {
      out.has_reverse_cache = true;
      out.is_truncated = true;
      out.used_cholesky = false;
      out.spectral_cut = cut;
      out.w_act = std::move(w_act);
      out.j_act = std::move(j_act);
      out.g_sub = std::move(g_sub);
      out.g_sqrt = std::move(g_sqrt);
      out.g_eig = g_eig;
      out.h_or_m_eig = eig;
    }
    return out;
  }

  const std::size_t m = out.active_aux.size();
  std::vector<double> w_act(m, 0.0);
  std::vector<double> m_mat(m * m, 0.0);
  std::vector<double> j_act(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    w_act[a] = w_fit[out.active_aux[a]];
  }
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = out.active_aux[a];
    for (std::size_t b = 0; b < m; ++b) {
      const std::size_t pb = out.active_aux[b];
      const double jab = 0.5 * (j_ao[pa * naux + pb] + j_ao[pb * naux + pa]);
      j_act[a * m + b] = jab;
      m_mat[a * m + b] = w_act[a] * jab * w_act[b];
    }
    m_mat[a * m + a] += gamma * (1.0 - w_act[a] * w_act[a]);
  }

  std::vector<double> chol = m_mat;
  if (tensor::cpu_cholesky_lower(chol.data(), m, plan) == 0) {
    out.l_fit.assign(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      out.l_fit[a * m + a] = w_act[a];
    }
    tensor::cpu_trsm('L', 'L', 'N', 'N', m, m, chol.data(), out.l_fit.data(), 1.0, plan);
    if (record_reverse_cache) {
      out.has_reverse_cache = true;
      out.is_truncated = false;
      out.used_cholesky = true;
      out.w_act = std::move(w_act);
      out.j_act = std::move(j_act);
      out.chol_l = std::move(chol);
    }
    return out;
  }

  const auto eig = tensor::cpu_symmetric_eigen(std::move(m_mat), m, plan);
  const double max_eval = std::max(gamma, eig.values.empty() ? 0.0 : eig.values.back());
  const double cut = 1.0e-15 * max_eval;
  out.l_fit.assign(m * m, 0.0);
  for (std::size_t k = 0; k < m; ++k) {
    if (eig.values[k] <= cut) continue;
    const double inv_sqrt = 1.0 / std::sqrt(eig.values[k]);
    for (std::size_t a = 0; a < m; ++a) {
      out.l_fit[k * m + a] = inv_sqrt * eig.vectors[a * m + k] * w_act[a];
    }
  }
  if (record_reverse_cache) {
    out.has_reverse_cache = true;
    out.is_truncated = false;
    out.used_cholesky = false;
    out.spectral_cut = cut;
    out.w_act = std::move(w_act);
    out.j_act = std::move(j_act);
    out.h_or_m_eig = eig;
  }
  return out;
}

}  // namespace sparse_detail

namespace {

/** Bounded local 3-center integral provider eliminating global e3_ov[naux, nocc, nvir] and
 *  global e3_oo[naux, nocc, nocc].
 *
 *  Materializes and caches half-transformed AO-occupied slices
 *    H(s, i, mu) = sum_nu (s | mu nu) L[nu, i]
 *  strictly for (auxiliary s, occupied orbital i) pairs requested by active local-fit pairs and
 *  triples, and projects them directly onto compact local PAO/PNO/TNO virtual spaces or occupied
 *  orbitals with zero screening approximation.
 */
/** Exact O(N) Gaussian-product-screened AO-pair overlap adjacency (max_s |(mu nu | s)| > 1e-15).
 *  Shell pairs with reduced-exponent decay exp(-mu_ab * R_AB^2) < exp(-55) (~1.3e-24) are skipped
 *  without touching the dense 3-center tensor, eliminating O(nbf^2 * naux) setup scans. */
std::vector<std::vector<std::size_t>> build_exact_ao_ovlp_nbrs(
    const core::System& obs, const std::vector<double>& three_center, std::size_t nbf,
    std::size_t naux) {
  const std::size_t n_shells = obs.shells.size();
  std::vector<std::size_t> sh_off(n_shells, 0), sh_sz(n_shells, 0);
  std::vector<double> sh_min_exp(n_shells, 0.0);
  std::size_t cur = 0;
  for (std::size_t s = 0; s < n_shells; ++s) {
    const auto& sh = obs.shells[s];
    sh_off[s] = cur;
    const std::size_t dim = shell_ao_count_sparse(sh.angular_momentum, obs.basis_representation);
    sh_sz[s] = dim;
    cur += dim;
    double amin = std::numeric_limits<double>::infinity();
    for (const auto& p : sh.primitives) {
      if (p.exponent > 0.0) amin = std::min(amin, p.exponent);
    }
    sh_min_exp[s] = std::isfinite(amin) ? amin : 0.0;
  }
  std::vector<std::vector<std::size_t>> nbrs(nbf);
  for (std::size_t sa = 0; sa < n_shells; ++sa) {
    const auto& pa = obs.atoms[obs.shells[sa].atom_index].position;
    const double ea = sh_min_exp[sa];
    for (std::size_t sb = sa; sb < n_shells; ++sb) {
      const auto& pb = obs.atoms[obs.shells[sb].atom_index].position;
      const double eb = sh_min_exp[sb];
      const double dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (ea > 0.0 && eb > 0.0 && (ea * eb / (ea + eb)) * r2 > 55.0) continue;
      for (std::size_t ia = 0; ia < sh_sz[sa]; ++ia) {
        const std::size_t mu = sh_off[sa] + ia;
        const std::size_t ib0 = (sa == sb) ? ia : 0;
        for (std::size_t ib = ib0; ib < sh_sz[sb]; ++ib) {
          const std::size_t nu = sh_off[sb] + ib;
          const double* ptr = three_center.data() + (mu * nbf + nu) * naux;
          double mmax = 0.0;
          for (std::size_t s = 0; s < naux; ++s) mmax = std::max(mmax, std::abs(ptr[s]));
          if (mmax > 1.0e-15) {
            nbrs[mu].push_back(nu);
            if (nu != mu) nbrs[nu].push_back(mu);
          }
        }
      }
    }
  }
  for (std::size_t mu = 0; mu < nbf; ++mu) std::sort(nbrs[mu].begin(), nbrs[mu].end());
  return nbrs;
}

struct LocalThreeCenterProvider {
  const std::vector<double>& three_center;  // [nbf, nbf, naux]
  const std::vector<double>& l_occ;         // [nbf, n_occ]
  const std::vector<std::vector<std::size_t>>& ao_ovlp_nbrs;
  std::size_t nbf{0};
  std::size_t n_occ{0};
  std::size_t naux{0};
  std::size_t host_budget_bytes{0};
  const tensor::CpuLinalgPlan& plan;

  static constexpr std::size_t kInvalidSlot = std::numeric_limits<std::size_t>::max();
  std::vector<std::vector<std::size_t>> ao_occ;
  std::vector<std::vector<double>> orb_half_ao;
  std::vector<std::size_t> orb_aux_slot;  // [n_occ * naux] flat O(1) slot lookup
  std::vector<std::size_t> orb_slot_count;
  std::size_t blocks_built{0};
  std::size_t storage_bytes{0};
  double build_sec{0.0};

  LocalThreeCenterProvider(const std::vector<double>& three_center_in,
                           const std::vector<double>& l_occ_in,
                           const std::vector<std::vector<std::size_t>>& ao_ovlp_nbrs_in,
                           std::size_t nbf_in, std::size_t n_occ_in, std::size_t naux_in,
                           std::size_t budget_in, const tensor::CpuLinalgPlan& plan_in)
      : three_center(three_center_in),
        l_occ(l_occ_in),
        ao_ovlp_nbrs(ao_ovlp_nbrs_in),
        nbf(nbf_in),
        n_occ(n_occ_in),
        naux(naux_in),
        host_budget_bytes(budget_in),
        plan(plan_in),
        ao_occ(n_occ_in),
        orb_half_ao(n_occ_in),
        orb_aux_slot(n_occ_in * naux_in, kInvalidSlot),
        orb_slot_count(n_occ_in, 0) {
    for (std::size_t o = 0; o < n_occ; ++o) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (std::abs(l_occ[mu * n_occ + o]) > 1.0e-15) ao_occ[o].push_back(mu);
      }
    }
  }

  /** Ensure H(s, i, :) is cached for every requested (i, s) in req_aux_for_occ. */
  void ensure_orb_aux_map(const std::vector<std::vector<std::size_t>>& req_aux_for_occ,
                          std::size_t live_other_bytes, std::size_t& flops_acc) {
    const auto t0 = Clock::now();
    std::vector<std::vector<std::size_t>> missing_aux_to_orbs(naux);
    std::vector<std::size_t> orb_new_count(n_occ, 0);
    std::size_t total_new = 0;

    for (std::size_t i = 0; i < n_occ; ++i) {
      std::size_t* slot_row = orb_aux_slot.data() + i * naux;
      for (std::size_t s : req_aux_for_occ[i]) {
        if (slot_row[s] == kInvalidSlot) {
          slot_row[s] = orb_slot_count[i]++;
          missing_aux_to_orbs[s].push_back(i);
          ++orb_new_count[i];
          ++total_new;
        }
      }
    }
    if (total_new == 0) {
      return;
    }

    std::size_t max_ks = 0;
    for (std::size_t s = 0; s < naux; ++s) {
      max_ks = std::max(max_ks, missing_aux_to_orbs[s].size());
    }
    const std::size_t add_bytes = checked_mul_size(
        total_new, checked_mul_size(nbf, sizeof(double), "local 3c row"), "local 3c cache");
    const std::size_t ws_bytes =
        checked_mul_size(nbf * nbf + 2 * nbf * max_ks, sizeof(double), "local 3c workspace");
    check_host_budget(
        checked_add_size(checked_add_size(live_other_bytes, storage_bytes, "local 3c live"),
                         checked_add_size(add_bytes, ws_bytes, "local 3c add+ws"),
                         "local 3c total"),
        host_budget_bytes, "local 3-center block provider");

    for (std::size_t i = 0; i < n_occ; ++i) {
      if (orb_new_count[i] > 0) {
        orb_half_ao[i].resize(orb_slot_count[i] * nbf, 0.0);
      }
    }

    std::vector<unsigned char> mark_nu(nbf, 0), mark_mu(nbf, 0);
    std::vector<std::size_t> ao_nu, ao_mu;
    ao_nu.reserve(nbf);
    ao_mu.reserve(nbf);
    std::vector<double> ao_sub, l_sub, half_sub;
    for (std::size_t s = 0; s < naux; ++s) {
      const auto& orbs = missing_aux_to_orbs[s];
      const std::size_t ks = orbs.size();
      if (ks == 0) continue;
      ao_nu.clear();
      ao_mu.clear();
      for (std::size_t o : orbs) {
        for (std::size_t nu : ao_occ[o]) {
          if (!mark_nu[nu]) {
            mark_nu[nu] = 1;
            ao_nu.push_back(nu);
            for (std::size_t mu : ao_ovlp_nbrs[nu]) {
              if (!mark_mu[mu]) {
                mark_mu[mu] = 1;
                ao_mu.push_back(mu);
              }
            }
          }
        }
      }
      const std::size_t d_l = ao_nu.size();
      const std::size_t d_m = ao_mu.size();
      if (d_l > 0 && d_m > 0) {
        ao_sub.assign(d_m * d_l, 0.0);
        l_sub.assign(d_l * ks, 0.0);
        half_sub.assign(d_m * ks, 0.0);
        for (std::size_t v = 0; v < d_l; ++v) {
          const std::size_t nu = ao_nu[v];
          for (std::size_t c = 0; c < ks; ++c) l_sub[v * ks + c] = l_occ[nu * n_occ + orbs[c]];
        }
        for (std::size_t u = 0; u < d_m; ++u) {
          const std::size_t row_off = ao_mu[u] * nbf;
          double* dst_row = ao_sub.data() + u * d_l;
          for (std::size_t v = 0; v < d_l; ++v) {
            dst_row[v] = three_center[(row_off + ao_nu[v]) * naux + s];
          }
        }
        tensor::cpu_gemm('N', 'N', d_m, ks, d_l, ao_sub.data(), l_sub.data(), half_sub.data(), 1.0,
                         0.0, plan);
        flops_acc += 2 * d_m * d_l * ks;
        for (std::size_t c = 0; c < ks; ++c) {
          const std::size_t i = orbs[c];
          const std::size_t slot = orb_aux_slot[i * naux + s];
          double* dst = orb_half_ao[i].data() + slot * nbf;
          for (std::size_t u = 0; u < d_m; ++u) dst[ao_mu[u]] = half_sub[u * ks + c];
        }
      }
      for (std::size_t nu : ao_nu) mark_nu[nu] = 0;
      for (std::size_t mu : ao_mu) mark_mu[mu] = 0;
    }

    blocks_built += total_new;
    storage_bytes += add_bytes;
    build_sec += elapsed_sec(t0, Clock::now());
  }

  /** Convenience helper ensuring H(s, i, :) for all (s in aux_list, i in orb_list). */
  void ensure_aux_for_orbs(const std::vector<std::size_t>& aux_list,
                           const std::vector<std::size_t>& orb_list, std::size_t live_other_bytes,
                           std::size_t& flops_acc) {
    bool any_missing = false;
    for (std::size_t i : orb_list) {
      const std::size_t* slot_row = orb_aux_slot.data() + i * naux;
      for (std::size_t s : aux_list) {
        if (slot_row[s] == kInvalidSlot) {
          any_missing = true;
          break;
        }
      }
      if (any_missing) break;
    }
    if (!any_missing) return;
    std::vector<std::vector<std::size_t>> req(n_occ);
    for (std::size_t i : orb_list) {
      req[i] = aux_list;
    }
    ensure_orb_aux_map(req, live_other_bytes, flops_acc);
  }

  /** Compute E_ov_local[m_aux, n_cols] = H(active_aux, i, :) * c_virt_ao [nbf, n_cols]
   *  using exact nonzero AO row sparsity of c_virt_ao (O(1) on saturated chains!). */
  void project_ov(std::size_t i, const std::vector<std::size_t>& active_aux,
                  const std::vector<double>& c_virt_ao, std::size_t n_cols,
                  std::vector<double>& out, std::size_t& flops_acc) const {
    const std::size_t m = active_aux.size();
    out.assign(m * n_cols, 0.0);
    if (m == 0 || n_cols == 0) return;
    std::vector<std::size_t> ao_c;
    ao_c.reserve(nbf);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      double rmax = 0.0;
      const double* crow = c_virt_ao.data() + mu * n_cols;
      for (std::size_t c = 0; c < n_cols; ++c) rmax = std::max(rmax, std::abs(crow[c]));
      if (rmax > 1.0e-14) ao_c.push_back(mu);
    }
    const std::size_t d_c = ao_c.size();
    if (d_c == 0) return;
    const std::size_t* slot_row = orb_aux_slot.data() + i * naux;
    const auto& h_orb = orb_half_ao[i];
    if (d_c == nbf) {
      std::vector<double> h_sub(m * nbf, 0.0);
      for (std::size_t q = 0; q < m; ++q) {
        const std::size_t slot = slot_row[active_aux[q]];
        std::copy_n(h_orb.data() + slot * nbf, nbf, h_sub.data() + q * nbf);
      }
      tensor::cpu_gemm('N', 'N', m, n_cols, nbf, h_sub.data(), c_virt_ao.data(), out.data(), 1.0,
                       0.0, plan);
      flops_acc += 2 * m * n_cols * nbf;
    } else {
      std::vector<double> h_sub(m * d_c, 0.0), c_sub(d_c * n_cols, 0.0);
      for (std::size_t u = 0; u < d_c; ++u) {
        std::copy_n(c_virt_ao.data() + ao_c[u] * n_cols, n_cols, c_sub.data() + u * n_cols);
      }
      for (std::size_t q = 0; q < m; ++q) {
        const double* hrow = h_orb.data() + slot_row[active_aux[q]] * nbf;
        double* drow = h_sub.data() + q * d_c;
        for (std::size_t u = 0; u < d_c; ++u) drow[u] = hrow[ao_c[u]];
      }
      tensor::cpu_gemm('N', 'N', m, n_cols, d_c, h_sub.data(), c_sub.data(), out.data(), 1.0, 0.0,
                       plan);
      flops_acc += 2 * m * n_cols * d_c;
    }
  }

  /** Compute E_oo_local[m_aux] = H(active_aux, occ_l, :) * L[:, occ_o1] (skipping zero L entries).
   */
  void project_oo_elem(std::size_t occ_l, std::size_t occ_o1,
                       const std::vector<std::size_t>& active_aux, std::vector<double>& out,
                       std::size_t& flops_acc) const {
    const std::size_t m = active_aux.size();
    out.assign(m, 0.0);
    std::vector<std::size_t> ao_o;
    std::vector<double> l_vals;
    ao_o.reserve(nbf);
    l_vals.reserve(nbf);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const double lv = l_occ[mu * n_occ + occ_o1];
      if (std::abs(lv) > 1.0e-14) {
        ao_o.push_back(mu);
        l_vals.push_back(lv);
      }
    }
    const std::size_t d_o = ao_o.size();
    if (d_o == 0) return;
    const std::size_t* slot_row = orb_aux_slot.data() + occ_l * naux;
    const auto& h_orb = orb_half_ao[occ_l];
    for (std::size_t q = 0; q < m; ++q) {
      const double* hrow = h_orb.data() + slot_row[active_aux[q]] * nbf;
      double acc = 0.0;
      for (std::size_t u = 0; u < d_o; ++u) acc += hrow[ao_o[u]] * l_vals[u];
      out[q] = acc;
    }
    flops_acc += 2 * m * d_o;
  }
};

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

/** Build compressed orthonormal PAO basis P_p [V, d_p] for pair (i, j) from U_v = S^{1/2} C_vir
 *  and pair AO weights w_pao_ij [nbf]:
 *    A_ij = U_v^T diag(w_pao_ij) U_v = X^T X,  where X = diag(sqrt(w_act)) U_v[act, :] [m_ao, V].
 *  When m_ao < V, eigendecomposes the compact m_ao x m_ao Gram matrix G = X X^T instead of V x V,
 *  achieving O(m_ao^2 V) instead of O(V^3) while yielding the exact same nonzero spectrum &
 * vectors.
 */
void build_compressed_pao_basis(const std::vector<double>& u_v, std::size_t nbf, std::size_t n_vir,
                                const std::vector<double>& w_pao_ij, bool enable_pao_domain,
                                double ortho_threshold, double pao_spec_lo, double pao_spec_hi,
                                bool hard_spatial_domain, const std::vector<double>& f_vv_diag,
                                const tensor::CpuLinalgPlan& plan, std::vector<double>& p_pao_out,
                                std::vector<double>& p_pao_eff_out,
                                std::vector<double>& eps_pao_out, std::size_t& d_pao_out,
                                std::size_t& flops_acc, SparsePaoReverseCache* rev_cache = nullptr,
                                std::vector<double>* gram_evals_out = nullptr,
                                std::vector<double>* spec_weights_out = nullptr) {
  bool all_unit = !enable_pao_domain;
  std::vector<std::size_t> act_ao;
  if (!all_unit) {
    all_unit = true;
    act_ao.reserve(nbf);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      if (w_pao_ij[mu] > 0.0) {
        act_ao.push_back(mu);
        if (w_pao_ij[mu] < 1.0 - 1.0e-14) all_unit = false;
      } else {
        all_unit = false;
      }
    }
    if (act_ao.size() != nbf) all_unit = false;
  }

  // Exact full virtual space fast path: identity P_p = I_V with canonical virtual energies.
  // When PAO domains are enabled, only take the unit-weight shortcut if the configured spectral
  // filter also evaluates to exact 1.0 at lambda = 1.0 (pao_ortho_threshold < 1.0 and
  // pao_spec_hi <= 1.0); otherwise fall through so smooth/hard spectral attenuation is applied.
  const bool spec_identity_at_unit =
      !enable_pao_domain || (ortho_threshold < 1.0 && pao_spec_hi <= 1.0);
  if (all_unit && spec_identity_at_unit) {
    d_pao_out = n_vir;
    p_pao_out.assign(n_vir * n_vir, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) p_pao_out[a * n_vir + a] = 1.0;
    p_pao_eff_out = p_pao_out;
    eps_pao_out = f_vv_diag;
    if (gram_evals_out != nullptr) gram_evals_out->assign(n_vir, 1.0);
    if (spec_weights_out != nullptr) spec_weights_out->assign(n_vir, 1.0);
    if (rev_cache != nullptr) {
      *rev_cache = SparsePaoReverseCache{};
      rev_cache->all_unit = true;
      rev_cache->d_pao = n_vir;
    }
    return;
  }

  const std::size_t m_ao = act_ao.size();
  if (m_ao == 0) {
    d_pao_out = 0;
    p_pao_out.clear();
    p_pao_eff_out.clear();
    eps_pao_out.clear();
    if (gram_evals_out != nullptr) gram_evals_out->clear();
    if (spec_weights_out != nullptr) spec_weights_out->clear();
    if (rev_cache != nullptr) *rev_cache = SparsePaoReverseCache{};
    return;
  }

  // Form X [m_ao, n_vir] = diag(sqrt(w_act)) * U_v[act_ao, :].
  std::vector<double> w_act(m_ao, 0.0);
  std::vector<double> x_mat(m_ao * n_vir, 0.0);
  for (std::size_t r = 0; r < m_ao; ++r) {
    const std::size_t mu = act_ao[r];
    w_act[r] = w_pao_ij[mu];
    const double sw = std::sqrt(w_act[r]);
    const double* u_row = u_v.data() + mu * n_vir;
    double* x_row = x_mat.data() + r * n_vir;
    for (std::size_t a = 0; a < n_vir; ++a) {
      x_row[a] = sw * u_row[a];
    }
  }

  const double eff_spec_lo = std::max(ortho_threshold, pao_spec_lo);
  std::vector<double> p_raw;
  std::size_t d = 0;
  bool used_compact_gram = (m_ao < n_vir);
  tensor::CpuSymmetricEigenResult eig_saved;
  std::vector<std::size_t> kept_saved;
  if (used_compact_gram) {
    // Compact Gram trick: eigendecompose G = X X^T [m_ao, m_ao].
    std::vector<double> gram(m_ao * m_ao, 0.0);
    tensor::cpu_gemm('N', 'T', m_ao, m_ao, n_vir, x_mat.data(), x_mat.data(), gram.data(), 1.0, 0.0,
                     plan);
    flops_acc += 2 * m_ao * m_ao * n_vir;
    for (std::size_t a = 0; a < m_ao; ++a) {
      for (std::size_t b = a + 1; b < m_ao; ++b) {
        const double s = 0.5 * (gram[a * m_ao + b] + gram[b * m_ao + a]);
        gram[a * m_ao + b] = s;
        gram[b * m_ao + a] = s;
      }
    }
    auto eig = tensor::cpu_symmetric_eigen(std::move(gram), m_ao, plan);
    if (gram_evals_out != nullptr) *gram_evals_out = eig.values;
    std::vector<std::size_t> kept;
    kept.reserve(m_ao);
    for (std::size_t k = 0; k < m_ao; ++k) {
      const bool keep =
          hard_spatial_domain ? (eig.values[k] >= pao_spec_hi) : (eig.values[k] > eff_spec_lo);
      if (keep) kept.push_back(k);
    }
    d = kept.size();
    if (d == 0) {
      d_pao_out = 0;
      p_pao_out.clear();
      p_pao_eff_out.clear();
      eps_pao_out.clear();
      if (spec_weights_out != nullptr) spec_weights_out->clear();
      if (rev_cache != nullptr) *rev_cache = SparsePaoReverseCache{};
      return;
    }
    std::vector<double> z_scaled(m_ao * d, 0.0);
    for (std::size_t col = 0; col < d; ++col) {
      const std::size_t k = kept[col];
      const double inv_s = 1.0 / std::sqrt(eig.values[k]);
      for (std::size_t r = 0; r < m_ao; ++r) {
        z_scaled[r * d + col] = eig.vectors[r * m_ao + k] * inv_s;
      }
    }
    p_raw.assign(n_vir * d, 0.0);
    tensor::cpu_gemm('T', 'N', n_vir, d, m_ao, x_mat.data(), z_scaled.data(), p_raw.data(), 1.0,
                     0.0, plan);
    flops_acc += 2 * n_vir * d * m_ao;
    eig_saved = std::move(eig);
    kept_saved = std::move(kept);
  } else {
    // Full A_ij = X^T X [n_vir, n_vir].
    std::vector<double> a_mat(n_vir * n_vir, 0.0);
    tensor::cpu_gemm('T', 'N', n_vir, n_vir, m_ao, x_mat.data(), x_mat.data(), a_mat.data(), 1.0,
                     0.0, plan);
    flops_acc += 2 * n_vir * n_vir * m_ao;
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = a + 1; b < n_vir; ++b) {
        const double s = 0.5 * (a_mat[a * n_vir + b] + a_mat[b * n_vir + a]);
        a_mat[a * n_vir + b] = s;
        a_mat[b * n_vir + a] = s;
      }
    }
    auto eig = tensor::cpu_symmetric_eigen(std::move(a_mat), n_vir, plan);
    if (gram_evals_out != nullptr) *gram_evals_out = eig.values;
    std::vector<std::size_t> kept;
    kept.reserve(n_vir);
    for (std::size_t k = 0; k < n_vir; ++k) {
      const bool keep =
          hard_spatial_domain ? (eig.values[k] >= pao_spec_hi) : (eig.values[k] > eff_spec_lo);
      if (keep) kept.push_back(k);
    }
    d = kept.size();
    if (d == 0) {
      d_pao_out = 0;
      p_pao_out.clear();
      p_pao_eff_out.clear();
      eps_pao_out.clear();
      if (spec_weights_out != nullptr) spec_weights_out->clear();
      if (rev_cache != nullptr) *rev_cache = SparsePaoReverseCache{};
      return;
    }
    p_raw.assign(n_vir * d, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t col = 0; col < d; ++col) {
        p_raw[a * d + col] = eig.vectors[a * n_vir + kept[col]];
      }
    }
    eig_saved = std::move(eig);
    kept_saved = std::move(kept);
  }

  // Smooth C2 spectral attenuation of PAO eigenmodes prior to numerical rank drop at eff_spec_lo:
  //   P_raw_att[:, col] = s_k * P_raw[:, col],  s_k = quintic_smoothstep(lambda_k, spec_lo,
  //   spec_hi) F_pao = P_raw_att^T diag(eps_vir) P_raw_att + diag((1 - s_k^2) *
  //   kSmoothExitFockShift)
  // This decouples exiting modes C2-smoothly with zero Schur-complement jump while preserving
  // O(d) invariance in degenerate eigenspaces and strict orthonormality of P_pao = P_raw * V_f.
  std::vector<double> s_pao(d, 1.0);
  bool use_att = false;
  if (!hard_spatial_domain) {
    for (std::size_t col = 0; col < d; ++col) {
      const double lam = eig_saved.values[kept_saved[col]];
      const double sk = quintic_smoothstep(lam, eff_spec_lo, pao_spec_hi);
      s_pao[col] = sk;
      if (sk < 1.0 - 1.0e-14) use_att = true;
    }
  }
  if (spec_weights_out != nullptr) *spec_weights_out = s_pao;

  std::vector<double> p_raw_att;
  const std::vector<double>& p_for_fock = use_att ? p_raw_att : p_raw;
  if (use_att) {
    p_raw_att.assign(n_vir * d, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t col = 0; col < d; ++col) {
        p_raw_att[a * d + col] = p_raw[a * d + col] * s_pao[col];
      }
    }
  }

  // Semicanonicalize attenuated F_vv inside the d-dim PAO subspace.
  std::vector<double> fp(n_vir * d, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    const double ea = f_vv_diag[a];
    for (std::size_t col = 0; col < d; ++col) {
      fp[a * d + col] = ea * p_for_fock[a * d + col];
    }
  }
  std::vector<double> f_pao(d * d, 0.0);
  tensor::cpu_gemm('T', 'N', d, d, n_vir, p_for_fock.data(), fp.data(), f_pao.data(), 1.0, 0.0,
                   plan);
  flops_acc += 2 * d * d * n_vir;
  if (use_att) {
    for (std::size_t col = 0; col < d; ++col) {
      const double sk = s_pao[col];
      f_pao[col * d + col] += (1.0 - sk * sk) * kSmoothExitFockShift;
    }
  }
  for (std::size_t a = 0; a < d; ++a) {
    for (std::size_t b = a + 1; b < d; ++b) {
      const double s = 0.5 * (f_pao[a * d + b] + f_pao[b * d + a]);
      f_pao[a * d + b] = s;
      f_pao[b * d + a] = s;
    }
  }
  auto f_eig = tensor::cpu_symmetric_eigen(std::move(f_pao), d, plan);
  p_pao_out.assign(n_vir * d, 0.0);
  tensor::cpu_gemm('N', 'N', n_vir, d, d, p_raw.data(), f_eig.vectors.data(), p_pao_out.data(), 1.0,
                   0.0, plan);
  flops_acc += 2 * n_vir * d * d;
  if (use_att) {
    p_pao_eff_out.assign(n_vir * d, 0.0);
    tensor::cpu_gemm('N', 'N', n_vir, d, d, p_raw_att.data(), f_eig.vectors.data(),
                     p_pao_eff_out.data(), 1.0, 0.0, plan);
    flops_acc += 2 * n_vir * d * d;
  } else {
    p_pao_eff_out = p_pao_out;
  }
  eps_pao_out = f_eig.values;
  d_pao_out = d;
  if (rev_cache != nullptr) {
    rev_cache->all_unit = false;
    rev_cache->used_compact_gram = used_compact_gram;
    rev_cache->use_spectral_attenuation = use_att;
    rev_cache->spec_lo = eff_spec_lo;
    rev_cache->spec_hi = pao_spec_hi;
    rev_cache->d_pao = d;
    rev_cache->act_ao = std::move(act_ao);
    rev_cache->w_act = std::move(w_act);
    rev_cache->x_mat = std::move(x_mat);
    rev_cache->gram_or_a_eig = std::move(eig_saved);
    rev_cache->kept_pao = std::move(kept_saved);
    rev_cache->s_pao = std::move(s_pao);
    rev_cache->p_raw = std::move(p_raw);
    rev_cache->p_raw_att = std::move(p_raw_att);
    rev_cache->f_eig = std::move(f_eig);
  }
}

}  // namespace

SparseDlpnoResult compute_sparse_dlpno_cpu(const core::System& obs_system,
                                           const core::System& df_aux_system,
                                           const SparseDlpnoOptions& options) {
  const auto t_total_start = Clock::now();

  const auto [pno_lo, pno_hi] =
      resolve_smooth_pno_window(options.preset, options.pno_lo, options.pno_hi);
  if (options.mode == SmoothPnoMode::StepWeight) {
    throw std::invalid_argument("SparseDlpno does not implement SmoothPnoMode::StepWeight");
  }
  if (!options.include_ccsd && options.triples_model != SmoothTriplesModel::None) {
    throw std::invalid_argument(
        "SparseDlpno requires include_ccsd=true when triples_model != None");
  }
  if (options.compute_forces && options.hard_spatial_domain) {
    throw std::invalid_argument(
        "SparseDlpno analytic forces are not supported with hard_spatial_domain=true");
  }
  if (options.compute_forces && options.enable_mp2_pno && options.hard_mp2_pno) {
    throw std::invalid_argument(
        "SparseDlpno analytic forces are not supported with hard_mp2_pno=true");
  }
  if (options.compute_forces && options.include_ccsd &&
      options.mode == SmoothPnoMode::HardPnoMp2Recovery) {
    throw std::invalid_argument(
        "SparseDlpno analytic forces are not supported with mode=HardPnoMp2Recovery");
  }
  validate_smooth_window(options.mode == SmoothPnoMode::SmoothQuintic, pno_lo, pno_hi,
                         "SmoothQuintic PNO window");
  validate_smooth_window(options.enable_pao_domain, options.pao_lo, options.pao_hi,
                         "PAO screening window");
  if (options.enable_pao_domain) {
    if (!std::isfinite(options.pao_ortho_threshold) || options.pao_ortho_threshold < 0.0 ||
        !std::isfinite(options.pao_spec_lo) || options.pao_spec_lo < 0.0 ||
        !std::isfinite(options.pao_spec_hi) ||
        options.pao_spec_hi <= std::max(options.pao_ortho_threshold, options.pao_spec_lo)) {
      throw std::invalid_argument(
          "SparseDlpno requires finite pao_ortho_threshold >= 0, pao_spec_lo >= 0, and "
          "pao_spec_hi > max(pao_ortho_threshold, pao_spec_lo)");
    }
  }
  validate_smooth_window(options.enable_mp2_pno, options.mp2_pno_lo, options.mp2_pno_hi,
                         "MP2-PNO screening window");
  validate_smooth_window(options.enable_local_fitting, options.fit_lo, options.fit_hi,
                         "local fitting screening window");
  validate_smooth_window(options.enable_pair_screening, options.pair_lo, options.pair_hi,
                         "occupied-pair screening window");
  validate_smooth_window(
      options.enable_pair_energy_screening && options.mode != SmoothPnoMode::FullCanonical,
      options.pair_energy_lo, options.pair_energy_hi, "pair-energy screening window");
  validate_smooth_window(options.triples_model != SmoothTriplesModel::None &&
                             options.enable_tno_filter &&
                             options.mode == SmoothPnoMode::SmoothQuintic,
                         options.tno_lo, options.tno_hi, "TNO screening window");
  validate_smooth_window(
      options.triples_model != SmoothTriplesModel::None && options.enable_triple_screening,
      options.triple_lo, options.triple_hi, "occupied-triple screening window");
  if (!std::isfinite(options.kappa) || options.kappa <= 0.0) {
    throw std::invalid_argument("SparseDlpno requires finite positive kappa");
  }
  if (options.enable_local_fitting &&
      (!std::isfinite(options.fit_gamma) || options.fit_gamma <= 0.0)) {
    throw std::invalid_argument("SparseDlpno requires finite fit_gamma > 0");
  }
  if (options.use_cuda) {
#if !GENERATIVEQC_HAS_CUDA
    throw std::runtime_error("SparseDlpno use_cuda=true requested in a non-CUDA build");
#endif
  }

  validate_matching_ordered_atoms(obs_system, df_aux_system);

  // Skip post-HF global b_oo/b_ov/b_vv when running standalone local MP2 with local fitting
  // enabled. RHF CPHF (compute_forces=true) still requires ref.b_can for MO Fock-response steps.
  // Global 3-index MO DF factors (b_oo/b_ov/b_vv) are ONLY built when local fitting is OFF!
  // When enable_local_fitting is ON, Stage 2 LMP2, Stage 4 CCSD, and Stage 5 triples operate
  // strictly in local auxiliary & AO/PNO spaces with zero global b_oo/b_ov/b_vv allocation.
  const bool need_global_b_mo = !options.enable_local_fitting;
  const bool build_ref_b_can = need_global_b_mo || options.compute_forces;
  // Preflight host memory budget BEFORE run_df_rhf_ref allocates 3-center DF tensors!
  const auto ao_atoms_pre = build_basis_atom_map_sparse(obs_system);
  const auto aux_atoms_pre = build_basis_atom_map_sparse(df_aux_system);
  if (options.host_memory_budget_bytes > 0) {
    const std::size_t nbf_pre = ao_atoms_pre.size();
    const std::size_t naux_pre = aux_atoms_pre.size();
    const std::size_t nbf2_pre = checked_mul_size(nbf_pre, nbf_pre, "preflight nbf^2");
    const std::size_t naux2_pre = checked_mul_size(naux_pre, naux_pre, "preflight naux^2");
    const std::size_t df3_pre = checked_mul_size(nbf2_pre, naux_pre, "preflight DF 3-center");
    // Peak inside run_df_rhf_ref: three_center + b_ao (+ b_can when need_global_b_mo),
    // metric + j_eig.vectors + w_metric + j_inv (4*naux^2),
    // SCF scratch + Pulay DIIS history (kMaxDiis=8 Fock + 8 error matrices -> 27*nbf^2).
    const std::size_t df3_mult = build_ref_b_can ? 3 : 2;
    const std::size_t scf_ws_elems = checked_mul_size(27, nbf2_pre, "preflight SCF+DIIS scratch");
    std::size_t ref_elems =
        checked_add_size(checked_mul_size(df3_mult, df3_pre, "preflight DF3"),
                         checked_add_size(checked_mul_size(4, naux2_pre, "preflight 4*naux^2"),
                                          scf_ws_elems, "preflight metric+SCF+DIIS"),
                         "preflight ref_elems");
    if (options.compute_forces) {
      // Account for coordinate-resolved 1e (S/T/V), 2c metric, and 3c derivative tensors
      // plus simultaneous Cartesian/spherical transform storage when forces are requested.
      const std::size_t ncoord_pre = checked_mul_size(3, obs_system.atoms.size(), "preflight 3N");
      const std::size_t deriv_1e_2c = checked_add_size(
          checked_mul_size(3, checked_mul_size(ncoord_pre, nbf2_pre, "1e deriv"), "3*1e deriv"),
          checked_mul_size(ncoord_pre, naux2_pre, "2c metric deriv"), "1e+2c derivs");
      const std::size_t deriv_3c = checked_mul_size(ncoord_pre, df3_pre, "3c deriv");
      std::size_t n_cart_ao = 0;
      for (const auto& sh : obs_system.shells) {
        const std::size_t l = sh.angular_momentum;
        n_cart_ao += (l + 1) * (l + 2) / 2;
      }
      std::size_t n_cart_aux = 0;
      for (const auto& sh : df_aux_system.shells) {
        const std::size_t l = sh.angular_momentum;
        n_cart_aux += (l + 1) * (l + 2) / 2;
      }
      const bool needs_cart_buf = (n_cart_ao > nbf_pre) || (n_cart_aux > naux_pre);
      const std::size_t cart_3c_deriv =
          needs_cart_buf ? checked_mul_size(
                               ncoord_pre,
                               checked_mul_size(checked_mul_size(n_cart_ao, n_cart_ao, "cart ao^2"),
                                                n_cart_aux, "cart 3c"),
                               "cart 3c deriv")
                         : 0;
      ref_elems = checked_add_size(
          ref_elems,
          checked_add_size(checked_add_size(deriv_1e_2c, deriv_3c, "deriv 1e+2c+3c"), cart_3c_deriv,
                           "deriv + cart transform"),
          "preflight ref+deriv elems");
    }
    const std::size_t ref_preflight_bytes =
        checked_mul_size(ref_elems, sizeof(double), "preflight DF-RHF bytes");
    check_host_budget(ref_preflight_bytes, options.host_memory_budget_bytes,
                      "DF-RHF reference preflight");
  }

  const auto& plan = options.linalg_plan;
  ScopedSmoothPlan scoped_plan(plan);

  SparseDlpnoResult result{};
  auto& stats = result.stats;
  auto& timing = result.timing;
  stats.cuda_device_budget_bytes = options.device_memory_budget_bytes;
  stats.cpu_reference_stages = options.compute_forces
                                   ? "df_rhf_scf,lmp2_pno_diag,pipek_mezey_cpl,cphf"
                                   : "df_rhf_scf,lmp2_pno_diag";
#if GENERATIVEQC_HAS_CUDA
  SparseCudaContextPtr sparse_cuda_ctx =
      options.use_cuda ? create_sparse_cuda_context(options.device_memory_budget_bytes) : nullptr;
  SparseCudaTelemetry fwd_cuda_tel{};
  auto flush_fwd_cuda_telemetry = [&]() {
    stats.cuda_forward_batches = fwd_cuda_tel.batches;
    stats.cuda_forward_kernels = fwd_cuda_tel.kernels;
    stats.cuda_forward_flops = fwd_cuda_tel.flops;
    stats.cuda_h2d_bytes += fwd_cuda_tel.h2d_bytes;
    stats.cuda_d2h_bytes += fwd_cuda_tel.d2h_bytes;
    stats.cuda_sync_count += fwd_cuda_tel.sync_count;
    stats.cuda_peak_device_bytes =
        std::max(stats.cuda_peak_device_bytes, fwd_cuda_tel.peak_device_bytes);
    timing.cuda_h2d_sec += fwd_cuda_tel.h2d_sec;
    timing.cuda_kernel_sec += fwd_cuda_tel.kernel_sec;
    timing.cuda_d2h_sec += fwd_cuda_tel.d2h_sec;
    timing.cuda_sync_sec += fwd_cuda_tel.sync_sec;
    if (fwd_cuda_tel.batches > 0) stats.used_cuda = true;
  };
#endif

  // ============================================================================================
  // Stage 1: Closed-shell DF-RHF reference & Pipek-Mezey active occupied localization
  // ============================================================================================
  const auto t_scf_start = Clock::now();
  SmoothPnoCcsdOptions scf_opts{};
  scf_opts.metric_relative_threshold = options.metric_relative_threshold;
  scf_opts.scf_energy_tolerance = options.scf_energy_tolerance;
  scf_opts.scf_density_tolerance = options.scf_density_tolerance;
  scf_opts.scf_max_iterations = options.scf_max_iterations;
  scf_opts.allow_scf_fp64_floor_fallback = options.allow_scf_fp64_floor_fallback;
  scf_opts.linalg_plan = plan;

  const auto ref = run_df_rhf_ref(obs_system, df_aux_system, options.compute_forces, scf_opts,
                                  /*build_canonical_b_mo=*/build_ref_b_can);
  timing.df_rhf_sec = elapsed_sec(t_scf_start, Clock::now());

  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo_full = ref.n_mo;
  const std::size_t n_occ_tot = ref.n_occ;
  const std::size_t n_vir = ref.n_vir;
  const std::size_t naux = ref.naux;
  const std::size_t n_atoms = obs_system.atoms.size();
  const std::size_t n_frz = options.n_frozen_core;
  if (n_frz >= n_occ_tot) {
    throw std::invalid_argument("SparseDlpno n_frozen_core must be < total occupied orbitals");
  }
  const std::size_t n_occ = n_occ_tot - n_frz;
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  result.hf_energy = ref.total_energy;
  result.scf_iterations = ref.iterations;
  stats.n_bf = nbf;
  stats.n_aux = naux;
  stats.n_occ_total = n_occ_tot;
  stats.n_frozen_core = n_frz;
  stats.n_act_occ = n_occ;
  stats.n_vir = n_vir;

  const auto ao_atoms = build_basis_atom_map_sparse(obs_system);
  const auto aux_atoms = build_basis_atom_map_sparse(df_aux_system);
  if (ao_atoms.size() != nbf || aux_atoms.size() != naux) {
    throw std::runtime_error("basis atom map size mismatch in SparseDlpno");
  }

  // Extract canonical active C_occ [nbf, n_occ], C_vir [nbf, n_vir], and virtual energies.
  std::vector<double> c_occ_can(nbf * n_occ, 0.0);
  std::vector<double> c_vir(nbf * n_vir, 0.0);
  std::vector<double> eps_vir(n_vir, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ_can[mu * n_occ + i] = ref.c_mo[mu * n_mo_full + (n_frz + i)];
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      c_vir[mu * n_vir + a] = ref.c_mo[mu * n_mo_full + (n_occ_tot + a)];
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    eps_vir[a] = ref.eps[n_occ_tot + a];
  }

  const auto t_loc_start = Clock::now();
  std::vector<double> u_loc(oo, 0.0);
  std::vector<double> l_occ(nbf * n_occ, 0.0);
  PipekMezeyResult pm{};
  const bool do_localize = options.localize_occupied && (n_occ > 1);
  if (do_localize) {
    pm = localize_pipek_mezey_mulliken(obs_system, c_occ_can, ref.one_e.overlap, n_occ,
                                       options.localization_tolerance,
                                       options.localization_max_sweeps, {}, plan);
    u_loc = pm.rotation;
    l_occ = pm.localized_occ;
    result.localization_sweeps = pm.sweeps;
  } else {
    for (std::size_t i = 0; i < n_occ; ++i) u_loc[i * n_occ + i] = 1.0;
    l_occ = c_occ_can;
  }

  // Localized active Fock matrix f_loc [n_mo, n_mo] (occupied block U^T diag(eps_occ) U, virtual
  // block diagonal eps_vir).
  std::vector<double> f_loc(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      double acc = 0.0;
      for (std::size_t m = 0; m < n_occ; ++m) {
        acc += u_loc[m * n_occ + i] * ref.eps[n_frz + m] * u_loc[m * n_occ + j];
      }
      f_loc[i * n_mo + j] = acc;
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    f_loc[(n_occ + a) * n_mo + (n_occ + a)] = eps_vir[a];
  }

  // SO(3)-invariant atom-summed proximity descriptors d_atom[i, A] = sum_{mu in A} (S L)_{mu, i}^2.
  std::vector<double> sl(nbf * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ref.one_e.overlap.data(), l_occ.data(), sl.data(),
                   1.0, 0.0, plan);
  stats.contraction_flops += 2 * nbf * n_occ * nbf;
  std::vector<double> d_atom(n_occ * n_atoms, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double v = sl[mu * n_occ + i];
      d_atom[i * n_atoms + atom] += v * v;
    }
  }
  timing.localization_sec = elapsed_sec(t_loc_start, Clock::now());

  // ============================================================================================
  // Stage 2: Active unique pair list, compressed PAO domains, local DF factors, & local K_ij
  // ============================================================================================
  const auto t_dom_start = Clock::now();

  // Per-orbital smooth (or hard-control) atom weights for PAO and local-fitting domains.
  std::vector<double> w_pao_i(n_occ * nbf, 1.0);
  if (options.enable_pao_domain) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
        const double dv = d_atom[i * n_atoms + atom];
        w_pao_i[i * nbf + mu] = options.hard_spatial_domain
                                    ? (dv >= options.pao_hi ? 1.0 : 0.0)
                                    : quintic_smoothstep(dv, options.pao_lo, options.pao_hi);
      }
    }
  }
  std::vector<double> w_fit_atom(n_occ * n_atoms, 1.0);
  if (options.enable_local_fitting) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        const double dv = d_atom[i * n_atoms + atom];
        w_fit_atom[i * n_atoms + atom] =
            options.hard_spatial_domain ? (dv >= options.fit_hi ? 1.0 : 0.0)
                                        : quintic_smoothstep(dv, options.fit_lo, options.fit_hi);
      }
    }
  }

  // Conservative sorted-descending inverted-atom candidate pair generator (zero false negatives
  // for every pair with s_ij > pair_lo):
  //   Choose A_sig(i) so tail R_tail(i) = sum_{A not in A_sig(i)} d[i,A] * max_k d[k,A] <= 0.25 *
  //   pair_lo. For any j with s_ij > pair_lo, the remaining sum over A_sig(i) must exceed
  //   0.75 * pair_lo, so by the pigeonhole principle at least one A in A_sig(i) satisfies
  //     d[i, A] * d[j, A] > (0.75 * pair_lo) / |A_sig(i)|.
  //   Because atom_orbs_desc[A] is sorted descending by d[j, A], each inverted-list scan exits
  //   immediately once d[j, A] < (0.74 * pair_lo) / (|A_sig(i)| * d[i, A]), pruning distant pairs
  //   with zero false negatives.
  const auto t_cand_start = Clock::now();
  // Use sparse_detail::kInvalidPair.
  std::vector<std::size_t> pair_lookup(oo, kInvalidPair);
  std::vector<std::vector<std::size_t>> occ_neighbors(n_occ);
  std::vector<SparsePair> pairs;
  const std::size_t total_unique_pairs = n_occ * (n_occ + 1) / 2;
  stats.total_unique_pairs = total_unique_pairs;
  stats.candidate_unique_pairs = total_unique_pairs;

  std::vector<double> max_d_atom(n_atoms, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t atom = 0; atom < n_atoms; ++atom) {
      max_d_atom[atom] = std::max(max_d_atom[atom], d_atom[i * n_atoms + atom]);
    }
  }
  std::vector<std::vector<std::pair<std::size_t, double>>> orb_nz_atoms(n_occ);
  std::vector<std::vector<std::pair<std::size_t, double>>> orb_sig_atoms(n_occ);
  std::vector<std::vector<std::pair<double, std::size_t>>> atom_orbs_desc(n_atoms);
  const double pair_cand_thresh = options.hard_spatial_domain ? options.pair_hi : options.pair_lo;
  const bool use_conservative_index = options.enable_pair_screening && (pair_cand_thresh > 0.0);

  if (use_conservative_index) {
    const double tail_cap = 0.25 * pair_cand_thresh;
    for (std::size_t i = 0; i < n_occ; ++i) {
      struct AtomBound {
        std::size_t atom;
        double d_val;
        double upper;
      };
      std::vector<AtomBound> entries;
      entries.reserve(n_atoms);
      double total_upper = 0.0;
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        const double dv = d_atom[i * n_atoms + atom];
        if (dv > 0.0) {
          orb_nz_atoms[i].emplace_back(atom, dv);
          atom_orbs_desc[atom].emplace_back(dv, i);
          const double up = dv * max_d_atom[atom];
          entries.push_back({atom, dv, up});
          total_upper += up;
        }
      }
      std::sort(entries.begin(), entries.end(),
                [](const AtomBound& a, const AtomBound& b) { return a.upper > b.upper; });
      double rem_tail = total_upper;
      for (const auto& e : entries) {
        if (rem_tail <= tail_cap) break;
        orb_sig_atoms[i].emplace_back(e.atom, e.d_val);
        rem_tail -= e.upper;
      }
    }
    for (std::size_t atom = 0; atom < n_atoms; ++atom) {
      std::sort(atom_orbs_desc[atom].begin(), atom_orbs_desc[atom].end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
    }
  } else {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        const double dv = d_atom[i * n_atoms + atom];
        if (dv > 0.0) orb_nz_atoms[i].emplace_back(atom, dv);
      }
    }
  }

  std::vector<std::size_t> cand_stamp(n_occ, kInvalidPair);
  std::vector<std::size_t> cand_j_list;
  cand_j_list.reserve(n_occ);
  std::size_t visited_candidates = 0;

  for (std::size_t i = 0; i < n_occ; ++i) {
    cand_j_list.clear();
    if (use_conservative_index) {
      cand_stamp[i] = i;
      cand_j_list.push_back(i);
      const std::size_t n_sig = orb_sig_atoms[i].size();
      if (n_sig > 0) {
        const double pigeon_num = (0.74 * pair_cand_thresh) / static_cast<double>(n_sig);
        for (const auto& [atom, di] : orb_sig_atoms[i]) {
          const double min_dj = pigeon_num / di;
          for (const auto& [dj, j] : atom_orbs_desc[atom]) {
            if (dj < min_dj) break;
            if (j >= i && cand_stamp[j] != i) {
              cand_stamp[j] = i;
              cand_j_list.push_back(j);
            }
          }
        }
      }
      std::sort(cand_j_list.begin(), cand_j_list.end());
    } else {
      for (std::size_t j = i; j < n_occ; ++j) cand_j_list.push_back(j);
    }

    for (std::size_t j : cand_j_list) {
      ++visited_candidates;
      double s_ij = 0.0;
      const auto& nz_list =
          (orb_nz_atoms[i].size() <= orb_nz_atoms[j].size()) ? orb_nz_atoms[i] : orb_nz_atoms[j];
      const std::size_t other = (orb_nz_atoms[i].size() <= orb_nz_atoms[j].size()) ? j : i;
      for (const auto& [atom, dv] : nz_list) {
        s_ij += dv * d_atom[other * n_atoms + atom];
      }
      const double w_ij = options.enable_pair_screening
                              ? (options.hard_spatial_domain
                                     ? (s_ij >= options.pair_hi ? 1.0 : 0.0)
                                     : quintic_smoothstep(s_ij, options.pair_lo, options.pair_hi))
                              : 1.0;
      // Diagonal pairs (i == i) are always retained so singles & orbital denominators stay well
      // defined even under aggressive pair thresholds.
      const double w_eff =
          (i == j) ? std::max(w_ij, (options.enable_pair_screening ? 0.0 : 1.0)) : w_ij;
      if (w_eff <= 0.0 && i != j) {
        continue;
      }
      const std::size_t pid = pairs.size();
      SparsePair sp{};
      sp.i = i;
      sp.j = j;
      sp.s_pair = s_ij;
      sp.w_pair = w_ij;
      pairs.push_back(std::move(sp));
      pair_lookup[i * n_occ + j] = pid;
      pair_lookup[j * n_occ + i] = pid;
      occ_neighbors[i].push_back(j);
      if (j != i) occ_neighbors[j].push_back(i);
    }
  }
  const std::size_t n_pairs = pairs.size();
  stats.visited_candidate_pairs = visited_candidates;
  stats.active_unique_pairs = n_pairs;
  stats.screened_out_pairs = total_unique_pairs - n_pairs;
  {
    std::size_t deg_sum = 0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      stats.max_occ_neighbors = std::max(stats.max_occ_neighbors, occ_neighbors[i].size());
      deg_sum += occ_neighbors[i].size();
    }
    stats.mean_occ_neighbors =
        n_occ > 0 ? static_cast<double>(deg_sum) / static_cast<double>(n_occ) : 0.0;
  }
  timing.candidate_gen_sec = elapsed_sec(t_cand_start, Clock::now());

  // Build U_v = S^{1/2} C_vir [nbf, n_vir] for compressed PAO construction (when enabled).
  std::vector<double> s_half;
  std::vector<double> u_v;
  if (options.enable_pao_domain) {
    std::vector<double> vs(nbf_sq, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const double sk = ref.s_eig.values[k] > 1.0e-14 ? std::sqrt(ref.s_eig.values[k]) : 0.0;
        vs[mu * nbf + k] = ref.s_eig.vectors[mu * nbf + k] * sk;
      }
    }
    s_half.assign(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, vs.data(), ref.s_eig.vectors.data(), s_half.data(),
                     1.0, 0.0, plan);
    u_v.assign(nbf * n_vir, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, s_half.data(), c_vir.data(), u_v.data(), 1.0, 0.0,
                     plan);
    stats.contraction_flops += 2 * nbf_sq * nbf + 2 * nbf_sq * n_vir;
  }

  // Construct only the global post-HF 3-index tensors actually required by the active path
  // (explicitly reporting remaining global setup time and memory):
  //   - Standalone local MP2 + local fitting: 0 global post-HF 3-index tensors!
  //   - Standalone local MP2 + global DF: only b_ov_by_occ (skip b_oo, b_ov, b_vv).
  //   - CCSD enabled: global b_oo/b_ov/b_vv/b_ov_by_occ until Stage 4 CCSD dressing is localized.
  const auto t_gsetup_start = Clock::now();
  const std::size_t ref_live_bytes = (ref.df.three_center.size() + ref.b_can.size() +
                                      ref.df.metric.size() + ref.one_e.overlap.size()) *
                                     sizeof(double);
  std::size_t global_setup_bytes = 0;
  std::vector<double> b_oo;
  std::vector<double> b_ov;
  std::vector<double> b_vv;
  std::vector<std::vector<double>> b_ov_by_occ;
  if (need_global_b_mo) {
    if (options.include_ccsd) {
      const std::size_t df_3idx_bytes = (naux * oo + naux * ov + naux * vv) * sizeof(double);
      const std::size_t b_ov_by_occ_bytes = naux * ov * sizeof(double);
      global_setup_bytes += df_3idx_bytes + b_ov_by_occ_bytes;
      check_host_budget(ref_live_bytes + global_setup_bytes, options.host_memory_budget_bytes,
                        "active 3-index DF factors");
      b_oo.assign(naux * oo, 0.0);
      b_ov.assign(naux * ov, 0.0);
      b_vv.assign(naux * vv, 0.0);
      std::vector<double> bo_can(oo, 0.0), tmp_oo(oo, 0.0), bov_can(ov, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = ref.b_can.data() + p * n_mo_full * n_mo_full;
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            bo_can[i * n_occ + j] = bp[(n_frz + i) * n_mo_full + (n_frz + j)];
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            bov_can[i * n_vir + a] = bp[(n_frz + i) * n_mo_full + (n_occ_tot + a)];
          }
        }
        if (do_localize) {
          tensor::cpu_gemm('N', 'N', n_occ, n_occ, n_occ, bo_can.data(), u_loc.data(),
                           tmp_oo.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_occ, u_loc.data(), tmp_oo.data(),
                           b_oo.data() + p * oo, 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, u_loc.data(), bov_can.data(),
                           b_ov.data() + p * ov, 1.0, 0.0, plan);
          stats.contraction_flops += 2 * (2 * oo * n_occ + ov * n_occ);
        } else {
          std::copy_n(bo_can.data(), oo, b_oo.data() + p * oo);
          std::copy_n(bov_can.data(), ov, b_ov.data() + p * ov);
        }
        double* bvv_p = b_vv.data() + p * vv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          std::copy_n(bp + (n_occ_tot + a) * n_mo_full + n_occ_tot, n_vir, bvv_p + a * n_vir);
        }
      }
      b_ov_by_occ.assign(n_occ, std::vector<double>(naux * n_vir, 0.0));
      for (std::size_t p = 0; p < naux; ++p) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          std::copy_n(b_ov.data() + (p * n_occ + i) * n_vir, n_vir,
                      b_ov_by_occ[i].data() + p * n_vir);
        }
      }
    } else {
      // Standalone global-DF local MP2 only needs per-occupied b_ov slices (no b_oo / b_vv).
      const std::size_t b_ov_by_occ_bytes = naux * ov * sizeof(double);
      global_setup_bytes += b_ov_by_occ_bytes;
      check_host_budget(ref_live_bytes + global_setup_bytes, options.host_memory_budget_bytes,
                        "global-DF standalone MP2 b_ov factors");
      b_ov_by_occ.assign(n_occ, std::vector<double>(naux * n_vir, 0.0));
      std::vector<double> bov_can(ov, 0.0), bov_loc(ov, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = ref.b_can.data() + p * n_mo_full * n_mo_full;
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            bov_can[i * n_vir + a] = bp[(n_frz + i) * n_mo_full + (n_occ_tot + a)];
          }
        }
        const double* src = bov_can.data();
        if (do_localize) {
          tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, u_loc.data(), bov_can.data(),
                           bov_loc.data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * ov * n_occ;
          src = bov_loc.data();
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          std::copy_n(src + i * n_vir, n_vir, b_ov_by_occ[i].data() + p * n_vir);
        }
      }
    }
  }

  // Retained-subspace metric projector is only built when the global DF metric is rank-truncated.
  const bool need_retained_sub =
      options.enable_local_fitting && !ref.j_kept.empty() && (ref.j_kept.size() < naux);
  if (need_retained_sub) {
    const std::size_t retained_sub_bytes = 2 * naux * naux * sizeof(double);
    const std::size_t retained_build_ws = 2 * naux * ref.j_kept.size() * sizeof(double);
    check_host_budget(ref_live_bytes + global_setup_bytes + retained_sub_bytes + retained_build_ws,
                      options.host_memory_budget_bytes,
                      "local-fit global retained metric subspace");
    global_setup_bytes += retained_sub_bytes;
  }
  const SparseRetainedMetricSubspace retained_sub =
      need_retained_sub ? build_sparse_retained_subspace(ref.j_eig, ref.j_kept, naux, plan)
                        : SparseRetainedMetricSubspace{};
  std::size_t base_df_bytes = ref_live_bytes + global_setup_bytes;
  stats.global_setup_bytes = global_setup_bytes;
  timing.global_setup_sec = elapsed_sec(t_gsetup_start, Clock::now());

  // Bounded local 3-center provider: builds ONLY the (auxiliary, occupied) half-transformed AO
  // blocks needed by active local-fit pairs and triples (zero global e3_ov / e3_oo allocation!).
  const auto ao_ovlp_nbrs = build_exact_ao_ovlp_nbrs(obs_system, ref.df.three_center, nbf, naux);
  LocalThreeCenterProvider local_3c(ref.df.three_center, l_occ, ao_ovlp_nbrs, nbf, n_occ, naux,
                                    options.host_memory_budget_bytes, plan);
  if (options.enable_local_fitting) {
    // Collect exact active auxiliary list per occupied orbital from active local-fit pairs.
    std::vector<std::vector<std::size_t>> stage2_req_aux(n_occ);
    std::vector<std::uint8_t> stage2_seen(n_occ * naux, 0);
    std::size_t stage2_req_entries = 0;
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      bool all_unit = true;
      std::vector<std::size_t> act_aux;
      act_aux.reserve(naux);
      for (std::size_t p = 0; p < naux; ++p) {
        const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
        const double wi = w_fit_atom[sp.i * n_atoms + atom];
        const double wj = w_fit_atom[sp.j * n_atoms + atom];
        const double w = wi + wj - wi * wj;
        if (w > 0.0) {
          act_aux.push_back(p);
          if (w < 1.0 - 1.0e-14) all_unit = false;
        } else {
          all_unit = false;
        }
      }
      if (need_global_b_mo && all_unit && act_aux.size() == naux) continue;
      for (std::size_t s : act_aux) {
        if (!stage2_seen[sp.i * naux + s]) {
          stage2_seen[sp.i * naux + s] = 1;
          stage2_req_aux[sp.i].push_back(s);
          ++stage2_req_entries;
        }
        if (sp.j != sp.i && !stage2_seen[sp.j * naux + s]) {
          stage2_seen[sp.j * naux + s] = 1;
          stage2_req_aux[sp.j].push_back(s);
          ++stage2_req_entries;
        }
      }
    }
    const std::size_t stage2_req_bytes =
        stage2_req_entries * sizeof(std::size_t) + stage2_seen.size();
    check_host_budget(base_df_bytes + stage2_req_bytes, options.host_memory_budget_bytes,
                      "Stage 2 local 3-center request list");
    local_3c.ensure_orb_aux_map(stage2_req_aux, base_df_bytes + stage2_req_bytes,
                                stats.contraction_flops);
  }

  // Build per-active-pair compressed PAO basis P_p, local fit factor L_fit[p], and exchange K_p.
  std::size_t pao_dim_sum = 0;
  std::size_t fit_dim_sum = 0;
  std::size_t pair_state_bytes = 0;
  std::size_t force_retained_bytes = 0;
  std::size_t diag_retained_bytes = 0;
  auto pao_rev_bytes = [](const SparsePaoReverseCache& c) noexcept -> std::size_t {
    return (c.w_act.size() + c.x_mat.size() + c.gram_or_a_eig.values.size() +
            c.gram_or_a_eig.vectors.size() + c.s_pao.size() + c.p_raw.size() + c.p_raw_att.size() +
            c.f_eig.values.size() + c.f_eig.vectors.size()) *
               sizeof(double) +
           (c.act_ao.size() + c.kept_pao.size()) * sizeof(std::size_t);
  };
  auto fit_rev_bytes = [](const LocalFitFactor& f) noexcept -> std::size_t {
    return (f.l_fit.size() + f.w_act.size() + f.j_act.size() + f.chol_l.size() + f.g_sub.size() +
            f.g_sqrt.size() + f.g_eig.values.size() + f.g_eig.vectors.size() +
            f.h_or_m_eig.values.size() + f.h_or_m_eig.vectors.size()) *
               sizeof(double) +
           f.active_aux.size() * sizeof(std::size_t);
  };
  std::vector<double> w_pao_ij(nbf, 1.0);
  std::vector<double> w_fit_ij(naux, 1.0);
  std::vector<std::vector<double>> diag_pao_gram_evals(options.export_pair_diagnostics ? n_pairs
                                                                                       : 0);
  std::vector<std::vector<double>> diag_pao_spec_weights(options.export_pair_diagnostics ? n_pairs
                                                                                         : 0);

  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    auto& sp = pairs[pid];
    if (options.enable_pao_domain) {
      std::vector<bool> atom_mark(n_atoms, false);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double wi = w_pao_i[sp.i * nbf + mu];
        const double wj = w_pao_i[sp.j * nbf + mu];
        w_pao_ij[mu] = wi + wj - wi * wj;
        if (w_pao_ij[mu] > 0.0) atom_mark[static_cast<std::size_t>(ao_atoms[mu])] = true;
      }
      sp.active_pao_atoms.clear();
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        if (atom_mark[atom]) sp.active_pao_atoms.push_back(atom);
      }
    }
    if (options.enable_local_fitting) {
      for (std::size_t p = 0; p < naux; ++p) {
        const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
        const double wi = w_fit_atom[sp.i * n_atoms + atom];
        const double wj = w_fit_atom[sp.j * n_atoms + atom];
        w_fit_ij[p] = wi + wj - wi * wj;
      }
    }
    // Preflight PAO basis + local-fit workspace BEFORE allocating either matrix!
    if (options.host_memory_budget_bytes > 0) {
      std::size_t m_ao_est = 0;
      if (options.enable_pao_domain) {
        for (double w : w_pao_ij) {
          if (w > 0.0) ++m_ao_est;
        }
      }
      const std::size_t d_est = options.enable_pao_domain ? std::min(m_ao_est, n_vir) : n_vir;
      std::size_t m_fit_est = naux;
      if (options.enable_local_fitting) {
        m_fit_est = 0;
        for (double w : w_fit_ij) {
          if (w > 0.0) ++m_fit_est;
        }
      }
      const std::size_t lfit_ws_mult = retained_sub.truncated ? 8 : 3;
      const std::size_t pao_diag_est =
          options.export_pair_diagnostics ? (2 * d_est * sizeof(double)) : 0;
      const std::size_t pao_build_ws =
          (n_vir * d_est + 2 * d_est * d_est + 2 * m_ao_est * m_ao_est +
           lfit_ws_mult * m_fit_est * m_fit_est) *
              sizeof(double) +
          pao_diag_est;
      check_host_budget(base_df_bytes + local_3c.storage_bytes + pair_state_bytes +
                            force_retained_bytes + diag_retained_bytes + pao_build_ws,
                        options.host_memory_budget_bytes, "compressed PAO and local-fit preflight");
    }
    build_compressed_pao_basis(
        u_v, nbf, n_vir, w_pao_ij, options.enable_pao_domain, options.pao_ortho_threshold,
        options.pao_spec_lo, options.pao_spec_hi, options.hard_spatial_domain, eps_vir, plan,
        sp.p_pao, sp.p_pao_eff, sp.eps_pao, sp.d_pao, stats.contraction_flops,
        options.compute_forces ? &sp.pao_rev : nullptr,
        options.export_pair_diagnostics ? &diag_pao_gram_evals[pid] : nullptr,
        options.export_pair_diagnostics ? &diag_pao_spec_weights[pid] : nullptr);
    if (options.export_pair_diagnostics) {
      const std::size_t pao_spec_diag_bytes =
          checked_mul_size(diag_pao_gram_evals[pid].size() + diag_pao_spec_weights[pid].size(),
                           sizeof(double), "staged PAO spectral diagnostic bytes");
      diag_retained_bytes = checked_add_size(diag_retained_bytes, pao_spec_diag_bytes,
                                             "staged PAO spectral diagnostics");
      check_host_budget(base_df_bytes + local_3c.storage_bytes + pair_state_bytes +
                            force_retained_bytes + diag_retained_bytes,
                        options.host_memory_budget_bytes, "staged PAO spectral diagnostics");
    }
    if (options.compute_forces) {
      force_retained_bytes = checked_add_size(force_retained_bytes, pao_rev_bytes(sp.pao_rev),
                                              "retained PAO reverse cache");
    }

    // Build local fitting factor transiently in Stage 2; persistent L_fit matrices are retained
    // when compute_forces is enabled, otherwise only for strong CCSD pairs in Stage 4.
    LocalFitFactor local_fit = build_local_fit_factor(
        ref.df.metric, naux, w_fit_ij, options.fit_gamma, options.enable_local_fitting,
        retained_sub, plan, /*allow_global_df_shortcut=*/need_global_b_mo,
        /*record_reverse_cache=*/options.compute_forces);
    if (options.compute_forces) {
      const std::size_t this_fit_bytes = fit_rev_bytes(local_fit);
      // Preflight before moving/retaining local_fit into sp.fit alongside live Stage 2 buffers.
      check_host_budget(base_df_bytes + local_3c.storage_bytes + pair_state_bytes +
                            force_retained_bytes + diag_retained_bytes + this_fit_bytes,
                        options.host_memory_budget_bytes, "retained local-fit reverse cache");
      sp.fit = std::move(local_fit);
      force_retained_bytes =
          checked_add_size(force_retained_bytes, this_fit_bytes, "retained local-fit cache");
    } else {
      sp.fit.use_global_df = local_fit.use_global_df;
      sp.fit.use_ref_w_metric = local_fit.use_ref_w_metric;
      sp.fit.active_aux = local_fit.active_aux;
    }

    const std::size_t d = sp.d_pao;
    const LocalFitFactor& active_fit = options.compute_forces ? sp.fit : local_fit;
    const std::size_t m_aux = active_fit.active_aux.size();
    pao_dim_sum += d;
    fit_dim_sum += m_aux;
    stats.max_pao_dim = std::max(stats.max_pao_dim, d);
    stats.max_fit_dim = std::max(stats.max_fit_dim, m_aux);

    pair_state_bytes += (2 * n_vir * d + 2 * d * d) * sizeof(double);
    check_host_budget(base_df_bytes + local_3c.storage_bytes + pair_state_bytes +
                          force_retained_bytes + diag_retained_bytes +
                          (options.compute_forces ? 0 : m_aux * m_aux * sizeof(double)),
                      options.host_memory_budget_bytes, "compressed PAO pairs");

    // Assemble local exchange integral K_p [d, d] = (i alpha | j beta) in pair's smoothly
    // attenuated PAO basis P_pao_eff = P_raw * diag(s_pao) * V_f.
    sp.k_pao.assign(d * d, 0.0);
    if (d > 0 && m_aux > 0) {
      std::vector<double> bi_p(m_aux * d, 0.0);
      std::vector<double> bj_p;
      if (active_fit.use_global_df) {
        tensor::cpu_gemm('N', 'N', naux, d, n_vir, b_ov_by_occ[sp.i].data(), sp.p_pao_eff.data(),
                         bi_p.data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * naux * d * n_vir;
        if (sp.i != sp.j) {
          bj_p.assign(naux * d, 0.0);
          tensor::cpu_gemm('N', 'N', naux, d, n_vir, b_ov_by_occ[sp.j].data(), sp.p_pao_eff.data(),
                           bj_p.data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * naux * d * n_vir;
        }
      } else {
        // Local DF: project cached half-transformed H(A_p, i/j, :) directly onto pair's attenuated
        // PAO AO basis C_pao = C_vir * P_pao_eff [nbf, d], then whiten with L_fit [m_aux, m_aux].
        std::vector<double> c_pao(nbf * d, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, d, n_vir, c_vir.data(), sp.p_pao_eff.data(), c_pao.data(),
                         1.0, 0.0, plan);
        stats.contraction_flops += 2 * nbf * d * n_vir;
        const double* l_ptr =
            active_fit.use_ref_w_metric ? ref.w_metric.data() : active_fit.l_fit.data();
        std::vector<double> ei_p;
        local_3c.project_ov(sp.i, active_fit.active_aux, c_pao, d, ei_p, stats.contraction_flops);
        tensor::cpu_gemm('N', 'N', m_aux, d, m_aux, l_ptr, ei_p.data(), bi_p.data(), 1.0, 0.0,
                         plan);
        stats.contraction_flops += 2 * m_aux * m_aux * d;
        if (sp.i != sp.j) {
          std::vector<double> ej_p;
          bj_p.assign(m_aux * d, 0.0);
          local_3c.project_ov(sp.j, active_fit.active_aux, c_pao, d, ej_p, stats.contraction_flops);
          tensor::cpu_gemm('N', 'N', m_aux, d, m_aux, l_ptr, ej_p.data(), bj_p.data(), 1.0, 0.0,
                           plan);
          stats.contraction_flops += 2 * m_aux * m_aux * d;
        }
      }
      const std::vector<double>& rhs_b = (sp.i == sp.j) ? bi_p : bj_p;
#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda) {
        SparseCudaStridedGemmBatch kbatch{};
        kbatch.trans_a = 'T';
        kbatch.trans_b = 'N';
        kbatch.n_items = 1;
        kbatch.m = d;
        kbatch.n = d;
        kbatch.k = m_aux;
        kbatch.lhs = bi_p;
        kbatch.rhs = rhs_b;
        stats.contraction_flops += run_sparse_dlpno_strided_gemm_batch_cuda(
            kbatch, options.device_memory_budget_bytes, sparse_cuda_ctx.get(), &fwd_cuda_tel);
        sp.k_pao = std::move(kbatch.out);
      } else
#endif
      {
        tensor::cpu_gemm('T', 'N', d, d, m_aux, bi_p.data(), rhs_b.data(), sp.k_pao.data(), 1.0,
                         0.0, plan);
        stats.contraction_flops += 2 * d * d * m_aux;
      }
    }
  }
  base_df_bytes += local_3c.storage_bytes;
  stats.local_3c_blocks_built = local_3c.blocks_built;
  stats.local_3c_storage_bytes = local_3c.storage_bytes;
  timing.local_3c_build_sec = local_3c.build_sec;
  stats.mean_pao_dim =
      n_pairs > 0 ? static_cast<double>(pao_dim_sum) / static_cast<double>(n_pairs) : 0.0;
  stats.mean_fit_dim =
      n_pairs > 0 ? static_cast<double>(fit_dim_sum) / static_cast<double>(n_pairs) : 0.0;
  stats.peak_pair_state_bytes = std::max(stats.peak_pair_state_bytes, pair_state_bytes);
  timing.domain_and_fit_sec = elapsed_sec(t_dom_start, Clock::now());

  // ============================================================================================
  // Stage 3: Sparse iterative LMP2 in compressed PAO basis + PNO compression + MP2-PNO recovery
  // ============================================================================================
  const auto t_lmp2_start = Clock::now();

  // Initialize semi-canonical diagonal MP2 guess in each active pair's PAO basis.
  std::size_t lmp2_packed_len = 0;
  std::vector<std::size_t> lmp2_offsets(n_pairs, 0);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    auto& sp = pairs[pid];
    lmp2_offsets[pid] = lmp2_packed_len;
    const std::size_t d = sp.d_pao;
    lmp2_packed_len += d * d;
    sp.t0_pao.assign(d * d, 0.0);
    const double fii = f_loc[sp.i * n_mo + sp.i];
    const double fjj = f_loc[sp.j * n_mo + sp.j];
    for (std::size_t a = 0; a < d; ++a) {
      for (std::size_t b = 0; b < d; ++b) {
        const double denom = sp.eps_pao[a] + sp.eps_pao[b] - fii - fjj;
        sp.t0_pao[a * d + b] = -sp.k_pao[a * d + b] / denom;
      }
    }
  }

  // Check if occupied Fock block has significant off-diagonal couplings (always true after PM
  // localization when n_occ > 1; zero in canonical orbital control).
  double max_f_offdiag = 0.0;
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      if (i != j) max_f_offdiag = std::max(max_f_offdiag, std::abs(f_loc[i * n_mo + j]));
    }
  }

  if (max_f_offdiag > 1.0e-14 && lmp2_packed_len > 0) {
    // Exact 1-orbital-slice BLAS-3 LMP2 coupling: for each fixed orbital m, lift T(k, m) for
    // active neighbors k in N(m) into O(deg(m) * V^2) scratch (never O^2 V^2!), apply off-diagonal
    // f_oo in a single BLAS-3 DGEMM, and project back once per pair (n, m).
    std::size_t max_deg = 0;
    for (std::size_t m = 0; m < n_occ; ++m) max_deg = std::max(max_deg, occ_neighbors[m].size());
    const std::size_t lmp2_vec_bytes = lmp2_packed_len * sizeof(double);
    const std::size_t lmp2_slice_bytes =
        (max_deg > 1) ? checked_mul_size(2 * max_deg, vv * sizeof(double), "LMP2 orbital slices")
                      : 0;
    // Also account for f_sub [max_deg, max_deg], tmp [V, max_pao_dim], and proj [max_pao_dim^2].
    const std::size_t lmp2_inner_scratch = (max_deg > 1)
                                               ? (max_deg * max_deg + n_vir * stats.max_pao_dim +
                                                  stats.max_pao_dim * stats.max_pao_dim) *
                                                     sizeof(double)
                                               : 0;
    const std::size_t lmp2_base_live = checked_add_size(
        checked_add_size(base_df_bytes + force_retained_bytes, pair_state_bytes,
                         "LMP2 base+force+pairs"),
        checked_add_size(
            3 * lmp2_vec_bytes,
            checked_add_size(lmp2_slice_bytes, lmp2_inner_scratch, "LMP2 slices+inner"),
            "LMP2 res/packed/slices"),
        "LMP2 live working set");
    check_host_budget(lmp2_base_live, options.host_memory_budget_bytes,
                      "LMP2 streamed slices and residuals");

    std::size_t max_lmp2_diis = 8;
    if (options.host_memory_budget_bytes > 0 && lmp2_vec_bytes > 0) {
      const std::size_t avail = options.host_memory_budget_bytes - lmp2_base_live;
      max_lmp2_diis = std::min<std::size_t>(max_lmp2_diis, avail / (2 * lmp2_vec_bytes));
    }
    std::vector<std::vector<double>> diis_vecs, diis_errs;
    std::vector<double> empty_v;
    bool converged = false;

    std::vector<std::vector<double>> res_pairs(n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      res_pairs[pid].assign(pairs[pid].d_pao * pairs[pid].d_pao, 0.0);
    }

    // Precompute compact AO-basis PAO representations for O(N) LMP2 off-diagonal Fock coupling
    // (C_pao = C_vir * P_pao_eff, SC_pao = S_ao * C_pao => SC_pao^T * C_pao == P_pao^T * P_pao!).
    std::vector<std::vector<double>> c_pao_lmp2(options.enable_pao_domain ? n_pairs : 0);
    std::vector<std::vector<double>> sc_pao_lmp2(options.enable_pao_domain ? n_pairs : 0);
    std::vector<std::vector<std::size_t>> ao_m_lmp2(options.enable_pao_domain ? n_occ : 0);
    if (options.enable_pao_domain) {
      std::vector<std::vector<std::size_t>> ao_pao(n_pairs);
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;
        c_pao_lmp2[pid].assign(nbf * d, 0.0);
        sc_pao_lmp2[pid].assign(nbf * d, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, d, n_vir, c_vir.data(), sp.p_pao_eff.data(),
                         c_pao_lmp2[pid].data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nbf, d, nbf, ref.one_e.overlap.data(), c_pao_lmp2[pid].data(),
                         sc_pao_lmp2[pid].data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * nbf * d * (n_vir + nbf);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          double rmax = 0.0;
          for (std::size_t a = 0; a < d; ++a)
            rmax = std::max(rmax, std::abs(c_pao_lmp2[pid][mu * d + a]));
          if (rmax > 1.0e-13) ao_pao[pid].push_back(mu);
        }
      }
      for (std::size_t m = 0; m < n_occ; ++m) {
        std::vector<unsigned char> mark(nbf, 0);
        for (std::size_t k : occ_neighbors[m]) {
          const std::size_t qid = pair_lookup[k * n_occ + m];
          if (qid == kInvalidPair) continue;
          for (std::size_t mu : ao_pao[qid]) mark[mu] = 1;
        }
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          if (mark[mu]) ao_m_lmp2[m].push_back(mu);
        }
      }
    }

    for (std::size_t iter = 1; iter <= options.lmp2_max_iterations; ++iter) {
      // 1) Diagonal PAO part: K_ij + (eps_a + eps_b - f_ii - f_jj) T_ij.
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;
        const double fii = f_loc[sp.i * n_mo + sp.i];
        const double fjj = f_loc[sp.j * n_mo + sp.j];
        auto& res = res_pairs[pid];
        for (std::size_t a = 0; a < d; ++a) {
          for (std::size_t b = 0; b < d; ++b) {
            const std::size_t idx = a * d + b;
            res[idx] = sp.k_pao[idx] + (sp.eps_pao[a] + sp.eps_pao[b] - fii - fjj) * sp.t0_pao[idx];
          }
        }
      }

      // 2) Off-diagonal occupied Fock coupling streamed one fixed orbital m at a time.
      for (std::size_t m = 0; m < n_occ; ++m) {
        const auto& nbrs = occ_neighbors[m];
        const std::size_t deg = nbrs.size();
        if (deg <= 1) continue;

        const bool use_ao_m =
            options.enable_pao_domain && !ao_m_lmp2[m].empty() && ao_m_lmp2[m].size() < n_vir;
        const std::size_t dim_l = use_ao_m ? ao_m_lmp2[m].size() : n_vir;
        const std::size_t dim2 = dim_l * dim_l;

        // Lift T_dir(k, m) into compact ao_m x ao_m (O(1) on saturated chains!) or V x V.
        std::vector<double> t_slice(deg * dim2, 0.0);
        for (std::size_t ki = 0; ki < deg; ++ki) {
          const std::size_t k = nbrs[ki];
          const std::size_t qid = pair_lookup[k * n_occ + m];
          if (qid == kInvalidPair) continue;
          const auto& sq = pairs[qid];
          const std::size_t dq = sq.d_pao;
          if (dq == 0) continue;
          // Weight off-diagonal occupied Fock coupling by sq.w_pair so a screened pair's
          // influence on neighbor residuals vanishes C2-smoothly as s_km -> pair_lo+.
          const double w_coup = options.enable_pair_screening ? sq.w_pair : 1.0;
          if (w_coup <= 0.0) continue;
          std::vector<double> basis_sub;
          const double* basis_ptr = sq.p_pao_eff.data();
          if (use_ao_m) {
            basis_sub.assign(dim_l * dq, 0.0);
            const auto& ao_m = ao_m_lmp2[m];
            for (std::size_t u = 0; u < dim_l; ++u) {
              std::copy_n(c_pao_lmp2[qid].data() + ao_m[u] * dq, dq, basis_sub.data() + u * dq);
            }
            basis_ptr = basis_sub.data();
          }
          std::vector<double> tmp(dim_l * dq, 0.0);
          const char tr_t = (k <= m) ? 'N' : 'T';
          tensor::cpu_gemm('N', tr_t, dim_l, dq, dq, basis_ptr, sq.t0_pao.data(), tmp.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'T', dim_l, dim_l, dq, tmp.data(), basis_ptr,
                           t_slice.data() + ki * dim2, w_coup, 0.0, plan);
          stats.contraction_flops += 2 * (dim_l * dq * dq + dim2 * dq);
        }

        // Build off-diagonal Fock block f_sub[ni, ki] = (n != k) ? f_loc[n, k] : 0.
        std::vector<double> f_sub(deg * deg, 0.0);
        for (std::size_t ni = 0; ni < deg; ++ni) {
          const std::size_t n = nbrs[ni];
          for (std::size_t ki = 0; ki < deg; ++ki) {
            const std::size_t k = nbrs[ki];
            if (n != k) f_sub[ni * deg + ki] = f_loc[n * n_mo + k];
          }
        }
        std::vector<double> ft_slice(deg * dim2, 0.0);
        tensor::cpu_gemm('N', 'N', deg, dim2, deg, f_sub.data(), t_slice.data(), ft_slice.data(),
                         1.0, 0.0, plan);
        stats.contraction_flops += 2 * deg * deg * dim2;

        // Project back once per active pair (n, m):
        //   n <= m -> subtract C into res[n, m] (-sum_{k!=i} f_ik T_kj)
        //   n >= m -> subtract C^T into res[m, n] (-sum_{k!=j} f_jk T_ik).
        for (std::size_t ni = 0; ni < deg; ++ni) {
          const std::size_t n = nbrs[ni];
          const std::size_t pid = pair_lookup[n * n_occ + m];
          if (pid == kInvalidPair) continue;
          const auto& sp = pairs[pid];
          const std::size_t d = sp.d_pao;
          if (d == 0) continue;
          std::vector<double> proj_basis;
          const double* proj_ptr = sp.p_pao_eff.data();
          if (use_ao_m) {
            proj_basis.assign(dim_l * d, 0.0);
            const auto& ao_m = ao_m_lmp2[m];
            for (std::size_t u = 0; u < dim_l; ++u) {
              std::copy_n(sc_pao_lmp2[pid].data() + ao_m[u] * d, d, proj_basis.data() + u * d);
            }
            proj_ptr = proj_basis.data();
          }
          std::vector<double> tmp(dim_l * d, 0.0), proj(d * d, 0.0);
          tensor::cpu_gemm('N', 'N', dim_l, d, dim_l, ft_slice.data() + ni * dim2, proj_ptr,
                           tmp.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', d, d, dim_l, proj_ptr, tmp.data(), proj.data(), 1.0, 0.0,
                           plan);
          stats.contraction_flops += 2 * (dim2 * d + dim_l * d * d);

          auto& res = res_pairs[pid];
          if (n <= m) {
            for (std::size_t idx = 0; idx < d * d; ++idx) res[idx] -= proj[idx];
          }
          if (n >= m) {
            for (std::size_t a = 0; a < d; ++a) {
              for (std::size_t b = 0; b < d; ++b) {
                res[a * d + b] -= proj[b * d + a];
              }
            }
          }
        }
      }

      // 3) Precondition & pack for Pulay DIIS.
      double res_sq = 0.0;
      std::vector<double> dt_packed(lmp2_packed_len, 0.0);
      std::vector<double> t_packed(lmp2_packed_len, 0.0);
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;
        auto& res = res_pairs[pid];
        if (sp.i == sp.j) {
          for (std::size_t a = 0; a < d; ++a) {
            for (std::size_t b = a + 1; b < d; ++b) {
              const double s = 0.5 * (res[a * d + b] + res[b * d + a]);
              res[a * d + b] = s;
              res[b * d + a] = s;
            }
          }
        }
        const double fii = f_loc[sp.i * n_mo + sp.i];
        const double fjj = f_loc[sp.j * n_mo + sp.j];
        const std::size_t off = lmp2_offsets[pid];
        for (std::size_t a = 0; a < d; ++a) {
          for (std::size_t b = 0; b < d; ++b) {
            const std::size_t idx = a * d + b;
            res_sq += res[idx] * res[idx];
            const double denom = sp.eps_pao[a] + sp.eps_pao[b] - fii - fjj;
            const double dt = -res[idx] / denom;
            dt_packed[off + idx] = dt;
            t_packed[off + idx] = sp.t0_pao[idx] + dt;
          }
        }
      }

      result.lmp2_iterations = iter;
      const double rms = std::sqrt(res_sq / static_cast<double>(lmp2_packed_len));
      if (rms < options.lmp2_tolerance) {
        converged = true;
        break;
      }

      if (max_lmp2_diis > 0) {
        if (diis_vecs.size() == max_lmp2_diis) {
          diis_vecs.erase(diis_vecs.begin());
          diis_errs.erase(diis_errs.begin());
        }
        diis_vecs.push_back(t_packed);
        diis_errs.push_back(std::move(dt_packed));
        extrapolate_pulay_diis(diis_vecs, diis_errs, t_packed, empty_v, lmp2_packed_len, 0);
      }

      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;
        std::copy_n(t_packed.data() + lmp2_offsets[pid], d * d, sp.t0_pao.data());
      }
    }
    if (!converged) {
      throw std::runtime_error("SparseDlpno iterative LMP2 failed to converge");
    }
  } else {
    result.lmp2_iterations = 1;
  }

  // Evaluate LMP2 correlation energy and build compressed PNO basis Q_p [V, r_p] per active pair
  // by eigendecomposing the compact d_p x d_p pair density D_p = (T~^T T + T T~^T) / (1 + delta).
  double e_mp2_total = 0.0;
  double e_mp2_retained = 0.0;
  std::size_t pno_rank_sum = 0;
  std::size_t pno_state_bytes = 0;
  std::size_t remaining_pao_bytes = pair_state_bytes;

  if (options.export_pair_diagnostics) {
    result.pair_diagnostics.reserve(n_pairs);
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    auto& sp = pairs[pid];
    const std::size_t d = sp.d_pao;
    const std::size_t this_pao_bytes = (2 * n_vir * d + 2 * d * d) * sizeof(double);
    const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
    if (d == 0) {
      sp.w_cc_pair = 0.0;
      if (options.export_pair_diagnostics) {
        const std::size_t this_diag_bytes =
            checked_mul_size(sp.active_pao_atoms.size() + sp.fit.active_aux.size(),
                             sizeof(std::size_t), "zero-rank pair diagnostic index bytes");
        check_host_budget(
            checked_add_size(
                base_df_bytes + remaining_pao_bytes + pno_state_bytes + force_retained_bytes,
                checked_add_size(diag_retained_bytes, this_diag_bytes, "retained diagnostics"),
                "zero-rank pair diagnostic export"),
            options.host_memory_budget_bytes, "pair diagnostics export");
        SparsePairDiagnostic diag{};
        diag.i = sp.i;
        diag.j = sp.j;
        diag.w_pair = sp.w_pair;
        diag.w_cc_pair = 0.0;
        diag.d_pao = 0;
        diag.m_fit = sp.fit.active_aux.size();
        diag.r_pno = 0;
        diag.use_global_df = sp.fit.use_global_df;
        diag.is_weak_mp2_only = true;
        diag.active_pao_atoms = sp.active_pao_atoms;
        diag.active_fit_aux = sp.fit.active_aux;
        diag.pao_gram_eigenvalues = std::move(diag_pao_gram_evals[pid]);
        diag.pao_spec_weights = std::move(diag_pao_spec_weights[pid]);
        result.pair_diagnostics.push_back(std::move(diag));
        diag_retained_bytes =
            checked_add_size(diag_retained_bytes, this_diag_bytes, "retained diagnostics");
      }
      continue;
    }

    // Preflight pair-density & LAPACKE_dsyevd workspace (t_tilde + d_pao + dsyevd real/int ws)
    // BEFORE allocating t_tilde / d_pao while PAO blocks remain live.
    const std::size_t pno_eig_ws_bytes =
        (4 * d * d + 6 * d + 1) * sizeof(double) + (5 * d + 3) * sizeof(int);
    check_host_budget(base_df_bytes + remaining_pao_bytes + pno_state_bytes + force_retained_bytes +
                          diag_retained_bytes + pno_eig_ws_bytes,
                      options.host_memory_budget_bytes, "PNO density eigensolve");

    // Spin-adapted LMP2 amplitudes T_tilde = 2 T0 - T0^T.
    std::vector<double> t_tilde(d * d, 0.0);
    for (std::size_t a = 0; a < d; ++a) {
      for (std::size_t b = 0; b < d; ++b) {
        t_tilde[a * d + b] = 2.0 * sp.t0_pao[a * d + b] - sp.t0_pao[b * d + a];
      }
    }

    // Helper to build and eigendecompose pair density D_pao = (T~^T T + T T~^T) / (1 + delta_ij).
    auto compute_pair_density_eig = [&]() -> tensor::CpuSymmetricEigenResult {
      std::vector<double> d_pao(d * d, 0.0);
      const double scale = (sp.i == sp.j) ? 0.5 : 1.0;
      tensor::cpu_gemm('T', 'N', d, d, d, t_tilde.data(), sp.t0_pao.data(), d_pao.data(), scale,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', d, d, d, sp.t0_pao.data(), t_tilde.data(), d_pao.data(), scale,
                       1.0, plan);
      stats.contraction_flops += 4 * d * d * d;
      for (std::size_t a = 0; a < d; ++a) {
        for (std::size_t b = a + 1; b < d; ++b) {
          const double s = 0.5 * (d_pao[a * d + b] + d_pao[b * d + a]);
          d_pao[a * d + b] = s;
          d_pao[b * d + a] = s;
        }
      }
      return tensor::cpu_symmetric_eigen(std::move(d_pao), d, plan);
    };

    // Pair MP2 energy: either independent MP2-PNO spectral filter W_mp2 T0 W_mp2 or full PAO space.
    tensor::CpuSymmetricEigenResult eig;
    bool have_pno_eig = false;
    double e_pao = 0.0;
    if (options.enable_mp2_pno) {
      eig = compute_pair_density_eig();
      have_pno_eig = true;
      sp.mp2_w_pno.assign(d, 0.0);
      for (std::size_t k = 0; k < d; ++k) {
        const double occ_n = std::max(0.0, eig.values[k]);
        sp.mp2_w_pno[k] = options.hard_mp2_pno
                              ? (occ_n >= options.mp2_pno_hi ? 1.0 : 0.0)
                              : quintic_smoothstep(occ_n, options.mp2_pno_lo, options.mp2_pno_hi);
      }
      std::vector<double> tmp(d * d, 0.0), t0_hat(d * d, 0.0), k_hat(d * d, 0.0);
      tensor::cpu_gemm('N', 'N', d, d, d, sp.t0_pao.data(), eig.vectors.data(), tmp.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('T', 'N', d, d, d, eig.vectors.data(), tmp.data(), t0_hat.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', d, d, d, sp.k_pao.data(), eig.vectors.data(), tmp.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', d, d, d, eig.vectors.data(), tmp.data(), k_hat.data(), 1.0, 0.0,
                       plan);
      stats.contraction_flops += 8 * d * d * d;
      for (std::size_t p = 0; p < d; ++p) {
        const double wp = sp.mp2_w_pno[p];
        if (wp == 0.0) continue;
        for (std::size_t q = 0; q < d; ++q) {
          const double wq = sp.mp2_w_pno[q];
          if (wq == 0.0) continue;
          const double u_pq = 2.0 * t0_hat[p * d + q] - t0_hat[q * d + p];
          e_pao += (wp * wq) * u_pq * k_hat[p * d + q];
        }
      }
    } else {
      for (std::size_t a = 0; a < d; ++a) {
        for (std::size_t b = 0; b < d; ++b) {
          e_pao += t_tilde[a * d + b] * sp.k_pao[a * d + b];
        }
      }
    }
    sp.mp2_pair_energy_pao = mult * sp.w_pair * e_pao;
    e_mp2_total += sp.mp2_pair_energy_pao;

    // Smooth C2 MP2 pair-energy screening (DLPNO T_CutPairs analogue):
    // Weak pairs (|E_MP2(i, j)| <= pair_energy_lo) retain 100% of their LMP2 dispersion energy
    // in mp2_pno_recovery_energy and are excluded from coupled CCSD and triples contractions.
    const bool use_e_screen =
        options.enable_pair_energy_screening && (options.mode != SmoothPnoMode::FullCanonical);
    const double w_e =
        (!use_e_screen || sp.i == sp.j)
            ? 1.0
            : (options.hard_spatial_domain
                   ? (std::abs(sp.mp2_pair_energy_pao) >= options.pair_energy_hi ? 1.0 : 0.0)
                   : quintic_smoothstep(std::abs(sp.mp2_pair_energy_pao), options.pair_energy_lo,
                                        options.pair_energy_hi));
    sp.w_e_screen = w_e;
    sp.w_cc_pair = sp.w_pair * w_e;
    if (sp.w_cc_pair <= 0.0 && sp.i != sp.j) {
      sp.r_pno = 0;
      ++stats.weak_mp2_pairs;
      if (options.compute_forces && have_pno_eig) {
        const std::size_t pno_rev_b = (eig.values.size() + eig.vectors.size()) * sizeof(double);
        check_host_budget(base_df_bytes + remaining_pao_bytes + pno_state_bytes +
                              force_retained_bytes + diag_retained_bytes + pno_rev_b,
                          options.host_memory_budget_bytes, "retained MP2-PNO eigensystem cache");
        sp.pno_d_eig = eig;
        force_retained_bytes =
            checked_add_size(force_retained_bytes, pno_rev_b, "retained MP2-PNO reverse cache");
      }
      if (options.export_pair_diagnostics) {
        const std::size_t this_diag_bytes = checked_add_size(
            checked_mul_size(sp.p_pao.size() + sp.k_pao.size() + sp.t0_pao.size() +
                                 eig.values.size() + sp.mp2_w_pno.size(),
                             sizeof(double), "weak pair diagnostic bytes"),
            checked_mul_size(sp.active_pao_atoms.size() + sp.fit.active_aux.size(),
                             sizeof(std::size_t), "weak pair diagnostic index bytes"),
            "weak pair diagnostic total bytes");
        check_host_budget(
            checked_add_size(
                base_df_bytes + remaining_pao_bytes + pno_state_bytes + force_retained_bytes,
                checked_add_size(diag_retained_bytes, this_diag_bytes, "retained diagnostics"),
                "weak pair diagnostic export"),
            options.host_memory_budget_bytes, "pair diagnostics export");
        SparsePairDiagnostic diag{};
        diag.i = sp.i;
        diag.j = sp.j;
        diag.w_pair = sp.w_pair;
        diag.w_cc_pair = sp.w_cc_pair;
        diag.d_pao = d;
        diag.m_fit = sp.fit.active_aux.size();
        diag.r_pno = 0;
        diag.use_global_df = sp.fit.use_global_df;
        diag.is_weak_mp2_only = true;
        diag.active_pao_atoms = sp.active_pao_atoms;
        diag.active_fit_aux = sp.fit.active_aux;
        diag.p_pao = sp.p_pao;
        diag.pao_gram_eigenvalues = std::move(diag_pao_gram_evals[pid]);
        diag.pao_spec_weights = std::move(diag_pao_spec_weights[pid]);
        diag.k_pao = sp.k_pao;
        diag.t0_pao = sp.t0_pao;
        if (have_pno_eig) diag.raw_pno_occ = eig.values;
        diag.mp2_w_pno = sp.mp2_w_pno;
        diag.mp2_pair_energy_pao = sp.mp2_pair_energy_pao;
        diag.mp2_pair_energy_pno = 0.0;
        result.pair_diagnostics.push_back(std::move(diag));
        diag_retained_bytes =
            checked_add_size(diag_retained_bytes, this_diag_bytes, "retained diagnostics");
      }
      if (!options.compute_forces) {
        sp.p_pao.clear();
        sp.p_pao.shrink_to_fit();
        sp.p_pao_eff.clear();
        sp.p_pao_eff.shrink_to_fit();
        sp.eps_pao.clear();
        sp.eps_pao.shrink_to_fit();
        sp.k_pao.clear();
        sp.k_pao.shrink_to_fit();
        sp.t0_pao.clear();
        sp.t0_pao.shrink_to_fit();
        if (remaining_pao_bytes >= this_pao_bytes) remaining_pao_bytes -= this_pao_bytes;
      }
      continue;
    }

    // Pair natural orbital density in PAO basis [d, d]:
    //   D_pao = (T_tilde^T T + T T_tilde^T) / (1 + delta_{ij}).
    if (!have_pno_eig) {
      eig = compute_pair_density_eig();
      have_pno_eig = true;
    }

    // Select active PNOs with w_pno > zero_weight_threshold (or all d modes in FullCanonical).
    std::vector<std::size_t> kept_cols;
    kept_cols.reserve(d);
    sp.pno_occ.clear();
    sp.w_pno.clear();
    for (std::size_t k = 0; k < d; ++k) {
      const double occ_n = std::max(0.0, eig.values[k]);
      double w = 1.0;
      if (options.mode == SmoothPnoMode::FullCanonical) {
        w = 1.0;
      } else if (options.mode == SmoothPnoMode::SmoothQuintic) {
        w = quintic_smoothstep(occ_n, pno_lo, pno_hi);
      } else {
        w = (occ_n >= pno_hi) ? 1.0 : 0.0;
      }
      if (options.mode == SmoothPnoMode::FullCanonical || w > options.zero_weight_threshold) {
        kept_cols.push_back(k);
        sp.pno_occ.push_back(occ_n);
        sp.w_pno.push_back(w);
      }
    }
    // Always keep at least 1 PNO for diagonal pairs if d > 0 so singles preconditioning is valid.
    if (kept_cols.empty() && sp.i == sp.j && d > 0) {
      const std::size_t k = d - 1;
      kept_cols.push_back(k);
      sp.pno_occ.push_back(std::max(0.0, eig.values[k]));
      sp.w_pno.push_back(options.mode == SmoothPnoMode::SmoothQuintic
                             ? quintic_smoothstep(std::max(0.0, eig.values[k]), pno_lo, pno_hi)
                             : 0.0);
    }

    const std::size_t r = kept_cols.size();
    sp.r_pno = r;
    pno_rank_sum += r;
    stats.max_pno_rank = std::max(stats.max_pno_rank, r);

    if (r > 0) {
      // Reserve PNO block + transient projection workspace + still-live t_tilde & eig.vectors
      // BEFORE allocating while current and unprocessed PAO blocks remain live.
      const std::size_t new_pno_bytes = (n_vir * r + 3 * r * r) * sizeof(double);
      const std::size_t compact_ws_bytes = (2 * d * r + 2 * d * d) * sizeof(double);
      check_host_budget(base_df_bytes + remaining_pao_bytes + pno_state_bytes +
                            force_retained_bytes + diag_retained_bytes + new_pno_bytes +
                            compact_ws_bytes,
                        options.host_memory_budget_bytes, "PNO compaction");
      std::vector<double> u_keep(d * r, 0.0);
      for (std::size_t a = 0; a < d; ++a) {
        for (std::size_t col = 0; col < r; ++col) {
          u_keep[a * r + col] = eig.vectors[a * d + kept_cols[col]];
        }
      }
      // Q_p = P_p * U_keep [V, r].
      sp.q_pno.assign(n_vir * r, 0.0);
      tensor::cpu_gemm('N', 'N', n_vir, r, d, sp.p_pao.data(), u_keep.data(), sp.q_pno.data(), 1.0,
                       0.0, plan);
      stats.contraction_flops += 2 * n_vir * r * d;

      // Project K_p and T0_p into PNO basis: M_pno = U_keep^T * M_pao * U_keep [r, r].
      std::vector<double> tmp(d * r, 0.0);
      sp.k_pno.assign(r * r, 0.0);
      tensor::cpu_gemm('N', 'N', d, r, d, sp.k_pao.data(), u_keep.data(), tmp.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', r, r, d, u_keep.data(), tmp.data(), sp.k_pno.data(), 1.0, 0.0,
                       plan);

      sp.t0_pno.assign(r * r, 0.0);
      tensor::cpu_gemm('N', 'N', d, r, d, sp.t0_pao.data(), u_keep.data(), tmp.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', r, r, d, u_keep.data(), tmp.data(), sp.t0_pno.data(), 1.0, 0.0,
                       plan);
      stats.contraction_flops += 4 * (d * d * r + d * r * r);

      // Diagonal F_vv expectation in PNO basis for Jacobi preconditioning.
      sp.eps_pno.assign(r, 0.0);
      for (std::size_t col = 0; col < r; ++col) {
        double e_col = 0.0;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double qv = sp.q_pno[a * r + col];
          e_col += qv * qv * eps_vir[a];
        }
        sp.eps_pno[col] = e_col;
      }

      // Retained-PNO MP2 energy for exact MP2-PNO recovery accounting.
      double e_pno = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          e_pno += (2.0 * sp.t0_pno[a * r + b] - sp.t0_pno[b * r + a]) * sp.k_pno[a * r + b];
        }
      }
      sp.mp2_pair_energy_pno = mult * sp.w_pair * e_pno;
      e_mp2_retained += sp.mp2_pair_energy_pno;
      sp.t2_pno = sp.t0_pno;

      pno_state_bytes += (n_vir * r + 3 * r * r) * sizeof(double);
      if (options.compute_forces) {
        const std::size_t pno_rev_b =
            (eig.values.size() + eig.vectors.size() + u_keep.size()) * sizeof(double) +
            kept_cols.size() * sizeof(std::size_t);
        check_host_budget(base_df_bytes + remaining_pao_bytes + pno_state_bytes +
                              force_retained_bytes + diag_retained_bytes + pno_rev_b,
                          options.host_memory_budget_bytes, "retained PNO eigensystem cache");
        sp.pno_d_eig = eig;
        sp.pno_kept_cols = std::move(kept_cols);
        sp.pno_u_keep = std::move(u_keep);
        force_retained_bytes =
            checked_add_size(force_retained_bytes, pno_rev_b, "retained PNO reverse cache");
      }
    } else if (options.compute_forces && options.enable_mp2_pno) {
      const std::size_t pno_rev_b = (eig.values.size() + eig.vectors.size()) * sizeof(double);
      check_host_budget(base_df_bytes + remaining_pao_bytes + pno_state_bytes +
                            force_retained_bytes + diag_retained_bytes + pno_rev_b,
                        options.host_memory_budget_bytes, "retained MP2-PNO eigensystem cache");
      sp.pno_d_eig = eig;
      force_retained_bytes =
          checked_add_size(force_retained_bytes, pno_rev_b, "retained MP2-PNO reverse cache");
    }

    if (options.export_pair_diagnostics) {
      const std::size_t this_diag_bytes =
          checked_add_size(checked_mul_size(sp.p_pao.size() + sp.k_pao.size() + sp.t0_pao.size() +
                                                eig.values.size() + sp.mp2_w_pno.size() +
                                                sp.pno_occ.size() + sp.w_pno.size(),
                                            sizeof(double), "pair diagnostic bytes"),
                           checked_mul_size(sp.active_pao_atoms.size() + sp.fit.active_aux.size(),
                                            sizeof(std::size_t), "pair diagnostic index bytes"),
                           "pair diagnostic total bytes");
      check_host_budget(
          checked_add_size(
              base_df_bytes + remaining_pao_bytes + pno_state_bytes + force_retained_bytes,
              checked_add_size(diag_retained_bytes, this_diag_bytes, "retained diagnostics"),
              "pair diagnostic export"),
          options.host_memory_budget_bytes, "pair diagnostics export");
      SparsePairDiagnostic diag{};
      diag.i = sp.i;
      diag.j = sp.j;
      diag.w_pair = sp.w_pair;
      diag.w_cc_pair = sp.w_cc_pair;
      diag.d_pao = d;
      diag.m_fit = sp.fit.active_aux.size();
      diag.r_pno = sp.r_pno;
      diag.use_global_df = sp.fit.use_global_df;
      diag.is_weak_mp2_only = (sp.r_pno == 0);
      diag.active_pao_atoms = sp.active_pao_atoms;
      diag.active_fit_aux = sp.fit.active_aux;
      diag.p_pao = sp.p_pao;
      diag.pao_gram_eigenvalues = std::move(diag_pao_gram_evals[pid]);
      diag.pao_spec_weights = std::move(diag_pao_spec_weights[pid]);
      diag.k_pao = sp.k_pao;
      diag.t0_pao = sp.t0_pao;
      diag.raw_pno_occ = eig.values;
      diag.mp2_w_pno = sp.mp2_w_pno;
      diag.pno_occ = sp.pno_occ;
      diag.w_pno = sp.w_pno;
      diag.mp2_pair_energy_pao = sp.mp2_pair_energy_pao;
      diag.mp2_pair_energy_pno = sp.mp2_pair_energy_pno;
      result.pair_diagnostics.push_back(std::move(diag));
      diag_retained_bytes =
          checked_add_size(diag_retained_bytes, this_diag_bytes, "retained diagnostics");
    }

    // Release temporary PAO arrays immediately to keep peak host memory bounded (retained when
    // compute_forces is enabled for exact LMP2/PNO/PAO reverse-mode differentiation).
    if (!options.compute_forces) {
      sp.p_pao.clear();
      sp.p_pao.shrink_to_fit();
      sp.p_pao_eff.clear();
      sp.p_pao_eff.shrink_to_fit();
      sp.eps_pao.clear();
      sp.eps_pao.shrink_to_fit();
      sp.k_pao.clear();
      sp.k_pao.shrink_to_fit();
      sp.t0_pao.clear();
      sp.t0_pao.shrink_to_fit();
      if (remaining_pao_bytes >= this_pao_bytes) remaining_pao_bytes -= this_pao_bytes;
    }
  }

  result.mp2_corr_energy = e_mp2_total;
  result.mp2_pno_recovery_energy = e_mp2_total - e_mp2_retained;

  // Build strong-pair adjacency (cc_neighbors & cc_two_hop) exclusively from active CCSD pairs
  // (r_pno > 0) so weak MP2-only pairs never enter coupled CCSD or triples contractions!
  std::vector<std::size_t> cc_pair_lookup(oo, kInvalidPair);
  std::vector<std::vector<std::size_t>> cc_neighbors(n_occ);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    if (sp.r_pno == 0) continue;
    ++stats.strong_ccsd_pairs;
    cc_pair_lookup[sp.i * n_occ + sp.j] = pid;
    cc_pair_lookup[sp.j * n_occ + sp.i] = pid;
    cc_neighbors[sp.i].push_back(sp.j);
    if (sp.j != sp.i) cc_neighbors[sp.j].push_back(sp.i);
  }
  stats.mean_pno_rank =
      stats.strong_ccsd_pairs > 0
          ? static_cast<double>(pno_rank_sum) / static_cast<double>(stats.strong_ccsd_pairs)
          : 0.0;
  const std::size_t persistent_force_bytes =
      options.compute_forces
          ? checked_add_size(force_retained_bytes, remaining_pao_bytes, "retained force caches")
          : 0;
  stats.peak_pair_state_bytes = std::max(
      stats.peak_pair_state_bytes, pno_state_bytes + diag_retained_bytes + persistent_force_bytes);
  base_df_bytes = checked_add_size(
      base_df_bytes,
      checked_add_size(diag_retained_bytes, persistent_force_bytes, "retained diag+force caches"),
      "retained diagnostics and force caches");
  check_host_budget(base_df_bytes + pno_state_bytes, options.host_memory_budget_bytes,
                    "compressed PNO pairs");
  timing.lmp2_and_pno_sec = elapsed_sec(t_lmp2_start, Clock::now());

  if (!options.include_ccsd) {
#if GENERATIVEQC_HAS_CUDA
    if (options.use_cuda) flush_fwd_cuda_telemetry();
#endif
    result.ccsd_corr_energy = result.mp2_corr_energy;
    result.total_corr_energy = result.mp2_corr_energy;
    result.total_energy = result.hf_energy + result.total_corr_energy;
    stats.execution_backend = stats.used_cuda ? "cuda" : "cpu";
    if (options.compute_forces) {
      SparseReverseState rev{};
      rev.forward_live_bytes =
          checked_add_size(base_df_bytes, pno_state_bytes, "MP2 forward live bytes");
      rev.ref = &ref;
      rev.pm = &pm;
      rev.do_localize = do_localize;
      rev.n_frz = n_frz;
      rev.n_occ = n_occ;
      rev.n_vir = n_vir;
      rev.n_mo = n_mo;
      rev.n_mo_full = n_mo_full;
      rev.nbf = nbf;
      rev.naux = naux;
      rev.n_atoms = n_atoms;
      rev.u_loc = &u_loc;
      rev.c_occ_can = &c_occ_can;
      rev.l_occ = &l_occ;
      rev.c_vir = &c_vir;
      rev.eps_vir = &eps_vir;
      rev.f_loc = &f_loc;
      rev.s_half = &s_half;
      rev.u_v = &u_v;
      rev.sl = &sl;
      rev.d_atom = &d_atom;
      rev.ao_atoms = &ao_atoms;
      rev.aux_atoms = &aux_atoms;
      rev.w_pao_i = &w_pao_i;
      rev.w_fit_atom = &w_fit_atom;
      rev.retained_sub = &retained_sub;
      rev.pairs = &pairs;
      rev.pair_lookup = &pair_lookup;
      rev.occ_neighbors = &occ_neighbors;
      rev.cc_pair_lookup = &cc_pair_lookup;
      rev.cc_neighbors = &cc_neighbors;
      rev.need_global_b_mo = need_global_b_mo;
      rev.b_ov_by_occ = &b_ov_by_occ;
      rev.local_3c_orb_half_ao = &local_3c.orb_half_ao;
      rev.local_3c_orb_aux_slot = &local_3c.orb_aux_slot;
#if GENERATIVEQC_HAS_CUDA
      rev.cuda_ctx = sparse_cuda_ctx.get();
#endif
      compute_sparse_dlpno_forces_from_state(rev, options, result);
    }
    timing.total_sec = elapsed_sec(t_total_start, Clock::now());
    return result;
  }

  // ============================================================================================
  // Stage 4: Sparse PNO-projected T1-dressed DF-CCSD solver (CPU or bucketed CUDA PP ladder)
  // ============================================================================================
  const auto t_ccsd_start = Clock::now();

  // Precompute undressed local-fit B_vv in each strong CCSD pair's PNO basis:
  //   b_vv_pno0[p] has shape [m_aux, r_p, r_p].
  // Local fitting factors L_fit[m, m] are materialized only for strong CCSD pairs needing local
  // fitting (never for weak MP2-only pairs).
  std::size_t bvv_pno_bytes = 0;
  std::size_t stage4_lfit_ws_bytes = 0;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    const std::size_t m = sp.fit.active_aux.size();
    bvv_pno_bytes += m * r * r * sizeof(double);
    if (!sp.fit.use_global_df) {
      bvv_pno_bytes += m * m * sizeof(double);
      const std::size_t ws = (retained_sub.truncated ? 8 : 3) * m * m * sizeof(double);
      stage4_lfit_ws_bytes = std::max(stage4_lfit_ws_bytes, ws);
    }
  }
  stats.peak_pair_state_bytes =
      std::max(stats.peak_pair_state_bytes, pno_state_bytes + bvv_pno_bytes);
  check_host_budget(base_df_bytes + pno_state_bytes + bvv_pno_bytes + stage4_lfit_ws_bytes,
                    options.host_memory_budget_bytes, "per-pair local B_vv PNO factors");

  {
    // Exact AO-pair overlap adjacency for O(N) sparse b_vv_pno0 build.
    std::vector<std::vector<std::size_t>> ao_ovlp_nbrs_stage4(nbf);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = mu; nu < nbf; ++nu) {
        const double* ptr = ref.df.three_center.data() + (mu * nbf + nu) * naux;
        double mmax = 0.0;
        for (std::size_t s = 0; s < naux; ++s) mmax = std::max(mmax, std::abs(ptr[s]));
        if (mmax > 1.0e-15) {
          ao_ovlp_nbrs_stage4[mu].push_back(nu);
          if (nu != mu) ao_ovlp_nbrs_stage4[nu].push_back(mu);
        }
      }
    }
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      const std::size_t m = sp.fit.active_aux.size();
      if (m == 0) continue;
      const bool has_cc_wt = (options.mode == SmoothPnoMode::FullCanonical) || (sp.w_cc_pair > 0.0);
      if ((r > 0 || has_cc_wt) && !sp.fit.use_global_df && !sp.fit.use_ref_w_metric &&
          (!options.compute_forces || sp.fit.l_fit.empty())) {
        for (std::size_t p = 0; p < naux; ++p) {
          const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
          const double wi = w_fit_atom[sp.i * n_atoms + atom];
          const double wj = w_fit_atom[sp.j * n_atoms + atom];
          w_fit_ij[p] = wi + wj - wi * wj;
        }
        sp.fit = build_local_fit_factor(ref.df.metric, naux, w_fit_ij, options.fit_gamma,
                                        options.enable_local_fitting, retained_sub, plan,
                                        /*allow_global_df_shortcut=*/need_global_b_mo,
                                        options.compute_forces);
      }
      if (r == 0) continue;
      sp.b_vv_pno0.assign(m * r * r, 0.0);
      if (sp.fit.use_global_df) {
        std::vector<double> tmp(n_vir * r, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
          tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, b_vv.data() + p * vv, sp.q_pno.data(),
                           tmp.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), tmp.data(),
                           sp.b_vv_pno0.data() + p * r * r, 1.0, 0.0, plan);
        }
        stats.contraction_flops += 2 * naux * (n_vir * n_vir * r + n_vir * r * r);
      } else {
        // Transform AO 3-center slices directly onto pair's compact PNO AO coefficients
        // C_pno = C_vir * Q_p [nbf, r] using exact AO-pair overlap sparsity (O(1) per pair!).
        std::vector<double> c_pno(nbf * r, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, r, n_vir, c_vir.data(), sp.q_pno.data(), c_pno.data(), 1.0,
                         0.0, plan);
        std::vector<std::size_t> ao_p;
        std::vector<unsigned char> is_ao_p(nbf, 0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          double rmax = 0.0;
          for (std::size_t a = 0; a < r; ++a) rmax = std::max(rmax, std::abs(c_pno[mu * r + a]));
          if (rmax > 1.0e-13) {
            ao_p.push_back(mu);
            is_ao_p[mu] = 1;
          }
        }
        std::vector<double> raw_m(m * r * r, 0.0);
        const std::size_t m_p = ao_p.size();
        if (m_p > 0) {
          const std::size_t m_r = m * r;
          std::vector<double> tmp_half(m_p * m_r, 0.0);
          std::vector<std::size_t> active_nbrs;
          std::vector<double> g_mat, cp_mat;
          active_nbrs.reserve(m_p);
          for (std::size_t u = 0; u < m_p; ++u) {
            const std::size_t mu = ao_p[u];
            active_nbrs.clear();
            for (std::size_t nu : ao_ovlp_nbrs_stage4[mu]) {
              if (is_ao_p[nu]) active_nbrs.push_back(nu);
            }
            const std::size_t deg = active_nbrs.size();
            if (deg == 0) continue;
            g_mat.resize(deg * m);
            cp_mat.resize(deg * r);
            const std::size_t row_off = mu * nbf;
            for (std::size_t d = 0; d < deg; ++d) {
              const std::size_t nu = active_nbrs[d];
              const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
              double* gd = g_mat.data() + d * m;
              for (std::size_t q = 0; q < m; ++q) gd[q] = src[sp.fit.active_aux[q]];
              std::copy_n(c_pno.data() + nu * r, r, cp_mat.data() + d * r);
            }
            tensor::cpu_gemm('T', 'N', m, r, deg, g_mat.data(), cp_mat.data(),
                             tmp_half.data() + u * m_r, 1.0, 0.0, plan);
            stats.contraction_flops += 2 * deg * m * r;
          }
          std::vector<double> c_u(m_p * r, 0.0);
          for (std::size_t u = 0; u < m_p; ++u) {
            std::copy_n(c_pno.data() + ao_p[u] * r, r, c_u.data() + u * r);
          }
          std::vector<double> e3_r_qr(r * m_r, 0.0);
          tensor::cpu_gemm('T', 'N', r, m_r, m_p, c_u.data(), tmp_half.data(), e3_r_qr.data(), 1.0,
                           0.0, plan);
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t q = 0; q < m; ++q) {
              std::copy_n(e3_r_qr.data() + a * m_r + q * r, r, raw_m.data() + (q * r + a) * r);
            }
          }
          stats.contraction_flops += 2 * m_p * r * m_r;
        }
        const double* l_ptr = sp.fit.use_ref_w_metric ? ref.w_metric.data() : sp.fit.l_fit.data();
        tensor::cpu_gemm('N', 'N', m, r * r, m, l_ptr, raw_m.data(), sp.b_vv_pno0.data(), 1.0, 0.0,
                         plan);
        stats.contraction_flops += 2 * nbf * r * n_vir + 2 * m * m * r * r;
      }
    }
  }

  // Precompute active PNO overlap cache S_{p, q} = Q_p^T Q_q on demand and discover spatial
  // overlap adjacency for O(N) W_oooo screening WITHOUT caching rejected O(P^2) zero blocks.
  std::map<std::pair<std::size_t, std::size_t>, std::vector<double>> pno_overlaps;
  auto compute_pno_overlap_raw = [&](std::size_t p1, std::size_t p2, std::vector<double>& out) {
    const std::size_t r1 = pairs[p1].r_pno;
    const std::size_t r2 = pairs[p2].r_pno;
    out.assign(r1 * r2, 0.0);
    if (r1 > 0 && r2 > 0) {
      if (p1 == p2) {
        for (std::size_t a = 0; a < r1; ++a) out[a * r1 + a] = 1.0;
      } else {
        tensor::cpu_gemm('T', 'N', r1, r2, n_vir, pairs[p1].q_pno.data(), pairs[p2].q_pno.data(),
                         out.data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * r1 * r2 * n_vir;
      }
    }
  };
  auto get_pno_overlap = [&](std::size_t p1, std::size_t p2) -> const std::vector<double>& {
    auto key = std::make_pair(p1, p2);
    auto it = pno_overlaps.find(key);
    if (it != pno_overlaps.end()) return it->second;
    std::vector<double> s;
    compute_pno_overlap_raw(p1, p2, s);
    return pno_overlaps.emplace(key, std::move(s)).first->second;
  };

  // Build an exact Cauchy-Schwarz row-norm upper bound on orthonormal Q_p, Q_q:
  //   max_{u,v} |(Q_p^T Q_q)_{u,v}| <= sum_a ||Q_p[a,:]||_2 * ||Q_q[a,:]||_2.
  // Because this bound holds directly on the post-orthogonalization PNO matrices, it has zero
  // false negatives regardless of PAO conditioning, and only pairs exceeding 1e-12 are cached.
  std::vector<std::vector<std::size_t>> overlapping_pairs(n_pairs);
  {
    std::vector<std::vector<double>> q_row_norms(n_pairs);
    for (std::size_t p = 0; p < n_pairs; ++p) {
      const std::size_t rp = pairs[p].r_pno;
      if (rp == 0) continue;
      q_row_norms[p].assign(n_vir, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        double sq = 0.0;
        const double* row = pairs[p].q_pno.data() + a * rp;
        for (std::size_t u = 0; u < rp; ++u) sq += row[u] * row[u];
        q_row_norms[p][a] = std::sqrt(sq);
      }
    }

    std::vector<double> s_tmp;
    for (std::size_t p = 0; p < n_pairs; ++p) {
      if (pairs[p].r_pno == 0) continue;
      if (!options.enable_pao_domain && !options.enable_pair_screening) {
        for (std::size_t q = 0; q < n_pairs; ++q) {
          if (pairs[q].r_pno > 0) overlapping_pairs[p].push_back(q);
        }
        continue;
      }
      const auto& rn_p = q_row_norms[p];
      for (std::size_t q = p; q < n_pairs; ++q) {
        if (pairs[q].r_pno == 0) continue;
        if (q != p) {
          const auto& rn_q = q_row_norms[q];
          double cs_bound = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) cs_bound += rn_p[a] * rn_q[a];
          if (cs_bound <= 5.0e-9) continue;
        }
        compute_pno_overlap_raw(p, q, s_tmp);
        double max_abs = 0.0;
        for (double v : s_tmp) max_abs = std::max(max_abs, std::abs(v));
        if (max_abs > 5.0e-9) {
          overlapping_pairs[p].push_back(q);
          if (q != p) overlapping_pairs[q].push_back(p);
          const std::size_t rp = pairs[p].r_pno;
          const std::size_t rq = pairs[q].r_pno;
          if (q != p) {
            std::vector<double> s_qp(rq * rp, 0.0);
            for (std::size_t a = 0; a < rp; ++a) {
              for (std::size_t b = 0; b < rq; ++b) {
                s_qp[b * rp + a] = s_tmp[a * rq + b];
              }
            }
            pno_overlaps.emplace(std::make_pair(q, p), std::move(s_qp));
          }
          pno_overlaps.emplace(std::make_pair(p, q), std::move(s_tmp));
        }
      }
    }
    for (auto& vec : overlapping_pairs) std::sort(vec.begin(), vec.end());
  }

  // Precompute 2-hop strong-pair adjacency: for each j, list all k that share at least one strong
  // CCSD neighbor i with j.
  std::vector<std::vector<std::size_t>> two_hop_neighbors(n_occ);
  for (std::size_t j = 0; j < n_occ; ++j) {
    std::vector<bool> mark(n_occ, false);
    for (std::size_t i : cc_neighbors[j]) {
      for (std::size_t k : cc_neighbors[i]) mark[k] = true;
    }
    for (std::size_t k = 0; k < n_occ; ++k) {
      if (mark[k]) two_hop_neighbors[j].push_back(k);
    }
  }

  // Precompute h_eff [n_mo, n_mo] ONLY on the global-DF CCSD path (!options.enable_local_fitting).
  const bool use_cc_lfit = options.enable_local_fitting;
  std::vector<double> h_eff;
  if (!use_cc_lfit) {
    h_eff = f_loc;
    std::vector<double> bp_full(n_mo * n_mo, 0.0);
    std::vector<double> b_mo_o(n_mo * n_occ, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* boo = b_oo.data() + p * oo;
      const double* bov = b_ov.data() + p * ov;
      const double* bvv = b_vv.data() + p * vv;
      double tr_oo = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) tr_oo += boo[k * n_occ + k];
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          const double v = boo[i * n_occ + j];
          bp_full[i * n_mo + j] = v;
          b_mo_o[i * n_occ + j] = v;
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double v = bov[i * n_vir + a];
          bp_full[i * n_mo + (n_occ + a)] = v;
          bp_full[(n_occ + a) * n_mo + i] = v;
          b_mo_o[(n_occ + a) * n_occ + i] = v;
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bp_full[(n_occ + a) * n_mo + (n_occ + b)] = bvv[a * n_vir + b];
        }
      }
      for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
        h_eff[pq] -= 2.0 * tr_oo * bp_full[pq];
      }
      tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_occ, b_mo_o.data(), b_mo_o.data(), h_eff.data(), 1.0,
                       1.0, plan);
    }
    stats.contraction_flops += 2 * naux * n_mo * n_mo * n_occ;
  }

  // Packed CCSD amplitude offsets for Pulay DIIS: [t1 (ov)] + [t2_pno for each active unique pair].
  std::vector<std::size_t> t2_offsets(n_pairs, 0);
  std::size_t t2_packed_len = 0;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    t2_offsets[pid] = t2_packed_len;
    t2_packed_len += pairs[pid].r_pno * pairs[pid].r_pno;
  }

  const bool use_singles_filter =
      options.filter_singles && (options.mode != SmoothPnoMode::FullCanonical);
  auto pair_cc_weight = [&](const SparsePair& sp) noexcept -> double {
    return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
  };
  // Smoothly attenuate cross-pair T2 couplings by w_cc_pair * w_pno[a] * w_pno[b] in SmoothQuintic
  // so removing a direction at pno_lo or a weak pair at pair_energy_lo leaves coupled residuals
  // strictly C2-continuous (identity weight when w_cc_pair == 1 and w_pno == 1).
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
  // Smoothly attenuate intra-pair T2 contractions (PP ladder, W_kl_ij, F_vv * T) by
  // w_pno[a]*w_pno[b] in SmoothQuintic so removing a strictly zero-weight PNO direction (w_pno ==
  // 0) preserves the residual and converged energy identically to machine precision (strictly C2 at
  // pno_lo).
  auto build_self_weighted_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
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
  };

  // Record cross-pair PNO overlap neighbor telemetry for #3605 §6.3.
  {
    std::size_t n_ov_active = 0;
    std::size_t sum_ov_nbrs = 0;
    std::size_t sum_aux_cc = 0;
    for (std::size_t p = 0; p < n_pairs; ++p) {
      if (pairs[p].r_pno == 0) continue;
      ++n_ov_active;
      const std::size_t deg = overlapping_pairs[p].size();
      stats.ccsd_max_pno_overlap_neighbors = std::max(stats.ccsd_max_pno_overlap_neighbors, deg);
      sum_ov_nbrs += deg;
      const std::size_t m_aux = pairs[p].fit.use_global_df ? naux : pairs[p].fit.active_aux.size();
      stats.ccsd_max_active_aux = std::max(stats.ccsd_max_active_aux, m_aux);
      sum_aux_cc += m_aux;
    }
    if (n_ov_active > 0) {
      stats.ccsd_mean_pno_overlap_neighbors =
          static_cast<double>(sum_ov_nbrs) / static_cast<double>(n_ov_active);
      stats.ccsd_mean_active_aux =
          static_cast<double>(sum_aux_cc) / static_cast<double>(n_ov_active);
    }
  }

  // Preflight CCSD live working set (localized pair-X, dressed OO/VO DF, AO-ring caches,
  // residuals, and DIIS history — zero global bt_vv[naux, V, V], x_r1[naux, O, V], or f_vv[V, V]).
  const bool use_ao_ring = options.enable_pao_domain && !u_v.empty();
  std::size_t ao_ring_bytes = 0;
  std::size_t pair_x_bytes = 0;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const std::size_t r = pairs[pid].r_pno;
    if (r == 0) continue;
    const std::size_t mult = (pairs[pid].i == pairs[pid].j) ? 1 : 2;
    pair_x_bytes = checked_add_size(
        pair_x_bytes, checked_mul_size(mult * naux * r, sizeof(double), "CCSD pair_x bytes"),
        "CCSD pair_x total bytes");
    if (use_ao_ring) {
      ao_ring_bytes =
          checked_add_size(ao_ring_bytes, checked_mul_size(nbf * r, sizeof(double), "u_pno bytes"),
                           "CCSD u_pno bytes");
    }
  }
  if (use_ao_ring && !use_cc_lfit) {
    ao_ring_bytes = checked_add_size(
        ao_ring_bytes, checked_mul_size(n_occ * naux * nbf, sizeof(double), "b_ov_u bytes"),
        "CCSD AO-ring bytes");
  }
  const std::size_t ccsd_dof_bytes = (ov + t2_packed_len) * sizeof(double);
  const std::size_t ccsd_scratch_bytes =
      use_cc_lfit
          ? ((n_mo * n_mo + 3 * (ov + t2_packed_len)) * sizeof(double))
          : checked_add_size(
                (naux * oo + naux * ov + n_mo * n_mo + 3 * (ov + t2_packed_len)) * sizeof(double),
                pair_x_bytes, "CCSD scratch bytes");
  std::size_t ccsd_base_live =
      checked_add_size(base_df_bytes + pno_state_bytes + bvv_pno_bytes + ccsd_scratch_bytes,
                       ao_ring_bytes, "CCSD live working set");
  check_host_budget(ccsd_base_live, options.host_memory_budget_bytes, "CCSD working set");
  std::size_t max_ccsd_diis = 8;
  if (options.host_memory_budget_bytes > 0 && ccsd_dof_bytes > 0) {
    const std::size_t avail = options.host_memory_budget_bytes - ccsd_base_live;
    max_ccsd_diis = std::min<std::size_t>(max_ccsd_diis, avail / (2 * ccsd_dof_bytes));
  }

  std::vector<double> t1(ov, 0.0);
  std::vector<std::vector<double>> ccsd_diis_vecs, ccsd_diis_errs;

  // Reusable iteration scratch buffers (allocated ONLY on global-DF path when !use_cc_lfit).
  std::vector<double> bt_oo(use_cc_lfit ? 0 : (naux * oo), 0.0);
  std::vector<double> bt_vo(use_cc_lfit ? 0 : (naux * ov), 0.0);
  std::vector<double> f_t(use_cc_lfit ? 0 : (n_mo * n_mo), 0.0);
  std::vector<std::vector<double>> x_pair_ij(use_cc_lfit ? 0 : n_pairs),
      x_pair_ji(use_cc_lfit ? 0 : n_pairs);
  std::vector<std::vector<double>> f_vv_pairs(use_cc_lfit ? 0 : n_pairs);
  std::vector<std::vector<double>> xa_q(use_cc_lfit ? 0 : n_pairs), xb_q(use_cc_lfit ? 0 : n_pairs);
  std::vector<std::vector<double>> bvo_q_i(use_cc_lfit ? 0 : n_pairs),
      bvo_q_j(use_cc_lfit ? 0 : n_pairs);
  std::vector<double> aot_arena;
  std::vector<double> r1_last(ov, 0.0);
  std::vector<double> f_oo_last(oo, 0.0);
  std::vector<std::vector<double>> r2_pno_last(n_pairs);
  std::size_t dress_occ_loc_sum = 0;
  std::size_t dress_occ_loc_count = 0;
  ScopedSparseCcLinalgPlan scoped_aot_plan(plan);

  // Build u_pno / ao_pno_u (and b_ov_u ONLY on global-DF path) before constructing local_cc_ctx.
  std::vector<std::vector<double>> u_pno(use_ao_ring ? n_pairs : 0);
  std::vector<std::vector<std::size_t>> ao_pno_u(use_ao_ring ? n_pairs : 0);
  std::vector<std::vector<double>> b_ov_u((use_ao_ring && !use_cc_lfit) ? n_occ : 0);
  if (use_ao_ring) {
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      if (sp.r_pno == 0) continue;
      u_pno[pid].assign(nbf * sp.r_pno, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, sp.r_pno, n_vir, u_v.data(), sp.q_pno.data(),
                       u_pno[pid].data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double rmax = 0.0;
        for (std::size_t a = 0; a < sp.r_pno; ++a)
          rmax = std::max(rmax, std::abs(u_pno[pid][mu * sp.r_pno + a]));
        if (rmax > 1.0e-12) ao_pno_u[pid].push_back(mu);
      }
      stats.contraction_flops += 2 * nbf * sp.r_pno * n_vir;
    }
    if (!use_cc_lfit) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        b_ov_u[k].assign(naux * nbf, 0.0);
        tensor::cpu_gemm('N', 'T', naux, nbf, n_vir, b_ov_by_occ[k].data(), u_v.data(),
                         b_ov_u[k].data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * naux * nbf * n_vir;
      }
    }
  }

  SparseLocalCcContext local_cc_ctx{};
  if (use_cc_lfit) {
    std::vector<std::vector<std::size_t>> cc_req_aux;
    local_cc_ctx = build_sparse_local_cc_context(
        ref, l_occ, c_vir, w_fit_atom, aux_atoms, retained_sub, pairs, cc_pair_lookup, cc_neighbors,
        two_hop_neighbors, overlapping_pairs, use_ao_ring, ao_pno_u, ao_ovlp_nbrs, options,
        cc_req_aux, stats.contraction_flops);
    const std::size_t old_3c_bytes = local_3c.storage_bytes;
    local_3c.ensure_orb_aux_map(cc_req_aux, ccsd_base_live + local_cc_ctx.total_bytes,
                                stats.contraction_flops);
    populate_sparse_local_cc_static_caches(
        ref, local_3c.orb_half_ao, local_3c.orb_aux_slot, f_loc, pairs, overlapping_pairs,
        cc_neighbors, two_hop_neighbors, options, local_cc_ctx, stats.contraction_flops);
    const std::size_t added_cc_bytes =
        local_cc_ctx.total_bytes + (local_3c.storage_bytes - old_3c_bytes);
    base_df_bytes = checked_add_size(base_df_bytes, added_cc_bytes, "Stage 4 local CC ctx");
    ccsd_base_live = checked_add_size(ccsd_base_live, added_cc_bytes, "Stage 4 local CC live");
    if (options.host_memory_budget_bytes > 0 && ccsd_dof_bytes > 0) {
      check_host_budget(ccsd_base_live, options.host_memory_budget_bytes,
                        "Stage 4 local-fit CCSD context");
      const std::size_t avail = options.host_memory_budget_bytes - ccsd_base_live;
      max_ccsd_diis = std::min<std::size_t>(max_ccsd_diis, avail / (2 * ccsd_dof_bytes));
    }
    if (options.host_memory_budget_bytes > 0) {
      const std::size_t ccsd_with_diis = checked_add_size(
          ccsd_base_live, checked_mul_size(2 * max_ccsd_diis, ccsd_dof_bytes, "Stage 4 DIIS"),
          "Stage 4 CCSD live with DIIS");
      const std::size_t ov_rem = (options.host_memory_budget_bytes > ccsd_with_diis)
                                     ? (options.host_memory_budget_bytes - ccsd_with_diis)
                                     : 0;
      local_cc_ctx.set_pno_overlap_budget(true, ov_rem);
    } else {
      local_cc_ctx.set_pno_overlap_budget(false, 0);
    }
  }

  auto eval_ccsd_corr_energy = [&]() {
    double e_t2 = 0.0;
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
      double acc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          acc += (2.0 * sp.t2_pno[a * r + b] - sp.t2_pno[b * r + a]) * sp.k_pno[a * r + b];
        }
      }
      e_t2 += mult * sp.w_pair * acc;
    }
    double e_t1t1 = 0.0;
    if (use_cc_lfit) {
      e_t1t1 = eval_sparse_local_cc_t1t1_energy(
          ref, local_cc_ctx, local_3c.orb_half_ao, local_3c.orb_aux_slot, c_vir, pairs, t1, options,
          nullptr, nullptr, nullptr, nullptr, nullptr, stats.contraction_flops);
    } else {
      std::vector<double> v_ij(naux * oo, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, b_ov.data() + p * ov, t1.data(),
                         v_ij.data() + p * oo, 1.0, 0.0, plan);
      }
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const double w_cc = pair_cc_weight(sp);
        if (w_cc <= 0.0) continue;
        const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
        double acc = 0.0;
        for (std::size_t p = 0; p < naux; ++p) {
          const double* vp = v_ij.data() + p * oo;
          acc += 2.0 * vp[sp.i * n_occ + sp.i] * vp[sp.j * n_occ + sp.j] -
                 vp[sp.i * n_occ + sp.j] * vp[sp.j * n_occ + sp.i];
        }
        e_t1t1 += mult * w_cc * acc;
      }
    }
    return e_t2 + e_t1t1 + result.mp2_pno_recovery_energy;
  };

  double prev_energy = eval_ccsd_corr_energy();
  double converged_energy = prev_energy;
  bool ccsd_converged = false;

#if GENERATIVEQC_HAS_CUDA
  // Reuse the single stream-bound SparseCudaContext created at entry across CCSD, triples, &
  // reverse.
  SparseCudaContext* ccsd_cuda_ctx = sparse_cuda_ctx.get();
#endif

  for (std::size_t iter = 1; iter <= options.ccsd_max_iterations; ++iter) {
    namespace sparse_aot = generativeqc::cc::smooth_sparse_cc_aot;
    std::vector<double> r1;
    std::vector<double> f_oo;
    std::vector<std::vector<double>> r2_pno;

    if (use_cc_lfit) {
      eval_sparse_local_cc_residual(
          ref, local_cc_ctx, local_3c.orb_half_ao, local_3c.orb_aux_slot, l_occ, c_vir, f_loc,
          pairs, cc_pair_lookup, cc_neighbors, two_hop_neighbors, overlapping_pairs, use_ao_ring,
          u_pno, t1, options, r1, r2_pno, f_oo, &stats, stats.contraction_flops, nullptr
#if GENERATIVEQC_HAS_CUDA
          ,
          ccsd_cuda_ctx, &fwd_cuda_tel
#endif
      );
    } else {
      double max_abs_t1 = 0.0;
      for (double v : t1) max_abs_t1 = std::max(max_abs_t1, std::abs(v));
      const bool t1_nonzero = max_abs_t1 > 1.0e-15;

      // ------------------------------------------------------------------------------------------
      // Step 4.1: Update T1-dressed 3-index DF factors (bt_oo, bt_vo) and Fock matrix f_t WITHOUT
      // materializing global bt_vv[naux, V, V]:
      //   bt_oo[P, i, j] = b_oo[P, i, j] + sum_a b_ov[P, i, a] * t1[j, a]
      //   bt_vo[P, a, i] = b_ov[P, i, a] + sum_b b_vv[P, a, b] * t1[i, b]
      //                                  - sum_k t1[k, a] * bt_oo[P, k, i]
      //   f_t[vv] Coulomb term uses the exact identity:
      //     sum_P c2[P] * bt_vv[P] = sum_P c2[P] * b_vv[P] - T1^T * (sum_P c2[P] * b_ov[P]).
      // ------------------------------------------------------------------------------------------
      bt_oo = b_oo;
      if (t1_nonzero) {
        tensor::cpu_gemm('N', 'T', naux * n_occ, n_occ, n_vir, b_ov.data(), t1.data(), bt_oo.data(),
                         1.0, 1.0, plan);
        stats.contraction_flops += 2 * naux * oo * n_vir;
      }

      for (std::size_t p = 0; p < naux; ++p) {
        double* bvo_p = bt_vo.data() + p * ov;
        const double* bov_p = b_ov.data() + p * ov;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            bvo_p[a * n_occ + i] = bov_p[i * n_vir + a];
          }
        }
        if (t1_nonzero) {
          tensor::cpu_gemm('N', 'T', n_vir, n_occ, n_vir, b_vv.data() + p * vv, t1.data(), bvo_p,
                           1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, n_occ, n_occ, t1.data(), bt_oo.data() + p * oo, bvo_p,
                           -1.0, 1.0, plan);
        }
      }
      if (t1_nonzero) {
        stats.contraction_flops += 2 * naux * (vv * n_occ + ov * n_occ);
      }

      // Exact T1-dressed Fock matrix f_t = L_bra^T h_eff L_ket + sum_P (2 tr_oo bt[P] - bt_o *
      // bt_o).
      {
        std::vector<double> l_bra(n_mo * n_mo, 0.0), l_ket(n_mo * n_mo, 0.0),
            tmp_mo(n_mo * n_mo, 0.0);
        for (std::size_t r = 0; r < n_mo; ++r) {
          l_bra[r * n_mo + r] = 1.0;
          l_ket[r * n_mo + r] = 1.0;
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            l_bra[i * n_mo + (n_occ + a)] = -t1[i * n_vir + a];
            l_ket[(n_occ + a) * n_mo + i] = t1[i * n_vir + a];
          }
        }
        tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, h_eff.data(), l_ket.data(), tmp_mo.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, l_bra.data(), tmp_mo.data(), f_t.data(), 1.0,
                         0.0, plan);
        stats.contraction_flops += 4 * n_mo * n_mo * n_mo;

        std::vector<double> c2_vec(naux, 0.0);
        std::vector<double> bt_col_o(n_mo * n_occ, 0.0), bt_row_o(n_occ * n_mo, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
          const double* boo = bt_oo.data() + p * oo;
          const double* bov = b_ov.data() + p * ov;
          const double* bvo = bt_vo.data() + p * ov;
          double tr_oo = 0.0;
          for (std::size_t k = 0; k < n_occ; ++k) tr_oo += boo[k * n_occ + k];
          const double c2 = 2.0 * tr_oo;
          c2_vec[p] = c2;
          for (std::size_t i = 0; i < n_occ; ++i) {
            for (std::size_t j = 0; j < n_occ; ++j) {
              const double v = boo[i * n_occ + j];
              f_t[i * n_mo + j] += c2 * v;
              bt_col_o[i * n_occ + j] = v;
              bt_row_o[i * n_mo + j] = v;
            }
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double v_ov = bov[i * n_vir + a];
              const double v_vo = bvo[a * n_occ + i];
              f_t[i * n_mo + (n_occ + a)] += c2 * v_ov;
              f_t[(n_occ + a) * n_mo + i] += c2 * v_vo;
              bt_row_o[i * n_mo + (n_occ + a)] = v_ov;
              bt_col_o[(n_occ + a) * n_occ + i] = v_vo;
            }
          }
          tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_occ, bt_col_o.data(), bt_row_o.data(),
                           f_t.data(), -1.0, 1.0, plan);
        }
        // Exact Coulomb contribution to f_t[vv] without forming global bt_vv:
        std::vector<double> j_vv(vv, 0.0);
        tensor::cpu_gemv('T', naux, vv, b_vv.data(), c2_vec.data(), j_vv.data(), 1.0, 0.0, plan);
        if (t1_nonzero) {
          std::vector<double> j_ov(ov, 0.0);
          tensor::cpu_gemv('T', naux, ov, b_ov.data(), c2_vec.data(), j_ov.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, t1.data(), j_ov.data(), j_vv.data(), -1.0,
                           1.0, plan);
          stats.contraction_flops += 2 * (naux * ov + vv * n_occ);
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            f_t[(n_occ + a) * n_mo + (n_occ + b)] += j_vv[a * n_vir + b];
          }
        }
        stats.contraction_flops += 2 * naux * (n_mo * n_mo * n_occ + vv);
      }

      // ------------------------------------------------------------------------------------------
      // Step 4.2: Form localized pair-PNO X blocks via compiler-generated AOT kernel
      //   x_pair_ij[pid][P, a_p] = sum_{b_p} (B_ov[P, j, :] Q_p)[b_p] * u_c[a_p, b_p]
      //   x_pair_ji[pid][P, a_p] = sum_{b_p} (B_ov[P, i, :] Q_p)[b_p] * u_c[b_p, a_p]
      // eliminating global x_r1[naux, O, V]!
      // ------------------------------------------------------------------------------------------
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        x_pair_ij[pid].clear();
        x_pair_ji[pid].clear();
        if (r == 0) continue;
        const double w_cc = pair_cc_weight(sp);
        if (w_cc <= 0.0) continue;

        std::vector<double> t_c;
        build_coupled_t2(sp, t_c);

        auto project_b_ov_pair = [&](std::size_t occ_b, std::vector<double>& bq) {
          bq.assign(naux * r, 0.0);
          if (use_ao_ring && !ao_pno_u[pid].empty() && ao_pno_u[pid].size() < n_vir) {
            const auto& aos = ao_pno_u[pid];
            const std::size_t m_ao = aos.size();
            std::vector<double> b_sub(naux * m_ao, 0.0), u_sub(m_ao * r, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
              for (std::size_t u = 0; u < m_ao; ++u) {
                b_sub[p * m_ao + u] = b_ov_u[occ_b][p * nbf + aos[u]];
              }
            }
            for (std::size_t u = 0; u < m_ao; ++u) {
              std::copy_n(u_pno[pid].data() + aos[u] * r, r, u_sub.data() + u * r);
            }
            tensor::cpu_gemm('N', 'N', naux, r, m_ao, b_sub.data(), u_sub.data(), bq.data(), 1.0,
                             0.0, plan);
            stats.contraction_flops += 2 * naux * m_ao * r;
          } else {
            tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[occ_b].data(), sp.q_pno.data(),
                             bq.data(), 1.0, 0.0, plan);
            stats.contraction_flops += 2 * naux * n_vir * r;
          }
        };

        const std::size_t req_x = sparse_aot::sparse_cc_pair_x_block_arena_elements(naux, 1, r, 1);
        ensure_aot_arena(aot_arena, req_x);
        std::vector<double> bq;
        project_b_ov_pair(sp.j, bq);
        const auto x_out_ij = sparse_aot::run_sparse_cc_pair_x_block_cpu(
            naux, 1, r, 1,
            sparse_aot::sparse_cc_pair_x_block_Inputs{.b_ov_q = bq.data(), .t_c = t_c.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        x_pair_ij[pid].assign(x_out_ij.x_dir, x_out_ij.x_dir + naux * r);
        const std::size_t work_x =
            sparse_aot::sparse_cc_pair_x_block_contraction_work(naux, 1, r, 1);
        stats.ccsd_local_contraction_flops += work_x;
        stats.contraction_flops += work_x;

        if (sp.i != sp.j) {
          project_b_ov_pair(sp.i, bq);
          const auto x_out_ji = sparse_aot::run_sparse_cc_pair_x_block_cpu(
              naux, 1, r, 1,
              sparse_aot::sparse_cc_pair_x_block_Inputs{.b_ov_q = bq.data(), .t_c = t_c.data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          x_pair_ji[pid].assign(x_out_ji.x_rev, x_out_ji.x_rev + naux * r);
          stats.ccsd_local_contraction_flops += work_x;
          stats.contraction_flops += work_x;
        }
      }

      // ------------------------------------------------------------------------------------------
      // Step 4.3: Exact sparse R1[i, a], F_vv[a, c], and F_oo[k, i] reusing X_r1!
      // ------------------------------------------------------------------------------------------
      r1.assign(ov, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          r1[i * n_vir + a] = f_t[(n_occ + a) * n_mo + i];
        }
      }
      // Term: + sum_{j in N(i), b} F_t[j, b] * U2[i, j, a, b]
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) continue;
        const double w_cc = pair_cc_weight(sp);
        if (w_cc <= 0.0) continue;
        std::vector<double> t_c;
        build_coupled_t2(sp, t_c);
        std::vector<double> u_ij(r * r, 0.0);
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t b = 0; b < r; ++b) {
            u_ij[a * r + b] = 2.0 * t_c[a * r + b] - t_c[b * r + a];
          }
        }
        auto add_ft_u2 = [&](std::size_t occ_a, std::size_t occ_b, bool trans_u) {
          std::vector<double> f_b(n_vir, 0.0);
          for (std::size_t b = 0; b < n_vir; ++b) f_b[b] = f_t[occ_b * n_mo + (n_occ + b)];
          std::vector<double> fq(r, 0.0), ufq(r, 0.0), lifted(n_vir, 0.0);
          tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), f_b.data(), fq.data(), 1.0, 0.0, plan);
          tensor::cpu_gemv(trans_u ? 'T' : 'N', r, r, u_ij.data(), fq.data(), ufq.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), ufq.data(), lifted.data(), 1.0, 0.0,
                           plan);
          for (std::size_t a = 0; a < n_vir; ++a) r1[occ_a * n_vir + a] += lifted[a];
        };
        add_ft_u2(sp.i, sp.j, false);
        if (sp.i != sp.j) add_ft_u2(sp.j, sp.i, true);
      }
      // Initialize per-pair f_vv_pairs[pid] = Q_p^T F_t[vv] Q_p and Coulomb-ring projections.
      std::vector<double> f_t_vv(vv, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          f_t_vv[a * n_vir + b] = f_t[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) {
          f_vv_pairs[pid].clear();
          xa_q[pid].clear();
          xb_q[pid].clear();
          continue;
        }
        f_vv_pairs[pid].assign(r * r, 0.0);
        std::vector<double> tmp_vr(n_vir * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, f_t_vv.data(), sp.q_pno.data(), tmp_vr.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), tmp_vr.data(),
                         f_vv_pairs[pid].data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * (vv * r + n_vir * r * r);
        xa_q[pid].assign(naux * r, 0.0);
        xb_q[pid].assign(naux * r, 0.0);
      }

      // Stream ONE orbital k at a time (ZERO global x_r1[naux, O, V], ZERO global bt_vv[naux, V,
      // V]!) for dF_oo, R1, F_vv_p, and Coulomb-ring xa_q/xb_q. When a step falls back to full
      // virtual space (!use_loc_ao_k), reduce auxiliaries ONCE into df_vv_global [V, V] in O(O A
      // V^2) and project Q_p^T df_vv_global Q_p once per pair after the k-loop instead of O(O P A
      // V^2).
      std::vector<double> df_oo(oo, 0.0);
      std::vector<double> df_vv_global;
      bool has_global_df_vv = false;
      std::vector<double> x_k_vir(naux * n_vir, 0.0);
      std::vector<double> bt_oo_k(naux * n_occ, 0.0);
      for (std::size_t k = 0; k < n_occ; ++k) {
        std::vector<std::pair<std::size_t, bool>> k_terms;
        for (std::size_t l : cc_neighbors[k]) {
          const std::size_t qid = cc_pair_lookup[k * n_occ + l];
          if (qid == kInvalidPair) continue;
          const bool use_ij = (k <= l);
          const auto& x_blk = use_ij ? x_pair_ij[qid] : x_pair_ji[qid];
          if (!x_blk.empty()) k_terms.emplace_back(qid, use_ij);
        }
        if (k_terms.empty()) continue;

        std::vector<std::size_t> ao_k_set;
        std::vector<std::size_t> ao_k_pos;
        bool use_loc_ao_k = false;
        std::vector<double> x_k_ao;
        if (use_ao_ring) {
          std::vector<bool> mark(nbf, false);
          for (const auto& [qid, use_ij] : k_terms) {
            (void)use_ij;
            for (std::size_t mu : ao_pno_u[qid]) mark[mu] = true;
          }
          ao_k_pos.assign(nbf, kInvalidPair);
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            if (mark[mu]) {
              ao_k_pos[mu] = ao_k_set.size();
              ao_k_set.push_back(mu);
            }
          }
          use_loc_ao_k = !ao_k_set.empty() && (ao_k_set.size() < n_vir);
        }

        if (use_loc_ao_k) {
          const std::size_t m_ao_k = ao_k_set.size();
          x_k_ao.assign(naux * m_ao_k, 0.0);
          for (const auto& [qid, use_ij] : k_terms) {
            const auto& x_blk = use_ij ? x_pair_ij[qid] : x_pair_ji[qid];
            const std::size_t rq = pairs[qid].r_pno;
            std::vector<double> u_sub(m_ao_k * rq, 0.0);
            for (std::size_t mu : ao_pno_u[qid]) {
              const std::size_t pos = ao_k_pos[mu];
              std::copy_n(u_pno[qid].data() + mu * rq, rq, u_sub.data() + pos * rq);
            }
            tensor::cpu_gemm('N', 'T', naux, m_ao_k, rq, x_blk.data(), u_sub.data(), x_k_ao.data(),
                             1.0, 1.0, plan);
            stats.contraction_flops += 2 * naux * m_ao_k * rq;
          }
          std::vector<double> uv_sub(m_ao_k * n_vir, 0.0);
          for (std::size_t u = 0; u < m_ao_k; ++u) {
            std::copy_n(u_v.data() + ao_k_set[u] * n_vir, n_vir, uv_sub.data() + u * n_vir);
          }
          tensor::cpu_gemm('N', 'N', naux, n_vir, m_ao_k, x_k_ao.data(), uv_sub.data(),
                           x_k_vir.data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * naux * m_ao_k * n_vir;

          for (std::size_t m = 0; m < n_occ; ++m) {
            double acc = 0.0;
            for (std::size_t p = 0; p < naux; ++p) {
              const double* bm = b_ov_u[m].data() + p * nbf;
              const double* xk = x_k_ao.data() + p * m_ao_k;
              for (std::size_t u = 0; u < m_ao_k; ++u) acc += bm[ao_k_set[u]] * xk[u];
            }
            df_oo[m * n_occ + k] += acc;
          }
          stats.contraction_flops += 2 * n_occ * naux * m_ao_k;
        } else {
          std::fill(x_k_vir.begin(), x_k_vir.end(), 0.0);
          for (const auto& [qid, use_ij] : k_terms) {
            const auto& x_blk = use_ij ? x_pair_ij[qid] : x_pair_ji[qid];
            const std::size_t rq = pairs[qid].r_pno;
            tensor::cpu_gemm('N', 'T', naux, n_vir, rq, x_blk.data(), pairs[qid].q_pno.data(),
                             x_k_vir.data(), 1.0, 1.0, plan);
            stats.contraction_flops += 2 * naux * n_vir * rq;
          }
          for (std::size_t m = 0; m < n_occ; ++m) {
            double acc = 0.0;
            const double* bm = b_ov_by_occ[m].data();
            for (std::size_t u = 0; u < naux * n_vir; ++u) acc += bm[u] * x_k_vir[u];
            df_oo[m * n_occ + k] += acc;
          }
          stats.contraction_flops += 2 * n_occ * naux * n_vir;
        }

        // R1[i, a] -= sum_P bt_oo[P, k, i] * X_r1[P, k, a]
        for (std::size_t p = 0; p < naux; ++p) {
          std::copy_n(bt_oo.data() + p * oo + k * n_occ, n_occ, bt_oo_k.data() + p * n_occ);
        }
        tensor::cpu_gemm('T', 'N', n_occ, n_vir, naux, bt_oo_k.data(), x_k_vir.data(), r1.data(),
                         -1.0, 1.0, plan);
        stats.contraction_flops += 2 * naux * n_occ * n_vir;

        // R1[k, a] += sum_{P, b} X_r1[P, k, b] * b_vv[P, b, a] via compiler-generated AOT kernel.
        const std::size_t req_r1 =
            sparse_aot::sparse_cc_pair_r1_dress_arena_elements(naux, 1, n_vir, n_vir);
        ensure_aot_arena(aot_arena, req_r1);
        const auto r1_out = sparse_aot::run_sparse_cc_pair_r1_dress_cpu(
            naux, 1, n_vir, n_vir,
            sparse_aot::sparse_cc_pair_r1_dress_Inputs{.bt_vv_pi = b_vv.data(),
                                                       .x_pno = x_k_vir.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t a = 0; a < n_vir; ++a) r1[k * n_vir + a] += r1_out.r1_i[a];
        const std::size_t work_r1 =
            sparse_aot::sparse_cc_pair_r1_dress_contraction_work(naux, 1, n_vir, n_vir);
        stats.ccsd_local_contraction_flops += work_r1;
        stats.contraction_flops += work_r1;

        // Localized F_vv_p[pid] update via compiler-generated AOT kernel & Coulomb-ring xa_q/xb_q!
        if (!use_loc_ao_k) {
          if (!has_global_df_vv) {
            df_vv_global.assign(vv, 0.0);
            has_global_df_vv = true;
          }
          // Common auxiliary reduction ONCE per k: df_vv_global[c, d] -= sum_P X_k[P, c] B_ov[k][P,
          // d]
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, naux, x_k_vir.data(), b_ov_by_occ[k].data(),
                           df_vv_global.data(), -1.0, 1.0, plan);
          stats.contraction_flops += 2 * naux * vv;
          for (std::size_t pid = 0; pid < n_pairs; ++pid) {
            const auto& sp = pairs[pid];
            const std::size_t r = sp.r_pno;
            if (r == 0 || (k != sp.i && k != sp.j)) continue;
            std::vector<double> x_proj(naux * r, 0.0);
            tensor::cpu_gemm('N', 'N', naux, r, n_vir, x_k_vir.data(), sp.q_pno.data(),
                             x_proj.data(), 1.0, 0.0, plan);
            if (k == sp.i) xa_q[pid] = x_proj;
            if (k == sp.j) xb_q[pid] = x_proj;
            stats.contraction_flops += 2 * naux * n_vir * r;
          }
        } else {
          for (std::size_t pid = 0; pid < n_pairs; ++pid) {
            const auto& sp = pairs[pid];
            const std::size_t r = sp.r_pno;
            if (r == 0) continue;

            const auto& aos_p = ao_pno_u[pid];
            std::vector<std::size_t> ov_pos_k;
            std::vector<std::size_t> ov_ao;
            ov_pos_k.reserve(std::min(ao_k_set.size(), aos_p.size()));
            ov_ao.reserve(std::min(ao_k_set.size(), aos_p.size()));
            for (std::size_t mu : aos_p) {
              const std::size_t pos = ao_k_pos[mu];
              if (pos != kInvalidPair) {
                ov_pos_k.push_back(pos);
                ov_ao.push_back(mu);
              }
            }
            const std::size_t m_ov = ov_ao.size();
            if (m_ov == 0) continue;

            const std::size_t m_ao_k = ao_k_set.size();
            std::vector<double> x_ov(naux * m_ov, 0.0), u_ov(m_ov * r, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
              const double* xk = x_k_ao.data() + p * m_ao_k;
              double* dst = x_ov.data() + p * m_ov;
              for (std::size_t idx = 0; idx < m_ov; ++idx) dst[idx] = xk[ov_pos_k[idx]];
            }
            for (std::size_t idx = 0; idx < m_ov; ++idx) {
              std::copy_n(u_pno[pid].data() + ov_ao[idx] * r, r, u_ov.data() + idx * r);
            }

            const std::size_t m_ao_p = aos_p.size();
            std::vector<double> b_sub(naux * m_ao_p, 0.0), u_sub(m_ao_p * r, 0.0),
                b_kp(naux * r, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
              const double* bk = b_ov_u[k].data() + p * nbf;
              double* dst = b_sub.data() + p * m_ao_p;
              for (std::size_t idx = 0; idx < m_ao_p; ++idx) dst[idx] = bk[aos_p[idx]];
            }
            for (std::size_t idx = 0; idx < m_ao_p; ++idx) {
              std::copy_n(u_pno[pid].data() + aos_p[idx] * r, r, u_sub.data() + idx * r);
            }
            tensor::cpu_gemm('N', 'N', naux, r, m_ao_p, b_sub.data(), u_sub.data(), b_kp.data(),
                             1.0, 0.0, plan);
            stats.contraction_flops += 2 * naux * m_ao_p * r;

            const std::size_t req_fvv =
                sparse_aot::sparse_cc_pair_fvv_update_arena_elements(naux, 1, r, m_ov);
            ensure_aot_arena(aot_arena, req_fvv);
            const auto fvv_out = sparse_aot::run_sparse_cc_pair_fvv_update_cpu(
                naux, 1, r, m_ov,
                sparse_aot::sparse_cc_pair_fvv_update_Inputs{
                    .b_ov_kp = b_kp.data(), .s_qp = u_ov.data(), .x_q = x_ov.data()},
                aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
            for (std::size_t idx = 0; idx < r * r; ++idx) {
              f_vv_pairs[pid][idx] += fvv_out.dfvv_p[idx];
            }
            const std::size_t work_fvv =
                sparse_aot::sparse_cc_pair_fvv_update_contraction_work(naux, 1, r, m_ov);
            stats.ccsd_local_contraction_flops += work_fvv;
            stats.contraction_flops += work_fvv;
            stats.ccsd_transferred_elements += m_ov * r;

            if (k == sp.i || k == sp.j) {
              std::vector<double> x_proj(naux * r, 0.0);
              tensor::cpu_gemm('N', 'N', naux, r, m_ov, x_ov.data(), u_ov.data(), x_proj.data(),
                               1.0, 0.0, plan);
              if (k == sp.i) xa_q[pid] = x_proj;
              if (k == sp.j) xb_q[pid] = x_proj;
              stats.contraction_flops += 2 * naux * m_ov * r;
            }
          }
        }
      }
      if (has_global_df_vv) {
        std::vector<double> tmp_vr;
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          tmp_vr.assign(n_vir * r, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, df_vv_global.data(), sp.q_pno.data(),
                           tmp_vr.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), tmp_vr.data(),
                           f_vv_pairs[pid].data(), 1.0, 1.0, plan);
          stats.contraction_flops += 2 * (vv * r + n_vir * r * r);
        }
      }

      // Exact -T1 dressing part of X_r1 * bt_vv^T in R1 without forming global bt_vv:
      //   -sum_{P, b, k} X_r1[P, i, b] * b_ov[P, k, b] * t1[k, a] = -sum_k df_oo[k, i] * t1[k, a].
      if (t1_nonzero) {
        tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, df_oo.data(), t1.data(), r1.data(), -1.0,
                         1.0, plan);
        stats.contraction_flops += 2 * oo * n_vir;
      }

      // F_oo[k, i] = F_t[k, i] + dF_oo[k, i]
      f_oo.assign(oo, 0.0);
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          f_oo[k * n_occ + i] = f_t[k * n_mo + i] + df_oo[k * n_occ + i];
        }
      }

      // ------------------------------------------------------------------------------------------
      // Step 4.4: Sparse PNO-projected R2[p] for each active unique pair p = (i <= j).
      // ------------------------------------------------------------------------------------------
      r2_pno.resize(n_pairs);
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        r2_pno[pid].assign(pairs[pid].r_pno * pairs[pid].r_pno, 0.0);
      }

      // (4.4a) 4-virtual PP DF ladder: R2_pp[p] = sum_{q in A_p} bt_vv_p[q] * T_p * bt_vv_p[q]^T.
      // Build T1-dressed local-fit bt_vv_p via compiler-generated run_sparse_cc_pair_dress_bvv_cpu
      // strictly on the pair's active auxiliaries m and active occupied neighbors act_k.
      auto build_dressed_bvv_pair = [&](std::size_t pid, std::vector<double>& bt_vv_p,
                                        std::size_t extra_live_bytes = 0) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        const std::size_t m = sp.fit.active_aux.size();
        bt_vv_p = sp.b_vv_pno0;
        if (r == 0 || m == 0 || !t1_nonzero) return;

        // T1_q [n_occ, r] = T1 * Q_p.
        std::vector<double> t1_q(n_occ * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, r, n_vir, t1.data(), sp.q_pno.data(), t1_q.data(), 1.0,
                         0.0, plan);
        stats.contraction_flops += 2 * n_occ * r * n_vir;

        std::vector<std::size_t> act_k;
        act_k.reserve(n_occ);
        for (std::size_t k = 0; k < n_occ; ++k) {
          double nrm = 0.0;
          for (std::size_t a = 0; a < r; ++a) nrm = std::max(nrm, std::abs(t1_q[k * r + a]));
          if (nrm > 1.0e-14) act_k.push_back(k);
        }
        if (act_k.empty()) return;

        const std::size_t nk = act_k.size();
        stats.ccsd_max_active_occ_loc = std::max(stats.ccsd_max_active_occ_loc, nk);
        dress_occ_loc_sum += nk;
        ++dress_occ_loc_count;
        std::vector<double> t1_act(nk * r, 0.0);
        for (std::size_t idx = 0; idx < nk; ++idx) {
          std::copy_n(t1_q.data() + act_k[idx] * r, r, t1_act.data() + idx * r);
        }

        std::vector<double> b_ov_loc_kq(m * nk * r, 0.0);
        if (sp.fit.use_global_df) {
          std::vector<double> bov_k(nk * n_vir, 0.0);
          for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t idx = 0; idx < nk; ++idx) {
              std::copy_n(b_ov.data() + (p * n_occ + act_k[idx]) * n_vir, n_vir,
                          bov_k.data() + idx * n_vir);
            }
            tensor::cpu_gemm('N', 'N', nk, r, n_vir, bov_k.data(), sp.q_pno.data(),
                             b_ov_loc_kq.data() + p * nk * r, 1.0, 0.0, plan);
          }
          stats.contraction_flops += 2 * naux * nk * r * n_vir;
        } else {
          // Project cached local half-transformed 3-center slices directly onto C_pno = C_vir * Q_p
          // (eliminating global e3_ov), accounting for full live CCSD + DIIS bytes in host budget
          // and updating DIIS capacity if the cache grows, then apply L_fit [m, m].
          const std::size_t old_3c_bytes = local_3c.storage_bytes;
          const std::size_t diis_live_bytes =
              checked_mul_size(2 * ccsd_diis_vecs.size(), ccsd_dof_bytes, "CCSD DIIS live bytes");
          const std::size_t other_live_bytes = checked_add_size(
              checked_add_size(
                  ref_live_bytes + global_setup_bytes + diag_retained_bytes +
                      persistent_force_bytes + pno_state_bytes + bvv_pno_bytes + ccsd_scratch_bytes,
                  checked_add_size(ao_ring_bytes, diis_live_bytes, "CCSD AO-ring + DIIS"),
                  "CCSD Stage 4 base + DIIS live bytes"),
              extra_live_bytes, "CCSD Stage 4 other live bytes");
          local_3c.ensure_aux_for_orbs(sp.fit.active_aux, act_k, other_live_bytes,
                                       stats.contraction_flops);
          const std::size_t added_3c_bytes = local_3c.storage_bytes - old_3c_bytes;
          if (added_3c_bytes > 0) {
            base_df_bytes = checked_add_size(base_df_bytes, added_3c_bytes, "Stage 4 local 3c");
            ccsd_base_live =
                checked_add_size(ccsd_base_live, added_3c_bytes, "Stage 4 CCSD live set");
            if (options.host_memory_budget_bytes > 0 && ccsd_dof_bytes > 0) {
              check_host_budget(
                  checked_add_size(ccsd_base_live, extra_live_bytes, "CCSD live set + extra"),
                  options.host_memory_budget_bytes, "CCSD working set after local 3c growth");
              const std::size_t avail = options.host_memory_budget_bytes - ccsd_base_live;
              max_ccsd_diis = std::min<std::size_t>(max_ccsd_diis, avail / (2 * ccsd_dof_bytes));
              while (ccsd_diis_vecs.size() > max_ccsd_diis) {
                ccsd_diis_vecs.erase(ccsd_diis_vecs.begin());
                ccsd_diis_errs.erase(ccsd_diis_errs.begin());
              }
            }
          }
          std::vector<double> c_pno(nbf * r, 0.0);
          tensor::cpu_gemm('N', 'N', nbf, r, n_vir, c_vir.data(), sp.q_pno.data(), c_pno.data(),
                           1.0, 0.0, plan);
          stats.contraction_flops += 2 * nbf * r * n_vir;
          std::vector<double> eov_kq;
          std::vector<double> eov_raw(m * nk * r, 0.0);
          for (std::size_t idx = 0; idx < nk; ++idx) {
            local_3c.project_ov(act_k[idx], sp.fit.active_aux, c_pno, r, eov_kq,
                                stats.contraction_flops);
            for (std::size_t q = 0; q < m; ++q) {
              std::copy_n(eov_kq.data() + q * r, r, eov_raw.data() + (q * nk + idx) * r);
            }
          }
          tensor::cpu_gemm('N', 'N', m, nk * r, m, sp.fit.l_fit.data(), eov_raw.data(),
                           b_ov_loc_kq.data(), 1.0, 0.0, plan);
          stats.contraction_flops += 2 * m * m * nk * r;
        }

        const std::size_t req_dr = sparse_aot::sparse_cc_pair_dress_bvv_arena_elements(m, nk, r, 1);
        ensure_aot_arena(aot_arena, req_dr);
        const auto dr_out = sparse_aot::run_sparse_cc_pair_dress_bvv_cpu(
            m, nk, r, 1,
            sparse_aot::sparse_cc_pair_dress_bvv_Inputs{
                .b_ov_q = b_ov_loc_kq.data(), .b_vv0 = sp.b_vv_pno0.data(), .t1_q = t1_act.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        bt_vv_p.assign(dr_out.bt_vv, dr_out.bt_vv + m * r * r);
        const std::size_t work_dr =
            sparse_aot::sparse_cc_pair_dress_bvv_contraction_work(m, nk, r, 1);
        stats.ccsd_local_contraction_flops += work_dr;
        stats.contraction_flops += work_dr;
      };

#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda) {
        stats.used_cuda = true;
        const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
        // Group active pairs by aligned (r_pad, m_pad) buckets for strided-batched cuBLAS.
        struct BucketKey {
          std::size_t r_pad;
          std::size_t m_pad;
          bool operator<(const BucketKey& o) const noexcept {
            return std::tie(r_pad, m_pad) < std::tie(o.r_pad, o.m_pad);
          }
        };
        std::map<BucketKey, std::vector<std::size_t>> bucket_map;
        double exact_work = 0.0;
        double padded_work = 0.0;
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const std::size_t r = pairs[pid].r_pno;
          const std::size_t m = pairs[pid].fit.active_aux.size();
          if (r == 0 || m == 0) continue;
          const std::size_t r_pad = checked_ceil_align(r, align);
          const std::size_t m_pad = checked_ceil_align(m, align);
          const std::size_t rr_pad_chk = checked_mul_size(r_pad, r_pad, "CUDA bucket r_pad^2");
          const std::size_t mr_pad_chk = checked_mul_size(m_pad, r_pad, "CUDA bucket m_pad*r_pad");
          const std::size_t mrr_pad_chk =
              checked_mul_size(m_pad, rr_pad_chk, "CUDA bucket mrr_pad");
          if (r_pad > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
              mr_pad_chk > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("SparseDlpno CUDA bucket padded dimensions exceed int limit");
          }
          // Fail closed on device_memory_budget_bytes BEFORE allocating or packing host buckets!
          const std::size_t elems_per_pair =
              checked_add_size(checked_mul_size(4, mrr_pad_chk, "CUDA bucket 4*mrr_pad"),
                               checked_mul_size(2, rr_pad_chk, "CUDA bucket 2*rr_pad"),
                               "CUDA bucket elems_per_pair");
          const std::size_t dev_bytes_per_pair =
              checked_mul_size(elems_per_pair, sizeof(double), "CUDA bucket dev_bytes_per_pair");
          if (options.device_memory_budget_bytes > 0 &&
              dev_bytes_per_pair > options.device_memory_budget_bytes) {
            throw std::runtime_error(
                "SparseDlpno CUDA device_memory_budget_bytes too small for a single ladder pair: "
                "needed=" +
                std::to_string(dev_bytes_per_pair) +
                " bytes > budget=" + std::to_string(options.device_memory_budget_bytes) + " bytes");
          }
          bucket_map[{r_pad, m_pad}].push_back(pid);
          exact_work += static_cast<double>(m) * static_cast<double>(r) * static_cast<double>(r) *
                        static_cast<double>(r);
          padded_work += static_cast<double>(m_pad) * static_cast<double>(r_pad) *
                         static_cast<double>(r_pad) * static_cast<double>(r_pad);
        }
        stats.gpu_bucket_count = bucket_map.size();
        if (exact_work > 0.0) {
          stats.gpu_padding_overhead_ratio = padded_work / exact_work;
        }

        // Preflight host staging bytes across all CUDA buckets before allocating.
        std::size_t total_bucket_host_bytes = 0;
        for (const auto& [key, pids] : bucket_map) {
          const std::size_t rr_pad = checked_mul_size(key.r_pad, key.r_pad, "bucket rr_pad");
          const std::size_t mrr_pad = checked_mul_size(key.m_pad, rr_pad, "bucket mrr_pad");
          const std::size_t bvv_elems = checked_mul_size(pids.size(), mrr_pad, "bucket bvv_elems");
          const std::size_t t2_elems = checked_mul_size(pids.size(), rr_pad, "bucket t2_elems");
          const std::size_t bucket_elems = checked_add_size(
              bvv_elems, checked_mul_size(2, t2_elems, "bucket 2*t2_elems"), "bucket elems");
          total_bucket_host_bytes =
              checked_add_size(total_bucket_host_bytes,
                               checked_mul_size(bucket_elems, sizeof(double), "bucket host bytes"),
                               "total CUDA bucket host bytes");
        }
        const std::size_t cuda_diis_live =
            checked_mul_size(2 * ccsd_diis_vecs.size(), ccsd_dof_bytes, "CUDA bucket DIIS live");
        check_host_budget(
            checked_add_size(checked_add_size(ccsd_base_live, cuda_diis_live, "CCSD + DIIS"),
                             total_bucket_host_bytes, "CCSD + DIIS + CUDA buckets"),
            options.host_memory_budget_bytes, "CUDA ladder bucket host staging");

        std::vector<SparseCudaLadderBucket> gpu_buckets;
        std::vector<std::vector<std::size_t>> bucket_pids;
        gpu_buckets.reserve(bucket_map.size());
        bucket_pids.reserve(bucket_map.size());

        std::vector<double> bt_vv_p;
        std::size_t live_bucket_host_bytes = 0;
        for (const auto& [key, pids] : bucket_map) {
          SparseCudaLadderBucket b{};
          b.n_pairs = pids.size();
          b.r_pad = key.r_pad;
          b.m_pad = key.m_pad;
          const std::size_t rr_pad = checked_mul_size(b.r_pad, b.r_pad, "bucket rr_pad");
          const std::size_t mrr_pad = checked_mul_size(b.m_pad, rr_pad, "bucket mrr_pad");
          const std::size_t this_bvv_elems = checked_mul_size(b.n_pairs, mrr_pad, "bucket b_vv");
          const std::size_t this_t2_elems = checked_mul_size(b.n_pairs, rr_pad, "bucket t2");
          b.b_vv.assign(this_bvv_elems, 0.0);
          b.t2.assign(this_t2_elems, 0.0);
          b.r_pp.assign(this_t2_elems, 0.0);
          live_bucket_host_bytes = checked_add_size(
              live_bucket_host_bytes,
              checked_mul_size(
                  checked_add_size(this_bvv_elems,
                                   checked_mul_size(2, this_t2_elems, "bucket 2*t2_elems"),
                                   "bucket live elems"),
                  sizeof(double), "bucket live bytes"),
              "cumulative live CUDA bucket host bytes");

          for (std::size_t slot = 0; slot < pids.size(); ++slot) {
            const std::size_t pid = pids[slot];
            const auto& sp = pairs[pid];
            const std::size_t r = sp.r_pno;
            const std::size_t m = sp.fit.active_aux.size();
            build_dressed_bvv_pair(pid, bt_vv_p, live_bucket_host_bytes);

            std::vector<double> t2_self;
            build_self_weighted_t2(sp, t2_self);
            double* dst_t = b.t2.data() + slot * rr_pad;
            for (std::size_t a = 0; a < r; ++a) {
              std::copy_n(t2_self.data() + a * r, r, dst_t + a * b.r_pad);
            }
            double* dst_b = b.b_vv.data() + slot * mrr_pad;
            for (std::size_t q = 0; q < m; ++q) {
              const double* src_q = bt_vv_p.data() + q * r * r;
              double* dst_q = dst_b + q * rr_pad;
              for (std::size_t a = 0; a < r; ++a) {
                std::copy_n(src_q + a * r, r, dst_q + a * b.r_pad);
              }
            }
          }
          gpu_buckets.push_back(std::move(b));
          bucket_pids.push_back(pids);
        }

        stats.contraction_flops += run_sparse_dlpno_ladder_buckets_cuda(
            gpu_buckets, options.device_memory_budget_bytes, ccsd_cuda_ctx, &fwd_cuda_tel);

        for (std::size_t bi = 0; bi < gpu_buckets.size(); ++bi) {
          const auto& b = gpu_buckets[bi];
          const auto& pids = bucket_pids[bi];
          const std::size_t rr_pad = b.r_pad * b.r_pad;
          for (std::size_t slot = 0; slot < pids.size(); ++slot) {
            const std::size_t pid = pids[slot];
            const std::size_t r = pairs[pid].r_pno;
            const double* src_r = b.r_pp.data() + slot * rr_pad;
            for (std::size_t a = 0; a < r; ++a) {
              for (std::size_t c = 0; c < r; ++c) {
                r2_pno[pid][a * r + c] += src_r[a * b.r_pad + c];
              }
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
          build_dressed_bvv_pair(pid, bt_vv_p);
          std::vector<double> t2_self;
          build_self_weighted_t2(sp, t2_self);
          const std::size_t req_pp =
              sparse_aot::sparse_cc_pair_pp_ladder_arena_elements(m, 1, r, 1);
          ensure_aot_arena(aot_arena, req_pp);
          const auto pp_out = sparse_aot::run_sparse_cc_pair_pp_ladder_cpu(
              m, 1, r, 1,
              sparse_aot::sparse_cc_pair_pp_ladder_Inputs{.bt_vv = bt_vv_p.data(),
                                                          .t2 = t2_self.data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          for (std::size_t idx = 0; idx < r * r; ++idx) {
            r2_pno[pid][idx] += pp_out.r_pp[idx];
          }
          const std::size_t work_pp =
              sparse_aot::sparse_cc_pair_pp_ladder_contraction_work(m, 1, r, 1);
          stats.ccsd_local_contraction_flops += work_pp;
          stats.contraction_flops += work_pp;
        }
      }

      // (4.4b) Direct g_vovo[a, i, b, j] = sum_P bt_vo[P, a, i] * bt_vo[P, b, j] projected to Q_p.
      // Cache bvo_q_i[pid] and bvo_q_j[pid] for direct reuse in the Coulomb ring (4.4d).
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) {
          bvo_q_i[pid].clear();
          bvo_q_j[pid].clear();
          continue;
        }
        std::vector<double> vi(naux * n_vir, 0.0), vj(naux * n_vir, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
          const double* bvo_p = bt_vo.data() + p * ov;
          for (std::size_t a = 0; a < n_vir; ++a) {
            vi[p * n_vir + a] = bvo_p[a * n_occ + sp.i];
            if (sp.i != sp.j) vj[p * n_vir + a] = bvo_p[a * n_occ + sp.j];
          }
        }
        bvo_q_i[pid].assign(naux * r, 0.0);
        tensor::cpu_gemm('N', 'N', naux, r, n_vir, vi.data(), sp.q_pno.data(), bvo_q_i[pid].data(),
                         1.0, 0.0, plan);
        if (sp.i == sp.j) {
          bvo_q_j[pid] = bvo_q_i[pid];
          tensor::cpu_gemm('T', 'N', r, r, naux, bvo_q_i[pid].data(), bvo_q_i[pid].data(),
                           r2_pno[pid].data(), 1.0, 1.0, plan);
          stats.contraction_flops += 2 * naux * (r * n_vir + r * r);
        } else {
          bvo_q_j[pid].assign(naux * r, 0.0);
          tensor::cpu_gemm('N', 'N', naux, r, n_vir, vj.data(), sp.q_pno.data(),
                           bvo_q_j[pid].data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', r, r, naux, bvo_q_i[pid].data(), bvo_q_j[pid].data(),
                           r2_pno[pid].data(), 1.0, 1.0, plan);
          stats.contraction_flops += 2 * naux * (2 * r * n_vir + r * r);
        }
      }

      // (4.4c) Hole-hole ladder W_oooo: for each active unique pair p = (i <= j), sum only over
      // spatially overlapping active pairs q (O(1) per pair when spatial domains are active).
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) continue;
        // Collect the unique occupied indices appearing in overlapping pairs of p.
        std::vector<bool> need_occ(n_occ, false);
        for (std::size_t qid : overlapping_pairs[pid]) {
          need_occ[pairs[qid].i] = true;
          need_occ[pairs[qid].j] = true;
        }
        std::vector<std::size_t> occ_list;
        std::vector<std::size_t> occ_pos(n_occ, kInvalidPair);
        for (std::size_t k = 0; k < n_occ; ++k) {
          if (need_occ[k]) {
            occ_pos[k] = occ_list.size();
            occ_list.push_back(k);
          }
        }
        const std::size_t n_loc_occ = occ_list.size();
        if (n_loc_occ == 0) continue;

        // B_kq[pos, P, c_tilde] = b_ov[P, k, :] * Q_p  and  B_kqt = B_kq * T_p.
        std::vector<double> b_in(n_loc_occ * naux * n_vir, 0.0);
        for (std::size_t idx = 0; idx < n_loc_occ; ++idx) {
          const std::size_t k = occ_list[idx];
          for (std::size_t p = 0; p < naux; ++p) {
            std::copy_n(b_ov.data() + (p * n_occ + k) * n_vir, n_vir,
                        b_in.data() + (idx * naux + p) * n_vir);
          }
        }
        std::vector<double> b_kq(n_loc_occ * naux * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_loc_occ * naux, r, n_vir, b_in.data(), sp.q_pno.data(),
                         b_kq.data(), 1.0, 0.0, plan);
        std::vector<double> t2_self;
        build_self_weighted_t2(sp, t2_self);
        std::vector<double> b_kqt(n_loc_occ * naux * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_loc_occ * naux, r, r, b_kq.data(), t2_self.data(),
                         b_kqt.data(), 1.0, 0.0, plan);
        stats.contraction_flops += 2 * n_loc_occ * naux * (r * n_vir + r * r);

        auto eval_w_kl_ij = [&](std::size_t k, std::size_t l) {
          double w = 0.0;
          for (std::size_t p = 0; p < naux; ++p) {
            const double* boo = bt_oo.data() + p * oo;
            w += boo[k * n_occ + sp.i] * boo[l * n_occ + sp.j];
          }
          const double* lhs = b_kqt.data() + occ_pos[k] * naux * r;
          const double* rhs = b_kq.data() + occ_pos[l] * naux * r;
          for (std::size_t u = 0; u < naux * r; ++u) w += lhs[u] * rhs[u];
          return w;
        };

        for (std::size_t qid : overlapping_pairs[pid]) {
          const auto& sq = pairs[qid];
          const std::size_t rq = sq.r_pno;
          const double w_sq = pair_cc_weight(sq);
          if (rq == 0 || w_sq <= 0.0) continue;
          const auto& s_pq = get_pno_overlap(pid, qid);
          std::vector<double> sq_tc;
          build_coupled_t2(sq, sq_tc);

          const double w_kl = eval_w_kl_ij(sq.i, sq.j);
          if (std::abs(w_kl) > 1.0e-16) {
            const std::size_t req_tr =
                sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
            ensure_aot_arena(aot_arena, req_tr);
            const auto tr_out = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
                1, 1, r, rq,
                sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_tc.data(),
                                                                    .s_pq = s_pq.data()},
                aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
            for (std::size_t idx = 0; idx < r * r; ++idx) {
              r2_pno[pid][idx] += w_kl * tr_out.y_p[idx];
            }
            const std::size_t work_tr =
                sparse_aot::sparse_cc_pair_transfer_contract_contraction_work(1, 1, r, rq);
            stats.ccsd_local_contraction_flops += work_tr;
            stats.contraction_flops += work_tr;
            stats.ccsd_transferred_elements += r * rq;
          }
          if (sq.i != sq.j) {
            const double w_lk = eval_w_kl_ij(sq.j, sq.i);
            if (std::abs(w_lk) > 1.0e-16) {
              std::vector<double> sq_tc_t(rq * rq, 0.0);
              for (std::size_t a = 0; a < rq; ++a) {
                for (std::size_t b = 0; b < rq; ++b) sq_tc_t[a * rq + b] = sq_tc[b * rq + a];
              }
              const std::size_t req_tr =
                  sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
              ensure_aot_arena(aot_arena, req_tr);
              const auto tr_out = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
                  1, 1, r, rq,
                  sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_tc_t.data(),
                                                                      .s_pq = s_pq.data()},
                  aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
              for (std::size_t idx = 0; idx < r * r; ++idx) {
                r2_pno[pid][idx] += w_lk * tr_out.y_p[idx];
              }
              const std::size_t work_tr =
                  sparse_aot::sparse_cc_pair_transfer_contract_contraction_work(1, 1, r, rq);
              stats.ccsd_local_contraction_flops += work_tr;
              stats.contraction_flops += work_tr;
              stats.ccsd_transferred_elements += r * rq;
            }
          }
        }
      }

      // (4.4d) Symmetrized R2_half[i, j] + R2_half[j, i]^T terms:
      //   1. Localized F_vv_p[pid] * T_ij  and  -sum_{k in N(j)} F_oo[k, i] * T_kj
      //   2. Coulomb + g_voov ring via compiler-generated run_sparse_cc_pair_coulomb_ring_cpu
      //   3. Bare g_vvoo + Exchange W1/W2 ring over 2-hop active pairs (k, j) (O(N) pairs!).
      std::vector<std::vector<double>> h_ij(n_pairs), h_ji(n_pairs);
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) continue;
        h_ij[pid].assign(r * r, 0.0);
        if (sp.i != sp.j) h_ji[pid].assign(r * r, 0.0);

        // Localized F_vv_p[pid] * T_p (zero global f_vv[V, V]!).
        std::vector<double> t2_self;
        build_self_weighted_t2(sp, t2_self);
        tensor::cpu_gemm('N', 'N', r, r, r, f_vv_pairs[pid].data(), t2_self.data(),
                         h_ij[pid].data(), 1.0, 1.0, plan);
        if (sp.i != sp.j) {
          tensor::cpu_gemm('N', 'T', r, r, r, f_vv_pairs[pid].data(), t2_self.data(),
                           h_ji[pid].data(), 1.0, 1.0, plan);
        }
        stats.contraction_flops += 2 * (sp.i == sp.j ? 1 : 2) * r * r * r;

        // -sum_{k in cc_neighbors[occ_b]} F_oo[k, i] T_kj via compiler-generated transfer kernel.
        auto add_foo_term = [&](std::size_t occ_a, std::size_t occ_b, std::vector<double>& h_dst) {
          for (std::size_t k : cc_neighbors[occ_b]) {
            const double fki = f_oo[k * n_occ + occ_a];
            if (std::abs(fki) <= 1.0e-16) continue;
            const std::size_t qid = cc_pair_lookup[k * n_occ + occ_b];
            if (qid == kInvalidPair) continue;
            const auto& sq = pairs[qid];
            const std::size_t rq = sq.r_pno;
            const double w_sq = pair_cc_weight(sq);
            if (rq == 0 || w_sq <= 0.0) continue;
            const auto& s_pq = get_pno_overlap(pid, qid);
            std::vector<double> sq_tc;
            build_coupled_t2(sq, sq_tc);
            std::vector<double> sq_dir(rq * rq, 0.0);
            if (k <= occ_b) {
              sq_dir = std::move(sq_tc);
            } else {
              for (std::size_t a = 0; a < rq; ++a) {
                for (std::size_t b = 0; b < rq; ++b) sq_dir[a * rq + b] = sq_tc[b * rq + a];
              }
            }
            const std::size_t req_tr =
                sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
            ensure_aot_arena(aot_arena, req_tr);
            const auto tr_out = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
                1, 1, r, rq,
                sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_dir.data(),
                                                                    .s_pq = s_pq.data()},
                aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
            for (std::size_t idx = 0; idx < r * r; ++idx) {
              h_dst[idx] -= fki * tr_out.y_p[idx];
            }
            const std::size_t work_tr =
                sparse_aot::sparse_cc_pair_transfer_contract_contraction_work(1, 1, r, rq);
            stats.ccsd_local_contraction_flops += work_tr;
            stats.contraction_flops += work_tr;
            stats.ccsd_transferred_elements += r * rq;
          }
        };
        add_foo_term(sp.i, sp.j, h_ij[pid]);
        if (sp.i != sp.j) add_foo_term(sp.j, sp.i, h_ji[pid]);

#if GENERATIVEQC_HAS_CUDA
        if (!options.use_cuda)
#endif
        {
          // Coulomb + g_voov ring via compiler-generated run_sparse_cc_pair_coulomb_ring_cpu!
          const std::size_t req_cr =
              sparse_aot::sparse_cc_pair_coulomb_ring_arena_elements(naux, 1, r, 1);
          ensure_aot_arena(aot_arena, req_cr);
          const auto cr_ij = sparse_aot::run_sparse_cc_pair_coulomb_ring_cpu(
              naux, 1, r, 1,
              sparse_aot::sparse_cc_pair_coulomb_ring_Inputs{
                  .bvo_q = bvo_q_j[pid].data(), .xa_q = xa_q[pid].data(), .xb_q = xb_q[pid].data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          for (std::size_t idx = 0; idx < r * r; ++idx) h_ij[pid][idx] += cr_ij.h_coul[idx];
          const std::size_t work_cr =
              sparse_aot::sparse_cc_pair_coulomb_ring_contraction_work(naux, 1, r, 1);
          stats.ccsd_local_contraction_flops += work_cr;
          stats.contraction_flops += work_cr;
          if (sp.i != sp.j) {
            const auto cr_ji = sparse_aot::run_sparse_cc_pair_coulomb_ring_cpu(
                naux, 1, r, 1,
                sparse_aot::sparse_cc_pair_coulomb_ring_Inputs{.bvo_q = bvo_q_i[pid].data(),
                                                               .xa_q = xb_q[pid].data(),
                                                               .xb_q = xa_q[pid].data()},
                aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
            for (std::size_t idx = 0; idx < r * r; ++idx) h_ji[pid][idx] += cr_ji.h_coul[idx];
            stats.ccsd_local_contraction_flops += work_cr;
            stats.contraction_flops += work_cr;
          }
        }
      }
#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda) {
        std::vector<SparseCudaCoulombRingItem> cr_items;
        cr_items.reserve(2 * n_pairs);
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          cr_items.push_back(SparseCudaCoulombRingItem{
              .n_aux = naux,
              .r = r,
              .bvo_q = bvo_q_j[pid].data(),
              .xa_q = xa_q[pid].data(),
              .xb_q = xb_q[pid].data(),
              .h_coul_out = h_ij[pid].data(),
          });
          if (sp.i != sp.j) {
            cr_items.push_back(SparseCudaCoulombRingItem{
                .n_aux = naux,
                .r = r,
                .bvo_q = bvo_q_i[pid].data(),
                .xa_q = xb_q[pid].data(),
                .xb_q = xa_q[pid].data(),
                .h_coul_out = h_ji[pid].data(),
            });
          }
        }
        const std::size_t work_cr_gpu = run_sparse_dlpno_coulomb_ring_batch_cuda(
            cr_items, options.device_memory_budget_bytes, ccsd_cuda_ctx, &fwd_cuda_tel);
        stats.ccsd_local_contraction_flops += work_cr_gpu;
        stats.contraction_flops += work_cr_gpu;
      }
#endif

      // (4.4e) Outer-k BLAS-3 sparse exchange W1_ex and full W2 ring contractions.
      // For each fixed k, forms the exchange matrix K_kl = B_ov[l]^T B_ov[k] [V, V] ONCE per active
      // (k, l) pair (eliminating redundant naux contractions across all j!), streaming only O(deg2
      // * V^2) scratch (NEVER O^2 V^2!).
      {
        std::vector<double> k_kl(vv, 0.0);
        std::vector<double> m_kj(naux, 0.0);
        std::vector<double> g_bc(vv, 0.0);

        for (std::size_t k = 0; k < n_occ; ++k) {
          const auto& j_list = two_hop_neighbors[k];
          const std::size_t nj = j_list.size();
          if (nj == 0) continue;

          std::vector<std::size_t> j_slot(n_occ, kInvalidPair);
          std::vector<bool> need_l(n_occ, false);
          for (std::size_t s = 0; s < nj; ++s) {
            const std::size_t j = j_list[s];
            j_slot[j] = s;
            for (std::size_t l : cc_neighbors[j]) need_l[l] = true;
          }

          // Determine whether this orbital k's local AO union is strictly smaller than n_vir!
          std::vector<std::size_t> ao_k;
          std::vector<std::size_t> ao_pos;
          if (use_ao_ring) {
            std::vector<bool> ao_used(nbf, false);
            for (std::size_t i : cc_neighbors[k]) {
              const std::size_t pid_ik = cc_pair_lookup[i * n_occ + k];
              if (pid_ik != kInvalidPair) {
                for (std::size_t mu : ao_pno_u[pid_ik]) ao_used[mu] = true;
              }
            }
            for (std::size_t s = 0; s < nj; ++s) {
              const std::size_t j = j_list[s];
              for (std::size_t i : cc_neighbors[j]) {
                if (cc_pair_lookup[i * n_occ + k] == kInvalidPair) continue;
                const std::size_t pid_ij = cc_pair_lookup[i * n_occ + j];
                if (pid_ij != kInvalidPair) {
                  for (std::size_t mu : ao_pno_u[pid_ij]) ao_used[mu] = true;
                }
              }
              for (std::size_t l : cc_neighbors[j]) {
                const std::size_t qid = cc_pair_lookup[j * n_occ + l];
                if (qid != kInvalidPair) {
                  for (std::size_t mu : ao_pno_u[qid]) ao_used[mu] = true;
                }
              }
            }
            ao_pos.assign(nbf, kInvalidPair);
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              if (ao_used[mu]) {
                ao_pos[mu] = ao_k.size();
                ao_k.push_back(mu);
              }
            }
          }
          const bool do_loc_k = use_ao_ring && !ao_k.empty() && (ao_k.size() < n_vir);
          const std::size_t m_k = do_loc_k ? ao_k.size() : n_vir;
          const std::size_t mk_sq = m_k * m_k;

          std::vector<double> bk_sub;
          std::vector<double> uv_sub;
          if (do_loc_k) {
            bk_sub.assign(naux * m_k, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
              for (std::size_t u = 0; u < m_k; ++u)
                bk_sub[p * m_k + u] = b_ov_u[k][p * nbf + ao_k[u]];
            }
            uv_sub.assign(m_k * n_vir, 0.0);
            for (std::size_t u = 0; u < m_k; ++u) {
              std::copy_n(u_v.data() + ao_k[u] * n_vir, n_vir, uv_sub.data() + u * n_vir);
            }
          }
          auto gather_pair_q_k = [&](std::size_t pid, std::vector<double>& q_out) {
            const std::size_t r = pairs[pid].r_pno;
            if (!do_loc_k) return;
            q_out.assign(m_k * r, 0.0);
            for (std::size_t u = 0; u < m_k; ++u) {
              std::copy_n(u_pno[pid].data() + ao_k[u] * r, r, q_out.data() + u * r);
            }
          };

          std::vector<std::vector<double>> w1_ex_j(nj, std::vector<double>(mk_sq, 0.0));
          std::vector<std::vector<double>> w2_j(nj, std::vector<double>(mk_sq, 0.0));
          std::vector<double> k_kl_loc(mk_sq, 0.0);
          std::vector<double> bl_sub(do_loc_k ? (naux * m_k) : 0, 0.0);

          // 1) Exchange parts: compute K_kl = B_ov[l]^T * B_ov[k] ONCE per active l (in O(1) AO
          // union
          //    ao_k when PAO domains are active!), then accumulate into all j with strong (j, l).
          for (std::size_t l = 0; l < n_occ; ++l) {
            if (!need_l[l]) continue;
            if (do_loc_k) {
              for (std::size_t p = 0; p < naux; ++p) {
                for (std::size_t u = 0; u < m_k; ++u)
                  bl_sub[p * m_k + u] = b_ov_u[l][p * nbf + ao_k[u]];
              }
              tensor::cpu_gemm('T', 'N', m_k, m_k, naux, bl_sub.data(), bk_sub.data(),
                               k_kl_loc.data(), 1.0, 0.0, plan);
            } else {
              tensor::cpu_gemm('T', 'N', n_vir, n_vir, naux, b_ov_by_occ[l].data(),
                               b_ov_by_occ[k].data(), k_kl_loc.data(), 1.0, 0.0, plan);
            }
            stats.contraction_flops += 2 * naux * mk_sq;

            double k_max = 0.0;
            for (double v : k_kl_loc) k_max = std::max(k_max, std::abs(v));
            if (k_max <= 1.0e-13) continue;

            for (std::size_t j : cc_neighbors[l]) {
              const std::size_t s = j_slot[j];
              if (s == kInvalidPair) continue;
              const std::size_t qid = cc_pair_lookup[j * n_occ + l];
              if (qid == kInvalidPair) continue;
              const auto& sq = pairs[qid];
              const std::size_t rl = sq.r_pno;
              const double w_sq = pair_cc_weight(sq);
              if (rl == 0 || w_sq <= 0.0) continue;

              std::vector<double> q_jl_loc;
              const double* q_jl_ptr = sq.q_pno.data();
              if (do_loc_k) {
                gather_pair_q_k(qid, q_jl_loc);
                q_jl_ptr = q_jl_loc.data();
              }

              std::vector<double> kq(m_k * rl, 0.0);
              tensor::cpu_gemm('N', 'N', m_k, rl, m_k, k_kl_loc.data(), q_jl_ptr, kq.data(), 1.0,
                               0.0, plan);

              const char tr_w1 = (j <= l) ? 'T' : 'N';
              const char tr_w2 = (j <= l) ? 'N' : 'T';
              std::vector<double> sq_tc;
              build_coupled_t2(sq, sq_tc);
              std::vector<double> e1(m_k * rl, 0.0), e2(m_k * rl, 0.0);
              tensor::cpu_gemm('N', tr_w1, m_k, rl, rl, kq.data(), sq_tc.data(), e1.data(), 1.0,
                               0.0, plan);
              tensor::cpu_gemm('N', tr_w2, m_k, rl, rl, kq.data(), sq_tc.data(), e2.data(), 1.0,
                               0.0, plan);

              tensor::cpu_gemm('N', 'T', m_k, m_k, rl, e1.data(), q_jl_ptr, w1_ex_j[s].data(), -0.5,
                               1.0, plan);
              tensor::cpu_gemm('N', 'T', m_k, m_k, rl, e2.data(), q_jl_ptr, w2_j[s].data(), -0.5,
                               1.0, plan);
              stats.contraction_flops += 2 * (mk_sq * rl + 2 * m_k * rl * rl + 2 * mk_sq * rl);
            }
          }

          // 2) Add bare g_vvoo[b, c, k, j] = sum_P m_kj[P] * bt_vv[P, b, c] WITHOUT global bt_vv
          //    (via exact identity b_vv^T m_kj - T1^T (b_ov^T m_kj)) and contract w1_ex_j[s],
          //    w2_j[s] via compiler-generated run_sparse_cc_pair_exchange_ring_cpu!
          std::vector<double> m_ov(ov, 0.0);
          for (std::size_t s = 0; s < nj; ++s) {
            const std::size_t j = j_list[s];
            for (std::size_t p = 0; p < naux; ++p) m_kj[p] = bt_oo[p * oo + k * n_occ + j];
            tensor::cpu_gemv('T', naux, vv, b_vv.data(), m_kj.data(), g_bc.data(), 1.0, 0.0, plan);
            if (t1_nonzero) {
              tensor::cpu_gemv('T', naux, ov, b_ov.data(), m_kj.data(), m_ov.data(), 1.0, 0.0,
                               plan);
              tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, t1.data(), m_ov.data(), g_bc.data(),
                               -1.0, 1.0, plan);
              stats.contraction_flops += 2 * (naux * ov + vv * n_occ);
            }
            if (do_loc_k) {
              std::vector<double> ug(m_k * n_vir, 0.0), ugu(mk_sq, 0.0);
              tensor::cpu_gemm('N', 'N', m_k, n_vir, n_vir, uv_sub.data(), g_bc.data(), ug.data(),
                               1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'T', m_k, m_k, n_vir, ug.data(), uv_sub.data(), ugu.data(), 1.0,
                               0.0, plan);
              for (std::size_t c = 0; c < m_k; ++c) {
                for (std::size_t b = 0; b < m_k; ++b) w2_j[s][c * m_k + b] += ugu[b * m_k + c];
              }
              stats.contraction_flops += 2 * (naux * vv + m_k * vv + mk_sq * n_vir);
            } else {
              for (std::size_t c = 0; c < n_vir; ++c) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  w2_j[s][c * n_vir + b] += g_bc[b * n_vir + c];
                }
              }
              stats.contraction_flops += 2 * naux * vv;
            }

            const auto& w1_ex_kj = w1_ex_j[s];
            const auto& w2_kj = w2_j[s];

            for (std::size_t i : cc_neighbors[j]) {
              const std::size_t pid_ik = cc_pair_lookup[i * n_occ + k];
              if (pid_ik == kInvalidPair) continue;
              const std::size_t pid_ij = cc_pair_lookup[i * n_occ + j];
              if (pid_ij == kInvalidPair) continue;

              const auto& sp_ij = pairs[pid_ij];
              const auto& sp_ik = pairs[pid_ik];
              const std::size_t r_ij = sp_ij.r_pno;
              const std::size_t r_ik = sp_ik.r_pno;
              if (r_ij == 0 || r_ik == 0 || pair_cc_weight(sp_ik) <= 0.0) continue;

              std::vector<double> q_ij_loc, q_ik_loc;
              const double* q_ij_ptr = sp_ij.q_pno.data();
              const double* q_ik_ptr = sp_ik.q_pno.data();
              if (do_loc_k) {
                gather_pair_q_k(pid_ij, q_ij_loc);
                gather_pair_q_k(pid_ik, q_ik_loc);
                q_ij_ptr = q_ij_loc.data();
                q_ik_ptr = q_ik_loc.data();
              }

              // Project w1_ex_kj and w2_kj to [r_ik, r_ij] = Q_ik^T * W_kj * Q_ij.
              std::vector<double> tmp_vr(m_k * r_ij, 0.0);
              std::vector<double> w1_p(r_ik * r_ij, 0.0), w2_p(r_ik * r_ij, 0.0);
              tensor::cpu_gemm('N', 'N', m_k, r_ij, m_k, w1_ex_kj.data(), q_ij_ptr, tmp_vr.data(),
                               1.0, 0.0, plan);
              tensor::cpu_gemm('T', 'N', r_ik, r_ij, m_k, q_ik_ptr, tmp_vr.data(), w1_p.data(), 1.0,
                               0.0, plan);
              tensor::cpu_gemm('N', 'N', m_k, r_ij, m_k, w2_kj.data(), q_ij_ptr, tmp_vr.data(), 1.0,
                               0.0, plan);
              tensor::cpu_gemm('T', 'N', r_ik, r_ij, m_k, q_ik_ptr, tmp_vr.data(), w2_p.data(), 1.0,
                               0.0, plan);

              const auto& s_ij_ik = get_pno_overlap(pid_ij, pid_ik);

              // Directed T_{ik}, smoothly weighted for both pair_energy_lo and pno_lo.
              std::vector<double> tc_ik;
              build_coupled_t2(sp_ik, tc_ik);
              std::vector<double> t_ik(r_ik * r_ik, 0.0);
              for (std::size_t a = 0; a < r_ik; ++a) {
                for (std::size_t c = 0; c < r_ik; ++c) {
                  t_ik[a * r_ik + c] = (i <= k) ? tc_ik[a * r_ik + c] : tc_ik[c * r_ik + a];
                }
              }

              // Execute ring1 (into H[i, j]) & ring2 (into H[j, i]) via compiler AOT kernel!
              const std::size_t req_ex =
                  sparse_aot::sparse_cc_pair_exchange_ring_arena_elements(1, 1, r_ij, r_ik);
              ensure_aot_arena(aot_arena, req_ex);
              const auto ex_out = sparse_aot::run_sparse_cc_pair_exchange_ring_cpu(
                  1, 1, r_ij, r_ik,
                  sparse_aot::sparse_cc_pair_exchange_ring_Inputs{.s_pq = s_ij_ik.data(),
                                                                  .t_q = t_ik.data(),
                                                                  .w1_qp = w1_p.data(),
                                                                  .w2_qp = w2_p.data()},
                  aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
              std::vector<double>& h_dst_ij = (i <= j) ? h_ij[pid_ij] : h_ji[pid_ij];
              std::vector<double>& h_dst_ji = (j <= i) ? h_ij[pid_ij] : h_ji[pid_ij];
              for (std::size_t idx = 0; idx < r_ij * r_ij; ++idx) {
                h_dst_ij[idx] += ex_out.h_ij[idx];
                h_dst_ji[idx] += ex_out.h_ji[idx];
              }
              const std::size_t work_ex =
                  sparse_aot::sparse_cc_pair_exchange_ring_contraction_work(1, 1, r_ij, r_ik);
              stats.ccsd_local_contraction_flops += work_ex;
              stats.contraction_flops +=
                  2 * (2 * m_k * m_k * r_ij + 2 * r_ik * r_ij * m_k) + work_ex;
              stats.ccsd_transferred_elements += r_ij * r_ik;
            }
          }
        }
      }

      // Symmetrize H_ij + H_ji^T into r2_pno[pid].
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) continue;
        if (sp.i == sp.j) {
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
              r2_pno[pid][a * r + b] += h_ij[pid][a * r + b] + h_ij[pid][b * r + a];
            }
          }
        } else {
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
              r2_pno[pid][a * r + b] += h_ij[pid][a * r + b] + h_ji[pid][b * r + a];
            }
          }
        }
      }
    }  // end if (!use_cc_lfit)

    // ------------------------------------------------------------------------------------------
    // Step 4.5: Apply SmoothQuintic / HardPnoMp2Recovery residual weighting, precondition, & DIIS.
    // ------------------------------------------------------------------------------------------
    std::vector<double> f1(ov, 0.0);
    std::vector<double> dt1(ov, 0.0);
    double rsq = 0.0;

    for (std::size_t i = 0; i < n_occ; ++i) {
      const double f_ii = f_loc[i * n_mo + i];
      const std::size_t pid_ii = pair_lookup[i * n_occ + i];
      if (!use_singles_filter) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double fv = r1[i * n_vir + a];
          f1[i * n_vir + a] = fv;
          rsq += fv * fv;
          dt1[i * n_vir + a] = -fv / (eps_vir[a] - f_ii);
        }
      } else if (pid_ii == kInvalidPair || pairs[pid_ii].r_pno == 0) {
        // Zero active PNOs on diagonal pair (i, i) under filtered singles: pin T1[i] -> 0.
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double fv = options.kappa * t1[i * n_vir + a];
          f1[i * n_vir + a] = fv;
          rsq += fv * fv;
          dt1[i * n_vir + a] = -t1[i * n_vir + a];
        }
      } else {
        const auto& sp_ii = pairs[pid_ii];
        const std::size_t r = sp_ii.r_pno;
        // Project T1[i] and R1[i] into diagonal pair (i, i)'s PNO basis Q_ii.
        std::vector<double> t1_p(r, 0.0), r1_p(r, 0.0), f1_p(r, 0.0), dt1_p(r, 0.0);
        tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), t1.data() + i * n_vir, t1_p.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), r1.data() + i * n_vir, r1_p.data(), 1.0,
                         0.0, plan);
        for (std::size_t p = 0; p < r; ++p) {
          const double w = sp_ii.w_pair * sp_ii.w_pno[p];
          const double fv = (1.0 - w) * options.kappa * t1_p[p] + w * r1_p[p];
          f1_p[p] = fv;
          rsq += fv * fv;
          const double gap = std::max(0.05, sp_ii.eps_pno[p] - f_ii);
          dt1_p[p] = -fv / ((1.0 - w) * options.kappa + w * gap);
        }
        // Keep T1[i] strictly inside Q_ii by projecting any orthogonal leakage back to zero.
        std::vector<double> t1_proj(n_vir, 0.0), dt1_proj(n_vir, 0.0);
        tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), t1_p.data(), t1_proj.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), dt1_p.data(), dt1_proj.data(), 1.0, 0.0,
                         plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          dt1[i * n_vir + a] = (t1_proj[a] - t1[i * n_vir + a]) + dt1_proj[a];
        }
      }
    }

    std::vector<double> t2_packed(t2_packed_len, 0.0);
    std::vector<double> dt2_packed(t2_packed_len, 0.0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      const double f_ii = f_loc[sp.i * n_mo + sp.i];
      const double f_jj = f_loc[sp.j * n_mo + sp.j];
      const std::size_t off = t2_offsets[pid];

      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          const std::size_t idx = a * r + b;
          const double w = (options.mode == SmoothPnoMode::FullCanonical)
                               ? 1.0
                               : (sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b]);
          const double fv =
              (1.0 - w) * options.kappa * (sp.t2_pno[idx] - sp.t0_pno[idx]) + w * r2_pno[pid][idx];
          rsq += fv * fv;
          const double gap = std::max(0.05, sp.eps_pno[a] + sp.eps_pno[b] - f_ii - f_jj);
          const double denom = (1.0 - w) * options.kappa + w * gap;
          const double dt = -fv / denom;
          dt2_packed[off + idx] = dt;
          t2_packed[off + idx] = sp.t2_pno[idx] + dt;
        }
      }
    }

    const std::size_t total_dof = std::max<std::size_t>(1, ov + t2_packed_len);
    const double res_rms = std::sqrt(rsq / static_cast<double>(total_dof));
    const double curr_energy = (iter == 1) ? prev_energy : eval_ccsd_corr_energy();
    const double d_e = (iter == 1) ? 0.0 : std::abs(curr_energy - prev_energy);
    result.ccsd_iterations = iter;
    result.ccsd_residual_norm = res_rms;

    // Certify residual and energy convergence on the SAME current iterate and return it directly
    // without applying another Jacobi/DIIS update!
    if (res_rms < options.ccsd_amplitude_tolerance && d_e < options.ccsd_energy_tolerance) {
      converged_energy = curr_energy;
      ccsd_converged = true;
      if (options.export_ccsd_adjoint_state) {
        r1_last = r1;
        f_oo_last = f_oo;
        r2_pno_last = r2_pno;
      }
      break;
    }
    prev_energy = curr_energy;

    // Apply preconditioned step + Pulay DIIS over packed (t1, t2_pno) to produce the next iterate.
    std::vector<double> t1_next(ov, 0.0);
    for (std::size_t k = 0; k < ov; ++k) t1_next[k] = t1[k] + dt1[k];
    t1 = t1_next;

    if (max_ccsd_diis > 0) {
      std::vector<double> vec(ov + t2_packed_len, 0.0);
      std::vector<double> err(ov + t2_packed_len, 0.0);
      std::copy_n(t1_next.data(), ov, vec.data());
      std::copy_n(t2_packed.data(), t2_packed_len, vec.data() + ov);
      std::copy_n(dt1.data(), ov, err.data());
      std::copy_n(dt2_packed.data(), t2_packed_len, err.data() + ov);

      while (ccsd_diis_vecs.size() >= max_ccsd_diis) {
        ccsd_diis_vecs.erase(ccsd_diis_vecs.begin());
        ccsd_diis_errs.erase(ccsd_diis_errs.begin());
      }
      ccsd_diis_vecs.push_back(std::move(vec));
      ccsd_diis_errs.push_back(std::move(err));

      extrapolate_pulay_diis(ccsd_diis_vecs, ccsd_diis_errs, t1, t2_packed, ov, t2_packed_len);
    }

    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      std::copy_n(t2_packed.data() + t2_offsets[pid], r * r, sp.t2_pno.data());
      if (sp.i == sp.j) {
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t b = a + 1; b < r; ++b) {
            const double s = 0.5 * (sp.t2_pno[a * r + b] + sp.t2_pno[b * r + a]);
            sp.t2_pno[a * r + b] = s;
            sp.t2_pno[b * r + a] = s;
          }
        }
      }
    }
  }
  if (!ccsd_converged) {
    throw std::runtime_error("SparseDlpno CCSD failed to converge: rms=" +
                             std::to_string(result.ccsd_residual_norm));
  }

  result.ccsd_corr_energy = converged_energy;
  result.local_cc_increment_energy = result.ccsd_corr_energy - result.mp2_corr_energy;
  timing.ccsd_sec = elapsed_sec(t_ccsd_start, Clock::now());
  stats.ccsd_used_localized_dressing = true;
  stats.ccsd_sec_per_iter = (result.ccsd_iterations > 0)
                                ? (timing.ccsd_sec / static_cast<double>(result.ccsd_iterations))
                                : 0.0;
  if (dress_occ_loc_count > 0) {
    stats.ccsd_mean_active_occ_loc =
        static_cast<double>(dress_occ_loc_sum) / static_cast<double>(dress_occ_loc_count);
  }
  if (options.export_ccsd_adjoint_state) {
    auto& st = result.ccsd_adjoint_state;
    st.n_occ = n_occ;
    st.n_vir = n_vir;
    st.n_aux = naux;
    st.t1 = t1;
    st.r1_final = std::move(r1_last);
    st.f_oo_final = std::move(f_oo_last);
    st.f_vv_pairs = std::move(f_vv_pairs);
    st.r2_pno_final = std::move(r2_pno_last);
    st.t2_pno.resize(n_pairs);
    st.q_pno.resize(n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      st.t2_pno[pid] = pairs[pid].t2_pno;
      st.q_pno[pid] = pairs[pid].q_pno;
    }
    st.overlapping_pairs = overlapping_pairs;
  }

  // Release Stage 4 CCSD scratch, DIIS history, and PNO overlap cache before Stage 5 triples so
  // they do not remain live alongside TNO/T3 allocations.
  ccsd_diis_vecs.clear();
  ccsd_diis_vecs.shrink_to_fit();
  ccsd_diis_errs.clear();
  ccsd_diis_errs.shrink_to_fit();
  bt_oo.clear();
  bt_oo.shrink_to_fit();
  bt_vo.clear();
  bt_vo.shrink_to_fit();
  f_t.clear();
  f_t.shrink_to_fit();
  x_pair_ij.clear();
  x_pair_ij.shrink_to_fit();
  x_pair_ji.clear();
  x_pair_ji.shrink_to_fit();
  f_vv_pairs.clear();
  f_vv_pairs.shrink_to_fit();
  xa_q.clear();
  xa_q.shrink_to_fit();
  xb_q.clear();
  xb_q.shrink_to_fit();
  bvo_q_i.clear();
  bvo_q_i.shrink_to_fit();
  bvo_q_j.clear();
  bvo_q_j.shrink_to_fit();
  aot_arena.clear();
  aot_arena.shrink_to_fit();
  pno_overlaps.clear();
  local_cc_ctx.clear_pno_overlap_cache();
  if (!options.compute_forces) {
    u_pno.clear();
    u_pno.shrink_to_fit();
    ao_pno_u.clear();
    ao_pno_u.shrink_to_fit();
    b_ov_u.clear();
    b_ov_u.shrink_to_fit();
  }

  // ============================================================================================
  // Stage 5: Sparse Bounded TNO Perturbative Triples (T0) and Iterative (T1)
  //   - Never allocates O^3 V^3!
  //   - Enumerates active unique triples i <= j <= k via CSR pair adjacency (O(N) in chains).
  //   - (T0) streams one triple at a time in O(r_tno^3) scratch (0 persistent T3 bytes).
  //   - (T1) stores only active compressed r_tno^3 blocks bounded by host_memory_budget_bytes.
  // ============================================================================================
  std::vector<SparseTriple> triples;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::size_t> triple_lookup;
  bool use_trip_lfit = false;
  std::vector<std::vector<double>> c_pno_ao_t;
  std::vector<std::vector<std::size_t>> ao_pno_t;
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

#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda) flush_fwd_cuda_telemetry();
#endif
  stats.local_3c_blocks_built = local_3c.blocks_built;
  stats.local_3c_storage_bytes = local_3c.storage_bytes;
  timing.local_3c_build_sec = local_3c.build_sec;
  stats.execution_backend = stats.used_cuda ? "cuda" : "cpu";
  result.total_corr_energy = result.ccsd_corr_energy + result.triples_energy;
  result.total_energy = result.hf_energy + result.total_corr_energy;

  if (options.compute_forces) {
    SparseReverseState rev{};
    rev.forward_live_bytes = checked_add_size(
        checked_add_size(base_df_bytes, pno_state_bytes, "forward base+pno"),
        checked_add_size(bvv_pno_bytes, stats.peak_triples_bytes, "forward bvv+triples"),
        "forward live bytes");
    rev.ref = &ref;
    rev.pm = &pm;
    rev.do_localize = do_localize;
    rev.n_frz = n_frz;
    rev.n_occ = n_occ;
    rev.n_vir = n_vir;
    rev.n_mo = n_mo;
    rev.n_mo_full = n_mo_full;
    rev.nbf = nbf;
    rev.naux = naux;
    rev.n_atoms = n_atoms;
    rev.u_loc = &u_loc;
    rev.c_occ_can = &c_occ_can;
    rev.l_occ = &l_occ;
    rev.c_vir = &c_vir;
    rev.eps_vir = &eps_vir;
    rev.f_loc = &f_loc;
    rev.s_half = &s_half;
    rev.u_v = &u_v;
    rev.sl = &sl;
    rev.d_atom = &d_atom;
    rev.ao_atoms = &ao_atoms;
    rev.aux_atoms = &aux_atoms;
    rev.w_pao_i = &w_pao_i;
    rev.w_fit_atom = &w_fit_atom;
    rev.retained_sub = &retained_sub;
    rev.pairs = &pairs;
    rev.pair_lookup = &pair_lookup;
    rev.occ_neighbors = &occ_neighbors;
    rev.cc_pair_lookup = &cc_pair_lookup;
    rev.cc_neighbors = &cc_neighbors;
    rev.two_hop_neighbors = &two_hop_neighbors;
    rev.overlapping_pairs = &overlapping_pairs;
    rev.need_global_b_mo = need_global_b_mo;
    rev.use_ao_ring = use_ao_ring;
    rev.use_trip_lfit = use_trip_lfit;
    rev.use_cc_lfit = use_cc_lfit;
    rev.b_oo = &b_oo;
    rev.b_ov = &b_ov;
    rev.b_vv = &b_vv;
    rev.b_ov_by_occ = &b_ov_by_occ;
    rev.h_eff = &h_eff;
    rev.t1 = &t1;
    rev.u_pno = &u_pno;
    rev.ao_pno_u = &ao_pno_u;
    rev.b_ov_u = &b_ov_u;
    rev.c_pno_ao_t = &c_pno_ao_t;
    rev.ao_pno_t = &ao_pno_t;
    rev.local_3c_orb_half_ao = &local_3c.orb_half_ao;
    rev.local_3c_orb_aux_slot = &local_3c.orb_aux_slot;
    rev.local_cc_ctx = use_cc_lfit ? &local_cc_ctx : nullptr;
    rev.triples = &triples;
    rev.triple_lookup = &triple_lookup;
#if GENERATIVEQC_HAS_CUDA
    rev.cuda_ctx = sparse_cuda_ctx.get();
#endif
    compute_sparse_dlpno_forces_from_state(rev, options, result);
  }

  timing.total_sec = elapsed_sec(t_total_start, Clock::now());
  return result;
}

}  // namespace generativeqc::local_cc
