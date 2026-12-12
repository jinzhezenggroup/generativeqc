#include "posthf/smooth_dlpno_local_f12_uhf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_mp2_opp_spin_cpu.hpp"
#include "f12/generated_f12_mp2_same_spin_cpu.hpp"
#include "f12/generated_f12_ucc_f12_ab_cpu.hpp"
#include "f12/generated_f12_ucc_f12_ss_cpu.hpp"
#include "f12/generated_smooth_local_f12_cpu.hpp"
#include "f12/generated_smooth_local_f12_uhf_cpu.hpp"
#include "f12/generated_smooth_pno_cpu.hpp"
#include "f12/generated_smooth_uhf_pno_cpu.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/f12_ccsd_uhf_internal.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {
namespace {

namespace same_aot = generativeqc::f12::same_spin_generated;
namespace opp_aot = generativeqc::f12::opp_spin_generated;
namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
namespace f12_ss_aot = generativeqc::f12::ucc_f12_ss_aot;
namespace f12_ab_aot = generativeqc::f12::ucc_f12_ab_aot;
namespace lf12_aot = generativeqc::local_cc::smooth_local_f12_aot;
namespace ulf12_aot = generativeqc::local_cc::smooth_local_f12_uhf_aot;
namespace pno_aot = generativeqc::cc::smooth_pno_aot;
namespace uhf_pno_aot = generativeqc::cc::smooth_uhf_pno_aot;

using Clock = std::chrono::steady_clock;
double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}

std::vector<int> ao_atom_map(const core::System& sys,
                             generativeqc_basis_representation repr_override) {
  std::vector<int> map;
  for (const auto& shell : sys.shells) {
    const std::size_t l = shell.angular_momentum;
    const std::size_t n =
        (repr_override == GENERATIVEQC_BASIS_SPHERICAL) ? (2 * l + 1) : ((l + 1) * (l + 2) / 2);
    for (std::size_t k = 0; k < n; ++k) map.push_back(static_cast<int>(shell.atom_index));
  }
  return map;
}

std::vector<int> ao_atom_map(const core::System& sys) {
  return ao_atom_map(sys, sys.basis_representation);
}

// Build full [n_dim, n_dim] orthogonal rotation matrix R that equals U on `active_idx` and I
// elsewhere (leaves frozen core, virtuals, and CABS untouched).
std::vector<double> build_embedded_rotation(std::size_t n_dim,
                                            const std::vector<std::size_t>& active_idx,
                                            const std::vector<double>& u_act) {
  std::vector<double> r(n_dim * n_dim, 0.0);
  for (std::size_t p = 0; p < n_dim; ++p) r[p * n_dim + p] = 1.0;
  const std::size_t n_act = active_idx.size();
  for (std::size_t p = 0; p < n_act; ++p) {
    for (std::size_t q = 0; q < n_act; ++q) {
      r[active_idx[p] * n_dim + active_idx[q]] = u_act[p * n_act + q];
    }
  }
  return r;
}

// Apply M_rot = R_l^T * M * R_r ([n_l, n_r]).
std::vector<double> rotate_matrix_lr(std::size_t n_l, std::size_t n_r,
                                     const std::vector<double>& r_l, const std::vector<double>& m,
                                     const std::vector<double>& r_r,
                                     const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(n_l * n_r, 0.0), out(n_l * n_r, 0.0);
  tensor::cpu_gemm('T', 'N', n_l, n_r, n_l, r_l.data(), m.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n_l, n_r, n_r, tmp.data(), r_r.data(), out.data(), 1.0, 0.0, plan);
  return out;
}

// Pull back bar_m_rot for M_rot = R_l^T * M * R_r into bar_m, bar_u_l, bar_u_r.
void pullback_rotate_matrix_lr(std::size_t n_l, std::size_t n_r,
                               const std::vector<std::size_t>& act_l,
                               const std::vector<std::size_t>& act_r,
                               const std::vector<double>& r_l, const std::vector<double>& r_r,
                               const std::vector<double>& m, const std::vector<double>& bar_m_rot,
                               std::vector<double>& bar_m, std::vector<double>& bar_u_l,
                               std::vector<double>& bar_u_r, const tensor::CpuLinalgPlan& plan) {
  // bar_M += R_l * bar_M_rot * R_r^T
  std::vector<double> tmp(n_l * n_r, 0.0);
  tensor::cpu_gemm('N', 'N', n_l, n_r, n_l, r_l.data(), bar_m_rot.data(), tmp.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', n_l, n_r, n_r, tmp.data(), r_r.data(), bar_m.data(), 1.0, 1.0, plan);
  // bar_R_l += M * R_r * bar_M_rot^T
  if (!bar_u_l.empty()) {
    std::vector<double> mr(n_l * n_r, 0.0), br_l(n_l * n_l, 0.0);
    tensor::cpu_gemm('N', 'N', n_l, n_r, n_r, m.data(), r_r.data(), mr.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_l, n_l, n_r, mr.data(), bar_m_rot.data(), br_l.data(), 1.0, 0.0,
                     plan);
    const std::size_t nl_act = act_l.size();
    for (std::size_t p = 0; p < nl_act; ++p)
      for (std::size_t q = 0; q < nl_act; ++q)
        bar_u_l[p * nl_act + q] += br_l[act_l[p] * n_l + act_l[q]];
  }
  // bar_R_r += M^T * R_l * bar_M_rot
  if (!bar_u_r.empty()) {
    std::vector<double> mtr(n_r * n_l, 0.0), br_r(n_r * n_r, 0.0);
    tensor::cpu_gemm('T', 'N', n_r, n_l, n_l, m.data(), r_l.data(), mtr.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_r, n_r, n_l, mtr.data(), bar_m_rot.data(), br_r.data(), 1.0, 0.0,
                     plan);
    const std::size_t nr_act = act_r.size();
    for (std::size_t p = 0; p < nr_act; ++p)
      for (std::size_t q = 0; q < nr_act; ++q)
        bar_u_r[p * nr_act + q] += br_r[act_r[p] * n_r + act_r[q]];
  }
}

// Rotate per-occupied [n_occ_full][n_aux, n_ri] tensor by U on active occupied slice AND right RI
// active occupied columns.
std::vector<std::vector<double>> rotate_occ_slices(const std::vector<std::vector<double>>& src,
                                                   std::size_t n_occ_full, std::size_t n_aux,
                                                   std::size_t n_ri,
                                                   const std::vector<std::size_t>& active_occ,
                                                   const std::vector<double>& u_act) {
  const std::size_t n_act = active_occ.size();
  auto dst = src;
  if (n_act <= 1) return dst;
  // Step 1: Rotate left occupied slice index (active_occ only).
  std::vector<std::vector<double>> step1 = src;
  for (std::size_t i = 0; i < n_act; ++i) {
    const std::size_t ifull = active_occ[i];
    std::fill(step1[ifull].begin(), step1[ifull].end(), 0.0);
    for (std::size_t k = 0; k < n_act; ++k) {
      const double u_ki = u_act[k * n_act + i];
      if (u_ki == 0.0) continue;
      const auto& s_k = src[active_occ[k]];
      for (std::size_t q = 0; q < n_aux * n_ri; ++q) step1[ifull][q] += u_ki * s_k[q];
    }
  }
  // Step 2: Rotate right RI index p in active_occ for ALL n_occ_full slices.
  dst = step1;
  for (std::size_t idx = 0; idx < n_occ_full; ++idx) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      const double* srow = step1[idx].data() + a * n_ri;
      double* drow = dst[idx].data() + a * n_ri;
      for (std::size_t j = 0; j < n_act; ++j) {
        double acc = 0.0;
        for (std::size_t l = 0; l < n_act; ++l) acc += srow[active_occ[l]] * u_act[l * n_act + j];
        drow[active_occ[j]] = acc;
      }
    }
  }
  return dst;
}

// Exact reverse-mode VJP of rotate_occ_slices: takes bar_rot [n_aux, n_occ_full, n_ri] and
// accumulates into bar_can [n_aux, n_occ_full, n_ri] and bar_u [n_act, n_act].
void pullback_rotate_occ_slices(const std::vector<std::vector<double>>& src,
                                const std::vector<double>& bar_rot, std::size_t n_occ_full,
                                std::size_t n_aux, std::size_t n_ri,
                                const std::vector<std::size_t>& active_occ,
                                const std::vector<double>& u_act, std::vector<double>& bar_can,
                                std::vector<double>& bar_u) {
  const std::size_t n_act = active_occ.size();
  if (n_act <= 1) {
    for (std::size_t k = 0; k < bar_rot.size(); ++k) bar_can[k] += bar_rot[k];
    return;
  }
  // Reconstruct step1 (left-rotated only) for Step 2's bar_u contribution.
  std::vector<std::vector<double>> step1 = src;
  for (std::size_t i = 0; i < n_act; ++i) {
    const std::size_t ifull = active_occ[i];
    std::fill(step1[ifull].begin(), step1[ifull].end(), 0.0);
    for (std::size_t k = 0; k < n_act; ++k) {
      const double u_ki = u_act[k * n_act + i];
      if (u_ki == 0.0) continue;
      const auto& s_k = src[active_occ[k]];
      for (std::size_t q = 0; q < n_aux * n_ri; ++q) step1[ifull][q] += u_ki * s_k[q];
    }
  }
  // Pull back Step 2 (right RI index): bar_step1 [n_aux, n_occ_full, n_ri], bar_u.
  std::vector<double> bar_step1 = bar_rot;
  for (std::size_t idx = 0; idx < n_occ_full; ++idx) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      const double* srow = step1[idx].data() + a * n_ri;
      const double* brow = bar_rot.data() + (a * n_occ_full + idx) * n_ri;
      double* b1row = bar_step1.data() + (a * n_occ_full + idx) * n_ri;
      for (std::size_t l = 0; l < n_act; ++l) {
        double acc = 0.0;
        const double sl = srow[active_occ[l]];
        for (std::size_t j = 0; j < n_act; ++j) {
          const double bj = brow[active_occ[j]];
          acc += bj * u_act[l * n_act + j];
          bar_u[l * n_act + j] += sl * bj;
        }
        b1row[active_occ[l]] = acc;
      }
    }
  }
  // Pull back Step 1 (left occupied slice index): frozen slices pass straight through.
  std::vector<bool> is_active(n_occ_full, false);
  for (std::size_t idx : active_occ) is_active[idx] = true;
  for (std::size_t idx = 0; idx < n_occ_full; ++idx) {
    if (!is_active[idx]) {
      for (std::size_t a = 0; a < n_aux; ++a) {
        const double* b1 = bar_step1.data() + (a * n_occ_full + idx) * n_ri;
        double* bc = bar_can.data() + (a * n_occ_full + idx) * n_ri;
        for (std::size_t p = 0; p < n_ri; ++p) bc[p] += b1[p];
      }
    }
  }
  for (std::size_t i = 0; i < n_act; ++i) {
    const std::size_t ifull = active_occ[i];
    for (std::size_t k = 0; k < n_act; ++k) {
      const std::size_t kfull = active_occ[k];
      const double u_ki = u_act[k * n_act + i];
      const auto& s_k = src[kfull];
      double bu = 0.0;
      for (std::size_t a = 0; a < n_aux; ++a) {
        const double* b1 = bar_step1.data() + (a * n_occ_full + ifull) * n_ri;
        double* bc = bar_can.data() + (a * n_occ_full + kfull) * n_ri;
        const double* sk_a = s_k.data() + a * n_ri;
        for (std::size_t p = 0; p < n_ri; ++p) {
          bc[p] += u_ki * b1[p];
          bu += sk_a[p] * b1[p];
        }
      }
      bar_u[k * n_act + i] += bu;
    }
  }
}

// Rotate [n_aux, n_mo, n_mo] tensor by R_obs^T * M_a * R_obs on each auxiliary slice.
std::vector<double> rotate_obs_3c(const std::vector<double>& src, std::size_t n_aux,
                                  std::size_t n_mo, const std::vector<double>& r_obs,
                                  const tensor::CpuLinalgPlan& plan) {
  std::vector<double> dst(src.size(), 0.0);
  std::vector<double> tmp(n_mo * n_mo, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    const double* s = src.data() + a * n_mo * n_mo;
    double* d = dst.data() + a * n_mo * n_mo;
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, r_obs.data(), s, tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp.data(), r_obs.data(), d, 1.0, 0.0, plan);
  }
  return dst;
}

void pullback_rotate_obs_3c(const std::vector<double>& src, const std::vector<double>& bar_rot,
                            std::size_t n_aux, std::size_t n_mo,
                            const std::vector<std::size_t>& active_occ,
                            const std::vector<double>& r_obs, std::vector<double>& bar_can,
                            std::vector<double>& bar_u, const tensor::CpuLinalgPlan& plan) {
  if (bar_rot.empty()) return;
  const std::size_t n_act = active_occ.size();
  std::vector<double> tmp(n_mo * n_mo, 0.0), sr(n_mo * n_mo, 0.0), br(n_mo * n_mo, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    const double* s = src.data() + a * n_mo * n_mo;
    const double* b = bar_rot.data() + a * n_mo * n_mo;
    double* bc = bar_can.data() + a * n_mo * n_mo;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, r_obs.data(), b, tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp.data(), r_obs.data(), bc, 1.0, 1.0, plan);
    if (n_act > 1) {
      // M_rot = R^T M R -> bar_R += M R bar_M_rot^T + M^T R bar_M_rot
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, s, r_obs.data(), sr.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, sr.data(), b, br.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, s, r_obs.data(), sr.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, sr.data(), b, br.data(), 1.0, 1.0, plan);
      for (std::size_t p = 0; p < n_act; ++p)
        for (std::size_t q = 0; q < n_act; ++q)
          bar_u[p * n_act + q] += br[active_occ[p] * n_mo + active_occ[q]];
    }
  }
}

// Globally retained correlation metric subspace matching `metric_relative_threshold`, so
// full-support local fitting (w_p == 1) recovers the exact global truncated metric operator and
// reverse-mode pullback differentiates all retained/discarded spectral cross-terms (#3621 §2c).
struct GlobalMetricSubspace {
  std::size_t n_aux{0};
  std::size_t r_kept{0};
  bool truncated{false};
  tensor::CpuSymmetricEigenResult j_eig;
  std::vector<std::size_t> kept_idx;
  std::vector<double> s_kept;  // [n_aux, r_kept]
  std::vector<double> j_kept;  // [n_aux, n_aux] = S_kept diag(lam_kept) S_kept^T
};

GlobalMetricSubspace build_global_metric_subspace(const std::vector<double>& j_corr,
                                                  std::size_t n_aux, double rel_thresh,
                                                  bool used_inverse_cholesky_whitening,
                                                  const tensor::CpuLinalgPlan& plan) {
  GlobalMetricSubspace sub{};
  sub.n_aux = n_aux;
  if (n_aux == 0) return sub;
  if (used_inverse_cholesky_whitening) {
    // Global RI inverse-Cholesky retry retains all n_aux modes even when some metric eigenvalues
    // fall below metric_relative_threshold; keep full-support local fitting consistent with it.
    sub.r_kept = n_aux;
    sub.truncated = false;
    return sub;
  }
  sub.j_eig = tensor::cpu_symmetric_eigen(j_corr, n_aux, plan);
  double max_ev = 0.0;
  for (double ev : sub.j_eig.values) max_ev = std::max(max_ev, ev);
  const double cut = max_ev * std::max(0.0, rel_thresh);
  for (std::size_t k = 0; k < n_aux; ++k) {
    if (sub.j_eig.values[k] > cut) sub.kept_idx.push_back(k);
  }
  sub.r_kept = sub.kept_idx.size();
  sub.truncated = (sub.r_kept < n_aux);
  if (!sub.truncated) return sub;
  sub.s_kept.assign(n_aux * sub.r_kept, 0.0);
  std::vector<double> s_scaled(n_aux * sub.r_kept, 0.0);
  for (std::size_t a = 0; a < sub.r_kept; ++a) {
    const std::size_t k = sub.kept_idx[a];
    const double lam = sub.j_eig.values[k];
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double v = sub.j_eig.vectors[p * n_aux + k];
      sub.s_kept[p * sub.r_kept + a] = v;
      s_scaled[p * sub.r_kept + a] = v * lam;
    }
  }
  sub.j_kept.assign(n_aux * n_aux, 0.0);
  if (sub.r_kept > 0) {
    tensor::cpu_gemm('N', 'T', n_aux, n_aux, sub.r_kept, s_scaled.data(), sub.s_kept.data(),
                     sub.j_kept.data(), 1.0, 0.0, plan);
  }
  return sub;
}

void pullback_global_metric_subspace(const GlobalMetricSubspace& sub,
                                     const std::vector<double>& bar_j_kept,
                                     const std::vector<double>& bar_s_kept,
                                     std::vector<double>& bar_j_corr,
                                     const tensor::CpuLinalgPlan& plan) {
  if (!sub.truncated || sub.r_kept == 0) return;
  const std::size_t n = sub.n_aux;
  const std::size_t r = sub.r_kept;
  std::vector<double> bjk(n * n, 0.0);
  for (std::size_t p = 0; p < n; ++p)
    for (std::size_t q = 0; q < n; ++q)
      bjk[p * n + q] = 0.5 * (bar_j_kept[p * n + q] + bar_j_kept[q * n + p]);
  // Direct eigenvalue cotangents bar_lam[a] = s_a^T bjk s_a and total bar_s = bar_s_kept + 2 bjk s
  // diag(lam).
  std::vector<double> tmp_nr(n * r, 0.0);
  tensor::cpu_gemm('N', 'N', n, r, n, bjk.data(), sub.s_kept.data(), tmp_nr.data(), 1.0, 0.0, plan);
  std::vector<double> bar_s_tot = bar_s_kept;
  for (std::size_t a = 0; a < r; ++a) {
    const std::size_t ka = sub.kept_idx[a];
    const double la = sub.j_eig.values[ka];
    double blam = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      blam += sub.s_kept[p * r + a] * tmp_nr[p * r + a];
      bar_s_tot[p * r + a] += 2.0 * la * tmp_nr[p * r + a];
    }
    for (std::size_t p = 0; p < n; ++p) {
      const double vp = sub.s_kept[p * r + a];
      for (std::size_t q = 0; q < n; ++q) {
        bar_j_corr[p * n + q] += blam * vp * sub.s_kept[q * r + a];
      }
    }
  }
  // Eigenvector pullback: V^T bar_s_tot [n, r] gives cross-terms (bar_v_a^T v_b)/(lam_a - lam_b).
  std::vector<double> vt_bs(n * r, 0.0);
  tensor::cpu_gemm('T', 'N', n, r, n, sub.j_eig.vectors.data(), bar_s_tot.data(), vt_bs.data(), 1.0,
                   0.0, plan);
  std::vector<double> coeff(n * n, 0.0);
  for (std::size_t a = 0; a < r; ++a) {
    const std::size_t ka = sub.kept_idx[a];
    const double la = sub.j_eig.values[ka];
    for (std::size_t kb = 0; kb < n; ++kb) {
      if (kb == ka) continue;
      const double diff = la - sub.j_eig.values[kb];
      if (std::abs(diff) <= 1.0e-14) continue;
      const double c = 0.5 * vt_bs[kb * r + a] / diff;
      coeff[kb * n + ka] += c;
      coeff[ka * n + kb] += c;
    }
  }
  std::vector<double> vc(n * n, 0.0);
  tensor::cpu_gemm('N', 'N', n, n, n, sub.j_eig.vectors.data(), coeff.data(), vc.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', n, n, n, vc.data(), sub.j_eig.vectors.data(), bar_j_corr.data(), 1.0,
                   1.0, plan);
}

// Compute embedded smooth pair-local correlation fitting operator
//   K = W * S_kept * (S_kept^T (W J_kept W + gamma (I - W^2)) S_kept)^+ * S_kept^T * W
// (reducing to W (W J W + gamma (I - W^2))^+ W when J_corr is untruncated) and retain the
// spectral decomposition of M_red for exact cutoff-aware Daleckii-Krein reverse pullback.
struct EmbeddedLocalFitOp {
  bool active{false};
  std::size_t r_dim{0};
  double spectral_cut{1.0e-14};
  std::vector<double> w_aux;       // [n_aux]
  std::vector<double> dw_ds;       // [n_aux]
  std::vector<double> m_inv_red;   // [r_dim, r_dim]
  std::vector<double> m_inv_full;  // [n_aux, n_aux] = S_kept m_inv_red S_kept^T
  std::vector<double> k_fit;       // [n_aux, n_aux]
  tensor::CpuSymmetricEigenResult m_eig;
  double eff_rank{0.0};
};

EmbeddedLocalFitOp build_embedded_local_fit(const std::vector<double>& j_corr,
                                            const GlobalMetricSubspace& sub, std::size_t n_aux,
                                            const std::vector<int>& aux_atoms, const double* d_i,
                                            const double* d_j, double fit_lo, double fit_hi,
                                            double fit_gamma, const tensor::CpuLinalgPlan& plan) {
  EmbeddedLocalFitOp op;
  op.active = true;
  op.w_aux.assign(n_aux, 0.0);
  op.dw_ds.assign(n_aux, 0.0);
  double rank_sum = 0.0;
  for (std::size_t p = 0; p < n_aux; ++p) {
    const int atom = aux_atoms[p];
    const double s = d_i[atom] + d_j[atom];
    op.w_aux[p] = quintic_smoothstep(s, fit_lo, fit_hi);
    op.dw_ds[p] = quintic_smoothstep_deriv(s, fit_lo, fit_hi);
    rank_sum += op.w_aux[p];
  }
  op.eff_rank = rank_sum;

  const std::vector<double>& j_src = sub.truncated ? sub.j_kept : j_corr;
  std::vector<double> m_full(n_aux * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double wp = op.w_aux[p];
    for (std::size_t q = 0; q < n_aux; ++q) {
      m_full[p * n_aux + q] = wp * j_src[p * n_aux + q] * op.w_aux[q];
    }
    m_full[p * n_aux + p] += fit_gamma * (1.0 - wp * wp);
  }

  op.r_dim = sub.truncated ? sub.r_kept : n_aux;
  op.m_inv_full.assign(n_aux * n_aux, 0.0);
  op.k_fit.assign(n_aux * n_aux, 0.0);
  if (op.r_dim == 0) return op;

  std::vector<double> m_red;
  if (sub.truncated) {
    std::vector<double> ms(n_aux * op.r_dim, 0.0);
    tensor::cpu_gemm('N', 'N', n_aux, op.r_dim, n_aux, m_full.data(), sub.s_kept.data(), ms.data(),
                     1.0, 0.0, plan);
    m_red.assign(op.r_dim * op.r_dim, 0.0);
    tensor::cpu_gemm('T', 'N', op.r_dim, op.r_dim, n_aux, sub.s_kept.data(), ms.data(),
                     m_red.data(), 1.0, 0.0, plan);
  } else {
    m_red = std::move(m_full);
  }
  for (std::size_t a = 0; a < op.r_dim; ++a) {
    for (std::size_t b = a + 1; b < op.r_dim; ++b) {
      const double sym = 0.5 * (m_red[a * op.r_dim + b] + m_red[b * op.r_dim + a]);
      m_red[a * op.r_dim + b] = m_red[b * op.r_dim + a] = sym;
    }
  }

  op.m_eig = tensor::cpu_symmetric_eigen(m_red, op.r_dim, plan);
  op.m_inv_red.assign(op.r_dim * op.r_dim, 0.0);
  std::vector<double> v_scaled(op.r_dim * op.r_dim, 0.0);
  for (std::size_t k = 0; k < op.r_dim; ++k) {
    const double inv_l = (op.m_eig.values[k] > op.spectral_cut) ? (1.0 / op.m_eig.values[k]) : 0.0;
    for (std::size_t p = 0; p < op.r_dim; ++p) {
      v_scaled[p * op.r_dim + k] = op.m_eig.vectors[p * op.r_dim + k] * inv_l;
    }
  }
  tensor::cpu_gemm('N', 'T', op.r_dim, op.r_dim, op.r_dim, v_scaled.data(), op.m_eig.vectors.data(),
                   op.m_inv_red.data(), 1.0, 0.0, plan);

  if (sub.truncated) {
    std::vector<double> sm(n_aux * op.r_dim, 0.0);
    tensor::cpu_gemm('N', 'N', n_aux, op.r_dim, op.r_dim, sub.s_kept.data(), op.m_inv_red.data(),
                     sm.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_aux, n_aux, op.r_dim, sm.data(), sub.s_kept.data(),
                     op.m_inv_full.data(), 1.0, 0.0, plan);
  } else {
    op.m_inv_full = op.m_inv_red;
  }
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t q = 0; q < n_aux; ++q) {
      op.k_fit[p * n_aux + q] = op.w_aux[p] * op.m_inv_full[p * n_aux + q] * op.w_aux[q];
    }
  }
  return op;
}

void pullback_embedded_local_fit(const EmbeddedLocalFitOp& op, const std::vector<double>& j_corr,
                                 const GlobalMetricSubspace& sub, std::size_t n_aux,
                                 const std::vector<int>& aux_atoms, double fit_gamma,
                                 const std::vector<double>& bar_k, std::vector<double>& bar_j_corr,
                                 std::vector<double>& bar_j_kept, std::vector<double>& bar_s_kept,
                                 double* bar_d_i, double* bar_d_j,
                                 const tensor::CpuLinalgPlan& plan) {
  if (!op.active || op.r_dim == 0) return;
  const std::size_t r = op.r_dim;
  std::vector<double> bk(n_aux * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t q = 0; q < n_aux; ++q) {
      bk[p * n_aux + q] = 0.5 * (bar_k[p * n_aux + q] + bar_k[q * n_aux + p]);
    }
  }
  std::vector<double> ba(n_aux * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p)
    for (std::size_t q = 0; q < n_aux; ++q)
      ba[p * n_aux + q] = op.w_aux[p] * bk[p * n_aux + q] * op.w_aux[q];

  std::vector<double> ba_red;
  if (sub.truncated) {
    std::vector<double> bas(n_aux * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_aux, r, n_aux, ba.data(), sub.s_kept.data(), bas.data(), 1.0, 0.0,
                     plan);
    // K = (W S_kept) M_red^+ (W S_kept)^T contributes 2 * ba * S_kept * M_red^+ to bar_s_kept.
    tensor::cpu_gemm('N', 'N', n_aux, r, r, bas.data(), op.m_inv_red.data(), bar_s_kept.data(), 2.0,
                     1.0, plan);
    ba_red.assign(r * r, 0.0);
    tensor::cpu_gemm('T', 'N', r, r, n_aux, sub.s_kept.data(), bas.data(), ba_red.data(), 1.0, 0.0,
                     plan);
  } else {
    ba_red = std::move(ba);
  }

  // Exact cutoff-aware Daleckii-Krein spectral pullback of f(M_red) = sum_{mu > cut} (1/mu) u u^T,
  // including both retained-retained (-1/(mu_a mu_b)) and retained-discarded (+1/(mu_a(mu_a -
  // mu_b))) contributions (#3621 §2c).
  std::vector<double> tmp_r(r * r, 0.0), g_eig(r * r, 0.0);
  tensor::cpu_gemm('T', 'N', r, r, r, op.m_eig.vectors.data(), ba_red.data(), tmp_r.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'N', r, r, r, tmp_r.data(), op.m_eig.vectors.data(), g_eig.data(), 1.0, 0.0,
                   plan);
  for (std::size_t a = 0; a < r; ++a) {
    const double la = op.m_eig.values[a];
    const bool ret_a = (la > op.spectral_cut);
    for (std::size_t b = 0; b < r; ++b) {
      const double lb = op.m_eig.values[b];
      const bool ret_b = (lb > op.spectral_cut);
      double d = 0.0;
      if (ret_a && ret_b) {
        d = -1.0 / (la * lb);
      } else if (ret_a && !ret_b) {
        d = 1.0 / (la * (la - lb));
      } else if (!ret_a && ret_b) {
        d = 1.0 / (lb * (lb - la));
      }
      g_eig[a * r + b] *= d;
    }
  }
  std::vector<double> bm_red(r * r, 0.0);
  tensor::cpu_gemm('N', 'N', r, r, r, op.m_eig.vectors.data(), g_eig.data(), tmp_r.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', r, r, r, tmp_r.data(), op.m_eig.vectors.data(), bm_red.data(), 1.0,
                   0.0, plan);

  const std::vector<double>& j_src = sub.truncated ? sub.j_kept : j_corr;
  std::vector<double> bm_full;
  if (sub.truncated) {
    // M_red = S_kept^T M_full S_kept contributes 2 * M_full * S_kept * bm_red to bar_s_kept.
    std::vector<double> m_full(n_aux * n_aux, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double wp = op.w_aux[p];
      for (std::size_t q = 0; q < n_aux; ++q) {
        m_full[p * n_aux + q] = wp * j_src[p * n_aux + q] * op.w_aux[q];
      }
      m_full[p * n_aux + p] += fit_gamma * (1.0 - wp * wp);
    }
    std::vector<double> ms(n_aux * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_aux, r, n_aux, m_full.data(), sub.s_kept.data(), ms.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', n_aux, r, r, ms.data(), bm_red.data(), bar_s_kept.data(), 2.0, 1.0,
                     plan);
    std::vector<double> sb(n_aux * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_aux, r, r, sub.s_kept.data(), bm_red.data(), sb.data(), 1.0, 0.0,
                     plan);
    bm_full.assign(n_aux * n_aux, 0.0);
    tensor::cpu_gemm('N', 'T', n_aux, n_aux, r, sb.data(), sub.s_kept.data(), bm_full.data(), 1.0,
                     0.0, plan);
    for (std::size_t p = 0; p < n_aux; ++p)
      for (std::size_t q = 0; q < n_aux; ++q)
        bar_j_kept[p * n_aux + q] += op.w_aux[p] * bm_full[p * n_aux + q] * op.w_aux[q];
  } else {
    bm_full = std::move(bm_red);
    for (std::size_t p = 0; p < n_aux; ++p)
      for (std::size_t q = 0; q < n_aux; ++q)
        bar_j_corr[p * n_aux + q] += op.w_aux[p] * bm_full[p * n_aux + q] * op.w_aux[q];
  }
  for (std::size_t p = 0; p < n_aux; ++p) {
    double bw = -2.0 * fit_gamma * op.w_aux[p] * bm_full[p * n_aux + p];
    for (std::size_t q = 0; q < n_aux; ++q) {
      bw += 2.0 * bk[p * n_aux + q] * op.w_aux[q] * op.m_inv_full[q * n_aux + p];
      bw += 2.0 * bm_full[p * n_aux + q] * op.w_aux[q] * j_src[q * n_aux + p];
    }
    const double bs = bw * op.dw_ds[p];
    const int atom = aux_atoms[p];
    bar_d_i[atom] += bs;
    bar_d_j[atom] += bs;
  }
}

// Basis-invariant smooth pair-local CABS+ projector:
//   M_cabs = 0.5 * C_cabs^T (W_ri S_ri + S_ri W_ri) C_cabs  [n_cabs, n_cabs].
struct LocalCabsOp {
  bool active{false};
  std::vector<double> w_ri;    // [n_ri_ao]
  std::vector<double> dw_ds;   // [n_ri_ao]
  std::vector<double> m_cabs;  // [n_cabs, n_cabs]
  double eff_rank{0.0};
};

LocalCabsOp build_local_cabs_op(const std::vector<double>& c_cabs, const std::vector<double>& s_ri,
                                std::size_t n_ri_ao, std::size_t n_cabs,
                                const std::vector<int>& ri_atoms, const double* d_i,
                                const double* d_j, double cabs_lo, double cabs_hi,
                                const tensor::CpuLinalgPlan& plan) {
  LocalCabsOp op;
  op.active = true;
  op.w_ri.assign(n_ri_ao, 0.0);
  op.dw_ds.assign(n_ri_ao, 0.0);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    const int atom = ri_atoms[mu];
    const double s = d_i[atom] + d_j[atom];
    op.w_ri[mu] = quintic_smoothstep(s, cabs_lo, cabs_hi);
    op.dw_ds[mu] = quintic_smoothstep_deriv(s, cabs_lo, cabs_hi);
  }
  std::vector<double> ws_sym(n_ri_ao * n_ri_ao, 0.0);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
      ws_sym[mu * n_ri_ao + nu] = 0.5 * (op.w_ri[mu] + op.w_ri[nu]) * s_ri[mu * n_ri_ao + nu];
    }
  }
  std::vector<double> tmp(n_ri_ao * n_cabs, 0.0);
  op.m_cabs.assign(n_cabs * n_cabs, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_ri_ao, ws_sym.data(), c_cabs.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_cabs, n_cabs, n_ri_ao, c_cabs.data(), tmp.data(), op.m_cabs.data(),
                   1.0, 0.0, plan);
  double tr = 0.0;
  for (std::size_t x = 0; x < n_cabs; ++x) tr += op.m_cabs[x * n_cabs + x];
  op.eff_rank = tr;
  return op;
}

void pullback_local_cabs_op(const LocalCabsOp& op, const std::vector<double>& c_cabs,
                            const std::vector<double>& s_ri, std::size_t n_ri_ao,
                            std::size_t n_cabs, const std::vector<int>& ri_atoms,
                            const std::vector<double>& bar_m, std::vector<double>& bar_c_cabs,
                            std::vector<double>& bar_s_ri, double* bar_d_i, double* bar_d_j,
                            const tensor::CpuLinalgPlan& plan) {
  if (!op.active || n_cabs == 0) return;
  std::vector<double> bm(n_cabs * n_cabs, 0.0);
  for (std::size_t x = 0; x < n_cabs; ++x)
    for (std::size_t y = 0; y < n_cabs; ++y)
      bm[x * n_cabs + y] = 0.5 * (bar_m[x * n_cabs + y] + bar_m[y * n_cabs + x]);

  std::vector<double> ws_sym(n_ri_ao * n_ri_ao, 0.0);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu)
    for (std::size_t nu = 0; nu < n_ri_ao; ++nu)
      ws_sym[mu * n_ri_ao + nu] = 0.5 * (op.w_ri[mu] + op.w_ri[nu]) * s_ri[mu * n_ri_ao + nu];

  // bar_c_cabs += 2 * ws_sym * C_cabs * bm
  std::vector<double> cb(n_ri_ao * n_cabs, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_cabs, c_cabs.data(), bm.data(), cb.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_ri_ao, ws_sym.data(), cb.data(), bar_c_cabs.data(),
                   2.0, 1.0, plan);

  // bar_ws_sym = C_cabs * bm * C_cabs^T
  std::vector<double> bar_ws(n_ri_ao * n_ri_ao, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_cabs, cb.data(), c_cabs.data(), bar_ws.data(), 1.0,
                   0.0, plan);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    double bw = 0.0;
    for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
      const double b = bar_ws[mu * n_ri_ao + nu];
      bar_s_ri[mu * n_ri_ao + nu] += 0.5 * (op.w_ri[mu] + op.w_ri[nu]) * b;
      bw += b * s_ri[mu * n_ri_ao + nu];
    }
    const double bs = bw * op.dw_ds[mu];
    const int atom = ri_atoms[mu];
    bar_d_i[atom] += bs;
    bar_d_j[atom] += bs;
  }
}

// Apply pair-local CABS+ projector M_cabs to the [n_mo..n_ri) columns of a [n_aux, n_ri] slice via
// compiler AOT `pair_local_cabs_project`.
std::vector<double> apply_local_cabs_slice(const std::vector<double>& slice_in, std::size_t n_aux,
                                           std::size_t n_mo, std::size_t n_cabs,
                                           const std::vector<double>& m_cabs,
                                           std::vector<double>& arena, std::size_t& work_acc) {
  const std::size_t n_ri = n_mo + n_cabs;
  auto out = slice_in;
  if (n_cabs == 0) return out;
  std::vector<double> x_cabs(n_aux * n_cabs, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a)
    std::copy_n(slice_in.data() + a * n_ri + n_mo, n_cabs, x_cabs.data() + a * n_cabs);
  lf12_aot::pair_local_cabs_project_Inputs in{};
  in.m_cabs = m_cabs.data();
  in.x_cabs = x_cabs.data();
  const auto res =
      lf12_aot::run_pair_local_cabs_project_cpu(n_aux, n_ri, n_mo, n_cabs, 1, 1, in, arena.data(),
                                                arena.size(), &detail::dispatch_smooth_gemm);
  work_acc += lf12_aot::pair_local_cabs_project_contraction_work(n_aux, n_ri, n_mo, n_cabs, 1, 1);
  for (std::size_t a = 0; a < n_aux; ++a)
    std::copy_n(res.y_cabs + a * n_cabs, n_cabs, out.data() + a * n_ri + n_mo);
  return out;
}

void pullback_local_cabs_slice(const std::vector<double>& slice_in,
                               const std::vector<double>& bar_out, std::size_t n_aux,
                               std::size_t n_mo, std::size_t n_cabs,
                               const std::vector<double>& m_cabs, std::vector<double>& bar_in,
                               std::vector<double>& bar_m_cabs, std::vector<double>& arena,
                               std::size_t& work_acc) {
  const std::size_t n_ri = n_mo + n_cabs;
  for (std::size_t a = 0; a < n_aux; ++a) {
    for (std::size_t p = 0; p < n_mo; ++p) bar_in[a * n_ri + p] += bar_out[a * n_ri + p];
  }
  if (n_cabs == 0) return;
  std::vector<double> x_cabs(n_aux * n_cabs, 0.0), bar_y(n_aux * n_cabs, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(slice_in.data() + a * n_ri + n_mo, n_cabs, x_cabs.data() + a * n_cabs);
    std::copy_n(bar_out.data() + a * n_ri + n_mo, n_cabs, bar_y.data() + a * n_cabs);
  }
  lf12_aot::pair_local_cabs_project_vjp_Inputs vin{};
  vin.bar_y_cabs = bar_y.data();
  vin.m_cabs = m_cabs.data();
  vin.x_cabs = x_cabs.data();
  const auto vout = lf12_aot::run_pair_local_cabs_project_vjp_cpu(n_aux, n_ri, n_mo, n_cabs, 1, 1,
                                                                  vin, arena.data(), arena.size(),
                                                                  &detail::dispatch_smooth_gemm);
  work_acc +=
      lf12_aot::pair_local_cabs_project_vjp_contraction_work(n_aux, n_ri, n_mo, n_cabs, 1, 1);
  for (std::size_t a = 0; a < n_aux; ++a)
    for (std::size_t x = 0; x < n_cabs; ++x)
      bar_in[a * n_ri + n_mo + x] += vout.bar_x_cabs[a * n_cabs + x];
  for (std::size_t k = 0; k < n_cabs * n_cabs; ++k) bar_m_cabs[k] += vout.bar_m_cabs[k];
}

// Apply pair-local fitting K_fit to raw_coul [n_aux, n_ri] via compiler AOT
// `pair_local_f12_fit_apply`.
std::vector<double> apply_local_fit_slice(const std::vector<double>& k_fit,
                                          const std::vector<double>& raw_coul, std::size_t n_aux,
                                          std::size_t n_ri, std::vector<double>& arena,
                                          std::size_t& work_acc) {
  lf12_aot::pair_local_f12_fit_apply_Inputs in{};
  in.k_fit = k_fit.data();
  in.raw_coul = raw_coul.data();
  const auto res = lf12_aot::run_pair_local_f12_fit_apply_cpu(
      n_aux, n_ri, 1, 1, 1, 1, in, arena.data(), arena.size(), &detail::dispatch_smooth_gemm);
  work_acc += lf12_aot::pair_local_f12_fit_apply_contraction_work(n_aux, n_ri, 1, 1, 1, 1);
  return std::vector<double>(res.fit_loc, res.fit_loc + n_aux * n_ri);
}

void pullback_local_fit_slice(const std::vector<double>& k_fit, const std::vector<double>& raw_coul,
                              const std::vector<double>& bar_fit_loc, std::size_t n_aux,
                              std::size_t n_ri, std::vector<double>& bar_k_fit,
                              std::vector<double>& bar_raw_coul, std::vector<double>& arena,
                              std::size_t& work_acc) {
  lf12_aot::pair_local_f12_fit_apply_vjp_Inputs vin{};
  vin.bar_fit_loc = bar_fit_loc.data();
  vin.k_fit = k_fit.data();
  vin.raw_coul = raw_coul.data();
  const auto vout = lf12_aot::run_pair_local_f12_fit_apply_vjp_cpu(
      n_aux, n_ri, 1, 1, 1, 1, vin, arena.data(), arena.size(), &detail::dispatch_smooth_gemm);
  work_acc += lf12_aot::pair_local_f12_fit_apply_vjp_contraction_work(n_aux, n_ri, 1, 1, 1, 1);
  for (std::size_t k = 0; k < n_aux * n_aux; ++k) bar_k_fit[k] += vout.bar_k_fit[k];
  for (std::size_t k = 0; k < n_aux * n_ri; ++k) bar_raw_coul[k] += vout.bar_raw_coul[k];
}

// Daleckii-Krein Frechet VJP of S^{1/2}: bar_S += V * ((V^T bar_Shalf V)_pq /
// (s_p^{1/2}+s_q^{1/2})) * V^T.
void pullback_matrix_sqrt(const tensor::CpuSymmetricEigenResult& s_eig,
                          const std::vector<double>& bar_s_half, std::size_t n,
                          std::vector<double>& bar_s, const tensor::CpuLinalgPlan& plan) {
  std::vector<double> sym(n * n, 0.0);
  for (std::size_t p = 0; p < n; ++p)
    for (std::size_t q = 0; q < n; ++q)
      sym[p * n + q] = 0.5 * (bar_s_half[p * n + q] + bar_s_half[q * n + p]);
  std::vector<double> tmp(n * n, 0.0), eig_b(n * n, 0.0);
  tensor::cpu_gemm('T', 'N', n, n, n, s_eig.vectors.data(), sym.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), s_eig.vectors.data(), eig_b.data(), 1.0, 0.0,
                   plan);
  for (std::size_t p = 0; p < n; ++p) {
    const double sp = std::sqrt(std::max(0.0, s_eig.values[p]));
    for (std::size_t q = 0; q < n; ++q) {
      const double sq = std::sqrt(std::max(0.0, s_eig.values[q]));
      const double denom = sp + sq;
      eig_b[p * n + q] = (denom > 1.0e-14) ? (eig_b[p * n + q] / denom) : 0.0;
    }
  }
  tensor::cpu_gemm('N', 'N', n, n, n, s_eig.vectors.data(), eig_b.data(), tmp.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', n, n, n, tmp.data(), s_eig.vectors.data(), bar_s.data(), 1.0, 1.0,
                   plan);
}

// Apply coupled linear UMP2 operator L(T) for one spin block (aa, bb, or ab):
//   L(T)[i,j,a,b] = (eps_va[a] + eps_vb[b]) * T[i,j,a,b]
//                 - sum_k foo_a[i,k] T[k,j,a,b] - sum_l foo_b[j,l] T[i,l,a,b].
// Note: fvv_a and fvv_b are canonical diagonal (`eps_va`, `eps_vb`).
void apply_ump2_linear_op(std::size_t o1, std::size_t o2, std::size_t v1, std::size_t v2,
                          const std::vector<double>& foo1, const std::vector<double>& foo2,
                          const std::vector<double>& eps_v1, const std::vector<double>& eps_v2,
                          const std::vector<double>& t, std::vector<double>& out) {
  const std::size_t vv = v1 * v2;
  out.assign(o1 * o2 * vv, 0.0);
  if (o1 == 0 || o2 == 0 || vv == 0) return;
  for (std::size_t i = 0; i < o1; ++i) {
    for (std::size_t j = 0; j < o2; ++j) {
      double* oij = out.data() + (i * o2 + j) * vv;
      const double* tij = t.data() + (i * o2 + j) * vv;
      for (std::size_t a = 0; a < v1; ++a) {
        const double ea = eps_v1[a];
        for (std::size_t b = 0; b < v2; ++b) {
          oij[a * v2 + b] = (ea + eps_v2[b]) * tij[a * v2 + b];
        }
      }
      for (std::size_t k = 0; k < o1; ++k) {
        const double fik = foo1[i * o1 + k];
        if (fik == 0.0) continue;
        const double* tkj = t.data() + (k * o2 + j) * vv;
        for (std::size_t ab = 0; ab < vv; ++ab) oij[ab] -= fik * tkj[ab];
      }
      for (std::size_t l = 0; l < o2; ++l) {
        const double fjl = foo2[j * o2 + l];
        if (fjl == 0.0) continue;
        const double* til = t.data() + (i * o2 + l) * vv;
        for (std::size_t ab = 0; ab < vv; ++ab) oij[ab] -= fjl * til[ab];
      }
    }
  }
}

// Solve L(T) = -rhs (for primal MP2: rhs = source) OR L(X) = rhs (exact symmetric SPD operator,
// since F_oo is symmetric and eps_v - eig(F_oo) > 0!). Uses Jacobi-preconditioned CG/DIIS,
// converging in 1 step when F_oo is diagonal and to < 1e-13 in ~5-15 steps when localized.
std::vector<double> solve_ump2_linear_system(std::size_t o1, std::size_t o2, std::size_t v1,
                                             std::size_t v2, const std::vector<double>& foo1,
                                             const std::vector<double>& foo2,
                                             const std::vector<double>& eps_v1,
                                             const std::vector<double>& eps_v2,
                                             const std::vector<double>& rhs, bool negate_rhs,
                                             bool same_spin_antisym) {
  const std::size_t vv = v1 * v2;
  const std::size_t n = o1 * o2 * vv;
  std::vector<double> x(n, 0.0);
  if (n == 0) return x;
  auto zero_diag_occ = [&](std::vector<double>& vec) {
    if (!same_spin_antisym) return;
    for (std::size_t i = 0; i < o1; ++i) {
      std::fill_n(vec.data() + (i * o2 + i) * vv, vv, 0.0);
    }
  };

  std::vector<double> b(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) b[k] = negate_rhs ? -rhs[k] : rhs[k];
  zero_diag_occ(b);

  // Check if F_oo is diagonal (fast 1-step exact solve).
  bool offdiag_nonzero = false;
  for (std::size_t i = 0; i < o1 && !offdiag_nonzero; ++i)
    for (std::size_t k = 0; k < o1; ++k)
      if (i != k && std::abs(foo1[i * o1 + k]) > 1.0e-15) offdiag_nonzero = true;
  for (std::size_t j = 0; j < o2 && !offdiag_nonzero; ++j)
    for (std::size_t l = 0; l < o2; ++l)
      if (j != l && std::abs(foo2[j * o2 + l]) > 1.0e-15) offdiag_nonzero = true;

  auto apply_inv_diag = [&](const std::vector<double>& r_in, std::vector<double>& z_out) {
    z_out.assign(n, 0.0);
    for (std::size_t i = 0; i < o1; ++i) {
      const double fii = foo1[i * o1 + i];
      for (std::size_t j = 0; j < o2; ++j) {
        if (same_spin_antisym && i == j) continue;
        const double fjj = foo2[j * o2 + j];
        const double* rij = r_in.data() + (i * o2 + j) * vv;
        double* zij = z_out.data() + (i * o2 + j) * vv;
        for (std::size_t a = 0; a < v1; ++a) {
          const double ea = eps_v1[a];
          for (std::size_t b = 0; b < v2; ++b) {
            const double gap = ea + eps_v2[b] - fii - fjj;
            zij[a * v2 + b] = rij[a * v2 + b] / gap;
          }
        }
      }
    }
  };

  apply_inv_diag(b, x);
  if (!offdiag_nonzero) return x;

  // Jacobi-preconditioned Conjugate Gradient (operator L is SPD on the active space).
  std::vector<double> ax, r(n, 0.0), z, p, ap;
  apply_ump2_linear_op(o1, o2, v1, v2, foo1, foo2, eps_v1, eps_v2, x, ax);
  zero_diag_occ(ax);
  double b_norm2 = 0.0, r_norm2 = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    r[k] = b[k] - ax[k];
    b_norm2 += b[k] * b[k];
    r_norm2 += r[k] * r[k];
  }
  const double tol2 = 1.0e-28 * std::max(1.0, b_norm2);
  if (r_norm2 <= tol2) return x;
  apply_inv_diag(r, z);
  p = z;
  double rz = 0.0;
  for (std::size_t k = 0; k < n; ++k) rz += r[k] * z[k];
  for (std::size_t iter = 0; iter < 256; ++iter) {
    apply_ump2_linear_op(o1, o2, v1, v2, foo1, foo2, eps_v1, eps_v2, p, ap);
    zero_diag_occ(ap);
    double pap = 0.0;
    for (std::size_t k = 0; k < n; ++k) pap += p[k] * ap[k];
    if (std::abs(pap) <= 1.0e-300) break;
    const double alpha = rz / pap;
    r_norm2 = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      x[k] += alpha * p[k];
      r[k] -= alpha * ap[k];
      r_norm2 += r[k] * r[k];
    }
    if (r_norm2 <= tol2) break;
    apply_inv_diag(r, z);
    double rz_new = 0.0;
    for (std::size_t k = 0; k < n; ++k) rz_new += r[k] * z[k];
    const double beta = rz_new / rz;
    for (std::size_t k = 0; k < n; ++k) p[k] = z[k] + beta * p[k];
    rz = rz_new;
  }
  return x;
}

// Accumulate exact Fock cotangents (bar_foo1, bar_foo2, bar_eps_v1, bar_eps_v2) from
// <bar_y, L(x)> where y = L(x).
void pullback_ump2_linear_op_fock(std::size_t o1, std::size_t o2, std::size_t v1, std::size_t v2,
                                  const std::vector<double>& x, const std::vector<double>& bar_y,
                                  std::vector<double>& bar_foo1, std::vector<double>& bar_foo2,
                                  std::vector<double>& bar_eps_v1,
                                  std::vector<double>& bar_eps_v2) {
  const std::size_t vv = v1 * v2;
  if (o1 == 0 || o2 == 0 || vv == 0) return;
  for (std::size_t i = 0; i < o1; ++i) {
    for (std::size_t j = 0; j < o2; ++j) {
      const double* by = bar_y.data() + (i * o2 + j) * vv;
      const double* xij = x.data() + (i * o2 + j) * vv;
      for (std::size_t a = 0; a < v1; ++a) {
        double acc_a = 0.0;
        for (std::size_t b = 0; b < v2; ++b) {
          const double prod = by[a * v2 + b] * xij[a * v2 + b];
          acc_a += prod;
          bar_eps_v2[b] += prod;
        }
        bar_eps_v1[a] += acc_a;
      }
      for (std::size_t k = 0; k < o1; ++k) {
        const double* xkj = x.data() + (k * o2 + j) * vv;
        double acc = 0.0;
        for (std::size_t ab = 0; ab < vv; ++ab) acc += by[ab] * xkj[ab];
        bar_foo1[i * o1 + k] -= acc;
      }
      for (std::size_t l = 0; l < o2; ++l) {
        const double* xil = x.data() + (i * o2 + l) * vv;
        double acc = 0.0;
        for (std::size_t ab = 0; ab < vv; ++ab) acc += by[ab] * xil[ab];
        bar_foo2[j * o2 + l] -= acc;
      }
    }
  }
}

// Apply pair-projected symmetric virtual filter P1 * X * P2^T on a [v1, v2] block (or copy if
// null).
void apply_pair_proj_vv(std::size_t v1, std::size_t v2, const double* p1, const double* p2,
                        const double* x, double* out, double scale, std::vector<double>& tmp,
                        const tensor::CpuLinalgPlan& plan) {
  if (v1 == 0 || v2 == 0) return;
  if (p1 == nullptr && p2 == nullptr) {
    for (std::size_t k = 0; k < v1 * v2; ++k) out[k] = scale * x[k];
    return;
  }
  tmp.resize(v1 * v2);
  if (p1 != nullptr) {
    tensor::cpu_gemm('N', 'N', v1, v2, v1, p1, x, tmp.data(), 1.0, 0.0, plan);
  } else {
    std::copy_n(x, v1 * v2, tmp.data());
  }
  if (p2 != nullptr) {
    tensor::cpu_gemm('N', 'T', v1, v2, v2, tmp.data(), p2, out, scale, 0.0, plan);
  } else {
    for (std::size_t k = 0; k < v1 * v2; ++k) out[k] = scale * tmp[k];
  }
}

void pullback_pair_proj_vv(std::size_t v1, std::size_t v2, const double* p1, const double* p2,
                           const double* x, const double* bar_out, double scale, double* bar_p1,
                           double* bar_p2, double* bar_x, double* bar_scale,
                           std::vector<double>& tmp, const tensor::CpuLinalgPlan& plan) {
  if (v1 == 0 || v2 == 0) return;
  if (p1 == nullptr && p2 == nullptr) {
    double bs = 0.0;
    for (std::size_t k = 0; k < v1 * v2; ++k) {
      if (bar_x != nullptr) bar_x[k] += scale * bar_out[k];
      bs += bar_out[k] * x[k];
    }
    if (bar_scale != nullptr) *bar_scale += bs;
    return;
  }
  // y = scale * P1 * X * P2^T (where P1 or P2 may be I if null).
  std::vector<double> xp2t(v1 * v2, 0.0);
  if (p2 != nullptr) {
    tensor::cpu_gemm('N', 'T', v1, v2, v2, x, p2, xp2t.data(), 1.0, 0.0, plan);
  } else {
    std::copy_n(x, v1 * v2, xp2t.data());
  }
  if (bar_scale != nullptr) {
    tmp.resize(v1 * v2);
    if (p1 != nullptr) {
      tensor::cpu_gemm('N', 'N', v1, v2, v1, p1, xp2t.data(), tmp.data(), 1.0, 0.0, plan);
    } else {
      std::copy_n(xp2t.data(), v1 * v2, tmp.data());
    }
    double bs = 0.0;
    for (std::size_t k = 0; k < v1 * v2; ++k) bs += bar_out[k] * tmp[k];
    *bar_scale += bs;
  }
  if (p1 != nullptr && bar_p1 != nullptr) {
    tensor::cpu_gemm('N', 'T', v1, v1, v2, bar_out, xp2t.data(), bar_p1, scale, 1.0, plan);
  }
  std::vector<double> p1t_bo(v1 * v2, 0.0);
  if (p1 != nullptr) {
    tensor::cpu_gemm('T', 'N', v1, v2, v1, p1, bar_out, p1t_bo.data(), scale, 0.0, plan);
  } else {
    for (std::size_t k = 0; k < v1 * v2; ++k) p1t_bo[k] = scale * bar_out[k];
  }
  if (p2 != nullptr && bar_p2 != nullptr) {
    tensor::cpu_gemm('T', 'N', v2, v2, v1, p1t_bo.data(), x, bar_p2, 1.0, 1.0, plan);
  }
  if (bar_x != nullptr) {
    if (p2 != nullptr) {
      tensor::cpu_gemm('N', 'N', v1, v2, v2, p1t_bo.data(), p2, bar_x, 1.0, 1.0, plan);
    } else {
      for (std::size_t k = 0; k < v1 * v2; ++k) bar_x[k] += p1t_bo[k];
    }
  }
}

}  // namespace

namespace {

// Helper: evaluate projected V tile over arbitrary OBS left/right index subsets via AOT
// `cc_f12_v_tile`.
std::vector<double> eval_uhf_v_from_dressed(
    const std::vector<std::size_t>& left_idx, const std::vector<std::size_t>& right_idx,
    std::size_t n_mo, std::size_t n_aux, std::size_t tile_v, const std::vector<double>& gem_obs,
    const std::vector<double>& fg_block, const std::vector<double>& fit_l_obs,
    const std::vector<double>& raw_r_obs, std::vector<double>& vtile_arena, std::size_t& work_acc) {
  const std::size_t nl = left_idx.size();
  const std::size_t nr = right_idx.size();
  std::vector<double> v_out(nl * nr, 0.0);
  if (nl == 0 || nr == 0) return v_out;
  for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
    const std::size_t left = std::min(tile_v, nl - a0);
    std::vector<double> fit_left(n_aux * left * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p)
      for (std::size_t al = 0; al < left; ++al)
        std::copy_n(fit_l_obs.data() + (p * n_mo + left_idx[a0 + al]) * n_mo, n_mo,
                    fit_left.data() + (p * left + al) * n_mo);
    for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
      const std::size_t right = std::min(tile_v, nr - b0);
      std::vector<double> raw_right(n_aux * right * n_mo, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p)
        for (std::size_t bl = 0; bl < right; ++bl)
          std::copy_n(raw_r_obs.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo, n_mo,
                      raw_right.data() + (p * right + bl) * n_mo);
      std::vector<double> fg_tile(left * right, 0.0);
      for (std::size_t al = 0; al < left; ++al)
        for (std::size_t bl = 0; bl < right; ++bl)
          fg_tile[al * right + bl] = fg_block[(a0 + al) * nr + (b0 + bl)];
      vtile_aot::cc_f12_v_tile_Inputs vin{};
      vin.fit_left = fit_left.data();
      vin.geminal_coulomb = fg_tile.data();
      vin.geminal_obs = gem_obs.data();
      vin.raw_coulomb_right = raw_right.data();
      const auto vout =
          vtile_aot::run_cc_f12_v_tile_cpu(n_mo, n_aux, left, right, vin, vtile_arena.data(),
                                           vtile_arena.size(), &f12::detail::dispatch_uccsd_gemm);
      work_acc += vtile_aot::cc_f12_v_tile_contraction_work(n_mo, n_aux, left, right);
      for (std::size_t al = 0; al < left; ++al)
        for (std::size_t bl = 0; bl < right; ++bl)
          v_out[(a0 + al) * nr + (b0 + bl)] = vout.v[al * right + bl];
    }
  }
  return v_out;
}

void pullback_uhf_v_from_dressed(
    const std::vector<std::size_t>& left_idx, const std::vector<std::size_t>& right_idx,
    std::size_t n_mo, std::size_t n_aux, std::size_t tile_v, const std::vector<double>& gem_obs,
    const std::vector<double>& fg_block, const std::vector<double>& fit_l_obs,
    const std::vector<double>& raw_r_obs, const std::vector<double>& bar_v,
    std::vector<double>& bar_gem_obs, std::vector<double>& bar_fg_block,
    std::vector<double>& bar_fit_l_obs, std::vector<double>& bar_raw_r_obs,
    std::vector<double>& vtile_arena, std::size_t& work_acc) {
  const std::size_t nl = left_idx.size();
  const std::size_t nr = right_idx.size();
  if (nl == 0 || nr == 0) return;
  for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
    const std::size_t left = std::min(tile_v, nl - a0);
    std::vector<double> fit_left(n_aux * left * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p)
      for (std::size_t al = 0; al < left; ++al)
        std::copy_n(fit_l_obs.data() + (p * n_mo + left_idx[a0 + al]) * n_mo, n_mo,
                    fit_left.data() + (p * left + al) * n_mo);
    for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
      const std::size_t right = std::min(tile_v, nr - b0);
      std::vector<double> raw_right(n_aux * right * n_mo, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p)
        for (std::size_t bl = 0; bl < right; ++bl)
          std::copy_n(raw_r_obs.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo, n_mo,
                      raw_right.data() + (p * right + bl) * n_mo);
      std::vector<double> fg_tile(left * right, 0.0), bv_tile(left * right, 0.0);
      for (std::size_t al = 0; al < left; ++al) {
        for (std::size_t bl = 0; bl < right; ++bl) {
          fg_tile[al * right + bl] = fg_block[(a0 + al) * nr + (b0 + bl)];
          bv_tile[al * right + bl] = bar_v[(a0 + al) * nr + (b0 + bl)];
        }
      }
      vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
      vin.bar_v = bv_tile.data();
      vin.fit_left = fit_left.data();
      vin.geminal_obs = gem_obs.data();
      vin.raw_coulomb_right = raw_right.data();
      const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(n_mo, n_aux, left, right, vin,
                                                             vtile_arena.data(), vtile_arena.size(),
                                                             &f12::detail::dispatch_uccsd_gemm);
      work_acc += vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo, n_aux, left, right);
      for (std::size_t k = 0; k < n_mo * n_mo; ++k) bar_gem_obs[k] += vout.bar_geminal_obs[k];
      for (std::size_t al = 0; al < left; ++al)
        for (std::size_t bl = 0; bl < right; ++bl)
          bar_fg_block[(a0 + al) * nr + (b0 + bl)] += vout.bar_geminal_coulomb[al * right + bl];
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t al = 0; al < left; ++al) {
          double* dst = bar_fit_l_obs.data() + (p * n_mo + left_idx[a0 + al]) * n_mo;
          const double* src = vout.bar_fit_left + (p * left + al) * n_mo;
          for (std::size_t m = 0; m < n_mo; ++m) dst[m] += src[m];
        }
        for (std::size_t bl = 0; bl < right; ++bl) {
          double* dst = bar_raw_r_obs.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo;
          const double* src = vout.bar_raw_coulomb_right + (p * right + bl) * n_mo;
          for (std::size_t m = 0; m < n_mo; ++m) dst[m] += src[m];
        }
      }
    }
  }
}

// Compute pair-local UHF F12 pair data (fit_loc_i/j, CABS-projected slices) for one pair.
struct UhfPairLocalSlices {
  EmbeddedLocalFitOp fit_op;
  LocalCabsOp cabs_op;
  // Raw fit_loc before CABS projection (needed for CABS pullback):
  std::vector<double> fit_i_pre_cabs, fit_j_pre_cabs;
  // Final pair-local slices passed into MP2-F12 / V / C kernels:
  std::vector<double> fit_i, fit_j;
  std::vector<double> rc_j;
  std::vector<double> rf_i, rf_j;
  std::vector<double> rfs_i, rfs_j;
  std::vector<double> rfg_i, rfg_j;
  std::vector<double> rcm_i, rcm_j;
};

UhfPairLocalSlices build_uhf_pair_local_slices(
    bool enable_local_fit, bool enable_local_cabs, std::size_t n_aux, std::size_t n_mo,
    std::size_t n_cabs, const std::vector<double>& j_corr, const GlobalMetricSubspace& metric_sub,
    const std::vector<int>& aux_atoms, const std::vector<double>& c_cabs,
    const std::vector<double>& s_ri, std::size_t n_ri_ao, const std::vector<int>& ri_atoms,
    const double* d_i, const double* d_j, double fit_lo, double fit_hi, double fit_gamma,
    double cabs_lo, double cabs_hi, const std::vector<double>& fit_i_glob,
    const std::vector<double>& fit_j_glob, const std::vector<double>& rc_i_glob,
    const std::vector<double>& rc_j_glob, const std::vector<double>& rf_i_glob,
    const std::vector<double>& rf_j_glob, const std::vector<double>& rfs_i_glob,
    const std::vector<double>& rfs_j_glob, const std::vector<double>& rfg_i_glob,
    const std::vector<double>& rfg_j_glob, const std::vector<double>& rcm_i_glob,
    const std::vector<double>& rcm_j_glob, std::vector<double>& lf12_arena,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n_ri = n_mo + n_cabs;
  UhfPairLocalSlices s;
  if (enable_local_fit) {
    s.fit_op = build_embedded_local_fit(j_corr, metric_sub, n_aux, aux_atoms, d_i, d_j, fit_lo,
                                        fit_hi, fit_gamma, plan);
    s.fit_i_pre_cabs =
        apply_local_fit_slice(s.fit_op.k_fit, rc_i_glob, n_aux, n_ri, lf12_arena, work_acc);
    s.fit_j_pre_cabs =
        apply_local_fit_slice(s.fit_op.k_fit, rc_j_glob, n_aux, n_ri, lf12_arena, work_acc);
  } else {
    s.fit_i_pre_cabs = fit_i_glob;
    s.fit_j_pre_cabs = fit_j_glob;
  }
  if (enable_local_cabs && n_cabs > 0) {
    s.cabs_op = build_local_cabs_op(c_cabs, s_ri, n_ri_ao, n_cabs, ri_atoms, d_i, d_j, cabs_lo,
                                    cabs_hi, plan);
    const auto& mc = s.cabs_op.m_cabs;
    s.fit_i =
        apply_local_cabs_slice(s.fit_i_pre_cabs, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.fit_j =
        apply_local_cabs_slice(s.fit_j_pre_cabs, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rc_j = apply_local_cabs_slice(rc_j_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rf_i = apply_local_cabs_slice(rf_i_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rf_j = apply_local_cabs_slice(rf_j_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rfs_i = apply_local_cabs_slice(rfs_i_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rfs_j = apply_local_cabs_slice(rfs_j_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rfg_i = apply_local_cabs_slice(rfg_i_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rfg_j = apply_local_cabs_slice(rfg_j_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rcm_i = apply_local_cabs_slice(rcm_i_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
    s.rcm_j = apply_local_cabs_slice(rcm_j_glob, n_aux, n_mo, n_cabs, mc, lf12_arena, work_acc);
  } else {
    s.fit_i = s.fit_i_pre_cabs;
    s.fit_j = s.fit_j_pre_cabs;
    s.rc_j = rc_j_glob;
    s.rf_i = rf_i_glob;
    s.rf_j = rf_j_glob;
    s.rfs_i = rfs_i_glob;
    s.rfs_j = rfs_j_glob;
    s.rfg_i = rfg_i_glob;
    s.rfg_j = rfg_j_glob;
    s.rcm_i = rcm_i_glob;
    s.rcm_j = rcm_j_glob;
  }
  return s;
}

struct UhfPairLocalCotangents {
  std::vector<double> bar_fit_i, bar_fit_j;
  std::vector<double> bar_rc_j;
  std::vector<double> bar_rf_i, bar_rf_j;
  std::vector<double> bar_rfs_i, bar_rfs_j;
  std::vector<double> bar_rfg_i, bar_rfg_j;
  std::vector<double> bar_rcm_i, bar_rcm_j;

  explicit UhfPairLocalCotangents(std::size_t n_aux_ri)
      : bar_fit_i(n_aux_ri, 0.0),
        bar_fit_j(n_aux_ri, 0.0),
        bar_rc_j(n_aux_ri, 0.0),
        bar_rf_i(n_aux_ri, 0.0),
        bar_rf_j(n_aux_ri, 0.0),
        bar_rfs_i(n_aux_ri, 0.0),
        bar_rfs_j(n_aux_ri, 0.0),
        bar_rfg_i(n_aux_ri, 0.0),
        bar_rfg_j(n_aux_ri, 0.0),
        bar_rcm_i(n_aux_ri, 0.0),
        bar_rcm_j(n_aux_ri, 0.0) {}
};

void pullback_uhf_pair_local_slices(
    const UhfPairLocalSlices& s, const UhfPairLocalCotangents& bc, std::size_t n_aux,
    std::size_t n_mo, std::size_t n_cabs, std::size_t n_occ_l, std::size_t n_occ_r,
    std::size_t ifull, std::size_t jfull, const std::vector<double>& j_corr,
    const GlobalMetricSubspace& metric_sub, const std::vector<int>& aux_atoms, double fit_gamma,
    const std::vector<double>& c_cabs, const std::vector<double>& s_ri, std::size_t n_ri_ao,
    const std::vector<int>& ri_atoms, const std::vector<double>& rc_i_glob,
    const std::vector<double>& rc_j_glob, const std::vector<double>& rf_i_glob,
    const std::vector<double>& rf_j_glob, const std::vector<double>& rfs_i_glob,
    const std::vector<double>& rfs_j_glob, const std::vector<double>& rfg_i_glob,
    const std::vector<double>& rfg_j_glob, const std::vector<double>& rcm_i_glob,
    const std::vector<double>& rcm_j_glob, std::vector<double>& bar_fit_l_all,
    std::vector<double>& bar_fit_r_all, std::vector<double>& bar_rc_l_all,
    std::vector<double>& bar_rc_r_all, std::vector<double>& bar_rf_l_all,
    std::vector<double>& bar_rf_r_all, std::vector<double>& bar_rfs_l_all,
    std::vector<double>& bar_rfs_r_all, std::vector<double>& bar_rfg_l_all,
    std::vector<double>& bar_rfg_r_all, std::vector<double>& bar_rcm_l_all,
    std::vector<double>& bar_rcm_r_all, std::vector<double>& bar_j_corr,
    std::vector<double>& bar_j_kept, std::vector<double>& bar_s_kept,
    std::vector<double>& bar_c_cabs, std::vector<double>& bar_s_ri, double* bar_d_i,
    double* bar_d_j, std::vector<double>& lf12_arena, const tensor::CpuLinalgPlan& plan,
    std::size_t& work_acc) {
  const std::size_t n_ri = n_mo + n_cabs;
  const std::size_t sz = n_aux * n_ri;
  auto scatter_occ = [&](std::vector<double>& dst, std::size_t n_occ_s, std::size_t idx,
                         const std::vector<double>& src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* out_p = dst.data() + (a * n_occ_s + idx) * n_ri;
      const double* in_p = src.data() + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) out_p[p] += in_p[p];
    }
  };
  std::vector<double> bar_fit_i_pre(sz, 0.0), bar_fit_j_pre(sz, 0.0);
  std::vector<double> bar_rc_j_g(sz, 0.0);
  std::vector<double> bar_rf_i_g(sz, 0.0), bar_rf_j_g(sz, 0.0);
  std::vector<double> bar_rfs_i_g(sz, 0.0), bar_rfs_j_g(sz, 0.0);
  std::vector<double> bar_rfg_i_g(sz, 0.0), bar_rfg_j_g(sz, 0.0);
  std::vector<double> bar_rcm_i_g(sz, 0.0), bar_rcm_j_g(sz, 0.0);

  if (s.cabs_op.active && n_cabs > 0) {
    std::vector<double> bar_m_cabs(n_cabs * n_cabs, 0.0);
    const auto& mc = s.cabs_op.m_cabs;
    pullback_local_cabs_slice(s.fit_i_pre_cabs, bc.bar_fit_i, n_aux, n_mo, n_cabs, mc,
                              bar_fit_i_pre, bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(s.fit_j_pre_cabs, bc.bar_fit_j, n_aux, n_mo, n_cabs, mc,
                              bar_fit_j_pre, bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rc_j_glob, bc.bar_rc_j, n_aux, n_mo, n_cabs, mc, bar_rc_j_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rf_i_glob, bc.bar_rf_i, n_aux, n_mo, n_cabs, mc, bar_rf_i_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rf_j_glob, bc.bar_rf_j, n_aux, n_mo, n_cabs, mc, bar_rf_j_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rfs_i_glob, bc.bar_rfs_i, n_aux, n_mo, n_cabs, mc, bar_rfs_i_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rfs_j_glob, bc.bar_rfs_j, n_aux, n_mo, n_cabs, mc, bar_rfs_j_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rfg_i_glob, bc.bar_rfg_i, n_aux, n_mo, n_cabs, mc, bar_rfg_i_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rfg_j_glob, bc.bar_rfg_j, n_aux, n_mo, n_cabs, mc, bar_rfg_j_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rcm_i_glob, bc.bar_rcm_i, n_aux, n_mo, n_cabs, mc, bar_rcm_i_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_slice(rcm_j_glob, bc.bar_rcm_j, n_aux, n_mo, n_cabs, mc, bar_rcm_j_g,
                              bar_m_cabs, lf12_arena, work_acc);
    pullback_local_cabs_op(s.cabs_op, c_cabs, s_ri, n_ri_ao, n_cabs, ri_atoms, bar_m_cabs,
                           bar_c_cabs, bar_s_ri, bar_d_i, bar_d_j, plan);
  } else {
    bar_fit_i_pre = bc.bar_fit_i;
    bar_fit_j_pre = bc.bar_fit_j;
    bar_rc_j_g = bc.bar_rc_j;
    bar_rf_i_g = bc.bar_rf_i;
    bar_rf_j_g = bc.bar_rf_j;
    bar_rfs_i_g = bc.bar_rfs_i;
    bar_rfs_j_g = bc.bar_rfs_j;
    bar_rfg_i_g = bc.bar_rfg_i;
    bar_rfg_j_g = bc.bar_rfg_j;
    bar_rcm_i_g = bc.bar_rcm_i;
    bar_rcm_j_g = bc.bar_rcm_j;
  }

  if (s.fit_op.active) {
    std::vector<double> bar_k(n_aux * n_aux, 0.0);
    std::vector<double> bar_rc_i_g(sz, 0.0);
    pullback_local_fit_slice(s.fit_op.k_fit, rc_i_glob, bar_fit_i_pre, n_aux, n_ri, bar_k,
                             bar_rc_i_g, lf12_arena, work_acc);
    pullback_local_fit_slice(s.fit_op.k_fit, rc_j_glob, bar_fit_j_pre, n_aux, n_ri, bar_k,
                             bar_rc_j_g, lf12_arena, work_acc);
    scatter_occ(bar_rc_l_all, n_occ_l, ifull, bar_rc_i_g);
    pullback_embedded_local_fit(s.fit_op, j_corr, metric_sub, n_aux, aux_atoms, fit_gamma, bar_k,
                                bar_j_corr, bar_j_kept, bar_s_kept, bar_d_i, bar_d_j, plan);
  } else {
    scatter_occ(bar_fit_l_all, n_occ_l, ifull, bar_fit_i_pre);
    scatter_occ(bar_fit_r_all, n_occ_r, jfull, bar_fit_j_pre);
  }
  scatter_occ(bar_rc_r_all, n_occ_r, jfull, bar_rc_j_g);
  scatter_occ(bar_rf_l_all, n_occ_l, ifull, bar_rf_i_g);
  scatter_occ(bar_rf_r_all, n_occ_r, jfull, bar_rf_j_g);
  scatter_occ(bar_rfs_l_all, n_occ_l, ifull, bar_rfs_i_g);
  scatter_occ(bar_rfs_r_all, n_occ_r, jfull, bar_rfs_j_g);
  scatter_occ(bar_rfg_l_all, n_occ_l, ifull, bar_rfg_i_g);
  scatter_occ(bar_rfg_r_all, n_occ_r, jfull, bar_rfg_j_g);
  scatter_occ(bar_rcm_l_all, n_occ_l, ifull, bar_rcm_i_g);
  scatter_occ(bar_rcm_r_all, n_occ_r, jfull, bar_rcm_j_g);
}

// Compute pair-local g_loc[a, b] = sum_p fit_i[p, off1+a] * rc_j[p, off2+b] and exact VJP.
std::vector<double> eval_pair_g_loc_raw(std::size_t n_aux, std::size_t n_ri, std::size_t v1,
                                        std::size_t off1, std::size_t v2, std::size_t off2,
                                        const std::vector<double>& fit_i,
                                        const std::vector<double>& rc_j,
                                        const tensor::CpuLinalgPlan& plan) {
  std::vector<double> out(v1 * v2, 0.0);
  if (v1 == 0 || v2 == 0 || n_aux == 0) return out;
  std::vector<double> fi(n_aux * v1, 0.0), rj(n_aux * v2, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(fit_i.data() + a * n_ri + off1, v1, fi.data() + a * v1);
    std::copy_n(rc_j.data() + a * n_ri + off2, v2, rj.data() + a * v2);
  }
  tensor::cpu_gemm('T', 'N', v1, v2, n_aux, fi.data(), rj.data(), out.data(), 1.0, 0.0, plan);
  return out;
}

void pullback_pair_g_loc_raw(std::size_t n_aux, std::size_t n_ri, std::size_t v1, std::size_t off1,
                             std::size_t v2, std::size_t off2, const std::vector<double>& fit_i,
                             const std::vector<double>& rc_j, const std::vector<double>& bar_g,
                             std::vector<double>& bar_fit_i, std::vector<double>& bar_rc_j,
                             const tensor::CpuLinalgPlan& plan) {
  if (v1 == 0 || v2 == 0 || n_aux == 0) return;
  std::vector<double> fi(n_aux * v1, 0.0), rj(n_aux * v2, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(fit_i.data() + a * n_ri + off1, v1, fi.data() + a * v1);
    std::copy_n(rc_j.data() + a * n_ri + off2, v2, rj.data() + a * v2);
  }
  std::vector<double> bfi(n_aux * v1, 0.0), brj(n_aux * v2, 0.0);
  tensor::cpu_gemm('N', 'T', n_aux, v1, v2, rj.data(), bar_g.data(), bfi.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, v2, v1, fi.data(), bar_g.data(), brj.data(), 1.0, 0.0, plan);
  for (std::size_t a = 0; a < n_aux; ++a) {
    for (std::size_t p = 0; p < v1; ++p) bar_fit_i[a * n_ri + off1 + p] += bfi[a * v1 + p];
    for (std::size_t q = 0; q < v2; ++q) bar_rc_j[a * n_ri + off2 + q] += brj[a * v2 + q];
  }
}

// Build smooth C2 quintic spectral filter W = f(D; lo, hi) from a symmetric pair density D [v, v],
// returning W and caching eigendecomposition for exact Fréchet derivative pullback.
struct SpectralFilterPair {
  tensor::CpuSymmetricEigenResult eig;
  std::vector<double> w;  // [v, v]
  double eff_rank{0.0};
};

SpectralFilterPair build_spectral_filter(std::vector<double> d_sym, std::size_t v, double lo,
                                         double hi, const tensor::CpuLinalgPlan& plan) {
  SpectralFilterPair out;
  if (v == 0) return out;
  for (std::size_t a = 0; a < v; ++a) {
    for (std::size_t b = a + 1; b < v; ++b) {
      const double sym = 0.5 * (d_sym[a * v + b] + d_sym[b * v + a]);
      d_sym[a * v + b] = sym;
      d_sym[b * v + a] = sym;
    }
  }
  out.eig = tensor::cpu_symmetric_eigen(std::move(d_sym), v, plan);
  std::vector<double> vw(v * v, 0.0);
  double rsum = 0.0;
  for (std::size_t k = 0; k < v; ++k) {
    const double fk = quintic_smoothstep(out.eig.values[k], lo, hi);
    rsum += fk;
    for (std::size_t a = 0; a < v; ++a) vw[a * v + k] = out.eig.vectors[a * v + k] * fk;
  }
  out.eff_rank = rsum;
  out.w.assign(v * v, 0.0);
  tensor::cpu_gemm('N', 'T', v, v, v, vw.data(), out.eig.vectors.data(), out.w.data(), 1.0, 0.0,
                   plan);
  return out;
}

}  // namespace

namespace {

SmoothPairLocalF12UhfResult compute_smooth_pair_local_f12_uhf_impl(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12UhfOptions& options,
    int cuda_device_id) {
  const auto t_start = Clock::now();
  if (!std::isfinite(options.kappa) || options.kappa <= 0.0) {
    throw std::invalid_argument("SmoothPairLocalF12UhfOptions::kappa must be finite and positive");
  }
  if (options.enable_pair_screening && !(options.pair_lo < options.pair_hi)) {
    throw std::invalid_argument("SmoothPairLocalF12UhfOptions requires pair_lo < pair_hi");
  }
  if (options.enable_pao_domain && !(options.pao_lo < options.pao_hi)) {
    throw std::invalid_argument("SmoothPairLocalF12UhfOptions requires pao_lo < pao_hi");
  }
  if (options.enable_local_fitting &&
      (!(options.fit_lo < options.fit_hi) || options.fit_gamma <= 0.0)) {
    throw std::invalid_argument(
        "SmoothPairLocalF12UhfOptions requires fit_lo < fit_hi and fit_gamma > 0");
  }
  if (options.enable_local_cabs && !(options.cabs_lo < options.cabs_hi)) {
    throw std::invalid_argument("SmoothPairLocalF12UhfOptions requires cabs_lo < cabs_hi");
  }
  if (options.enable_mp2_pno && !(options.mp2_n_lo < options.mp2_n_hi)) {
    throw std::invalid_argument("SmoothPairLocalF12UhfOptions requires mp2_n_lo < mp2_n_hi");
  }
  if (options.enable_pno_filter && !(options.pno_n_lo < options.pno_n_hi)) {
    throw std::invalid_argument("SmoothPairLocalF12UhfOptions requires pno_n_lo < pno_n_hi");
  }
  if (options.triples_model != SmoothTriplesModel::None && !options.include_ccsd) {
    throw std::invalid_argument(
        "SmoothPairLocalF12UhfOptions triples_model != None requires include_ccsd == true");
  }
  if (options.enable_tplus_scaling &&
      (!options.enable_f12 || options.triples_model == SmoothTriplesModel::None)) {
    throw std::invalid_argument(
        "SmoothPairLocalF12UhfOptions enable_tplus_scaling requires enable_f12 and triples_model");
  }
  if (options.triples_model != SmoothTriplesModel::None &&
      (options.enable_tno_filter || options.enable_triple_screening)) {
    throw std::invalid_argument(
        "SmoothPairLocalF12UhfOptions does not support smooth TNO/triple screening on the "
        "exact spin-blocked UHF triples path");
  }
  if (options.triples_model == SmoothTriplesModel::LocalT1 && options.localize_occupied) {
    throw std::invalid_argument(
        "SmoothPairLocalF12UhfOptions LocalT1 iterative localized UHF triples is not supported; "
        "use LocalT0 or localize_occupied=false");
  }

  const bool compute_forces = options.compute_forces;
  const auto& plan = options.linalg_plan;
  detail::ScopedSmoothPlan scoped_smooth_plan(plan);
  f12::detail::ScopedUccsdLinalgPlan scoped_uccsd_plan(plan);

  // 1. Prepare shared DF-UHF + CABS+ + correlation DF session (supports ECP l<=6, separate JK aux,
  //    warm-start alpha/beta densities, and exact coupled UHF CPHF pullback).
  f12::MolecularDfMp2F12Options mp2_opts{};
  mp2_opts.unrestricted = true;
  mp2_opts.df_jk_aux_system = options.df_jk_aux_system;
  mp2_opts.slater_beta = options.slater_beta;
  mp2_opts.metric_relative_threshold = options.metric_relative_threshold;
  mp2_opts.cabs_eigenvalue_threshold = options.cabs_eigenvalue_threshold;
  mp2_opts.n_frozen_core = options.n_frozen_core;
  mp2_opts.frozen_occupied_indices = options.frozen_occupied_indices;
  mp2_opts.frozen_occupied_indices_beta = options.frozen_occupied_indices_beta;
  mp2_opts.frozen_core_policy = options.frozen_core_policy;
  mp2_opts.use_shell_character_frozen_core = options.use_shell_character_frozen_core;
  mp2_opts.frozen_core_min_shell_gap_eh = options.frozen_core_min_shell_gap_eh;
  mp2_opts.compute_forces = compute_forces;
  mp2_opts.initial_density_alpha = options.initial_density_alpha;
  mp2_opts.initial_density_beta = options.initial_density_beta;
  mp2_opts.host_memory_budget_bytes = options.host_memory_budget_bytes;
  mp2_opts.device_memory_budget_bytes = options.device_memory_budget_bytes;
  mp2_opts.linalg_plan = plan;
  if (!options.enable_f12) {
    mp2_opts.allow_empty_cabs = true;
    mp2_opts.skip_f12_geminals = true;
  }

  const auto session = f12::MolecularUhfF12ForceSession::prepare(
      obs_system, cabs_system, df_aux_system, compute_forces, mp2_opts);
  const auto t_sess = Clock::now();
  const auto& state = session.state();
  scoped_uccsd_plan.set_compensated_pair_gemm(state.used_inverse_cholesky_whitening);

  const std::size_t oa_full = state.n_occ_alpha;
  const std::size_t ob_full = state.n_occ_beta;
  const std::size_t va = state.n_vir_alpha;
  const std::size_t vb = state.n_vir_beta;
  const std::size_t n_mo = state.n_mo_obs;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_obs_ao = state.n_obs_ao;
  const std::size_t n_ri_ao = session.n_ri_ao();
  const std::size_t ncoord = session.ncoord();

  if (options.host_memory_budget_bytes > 0) {
    // Conservative host preflight for retained UHF DF + active-space amplitude working set.
    auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
      if (a > 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("SmoothPairLocalF12Uhf host memory estimate overflow");
      }
      return a * b;
    };
    const std::size_t ri2 = checked_mul(n_ri, n_ri);
    const std::size_t est_elems = checked_mul(4, ri2) + checked_mul(n_aux, n_aux) +
                                  checked_mul(checked_mul(2, n_aux), checked_mul(n_mo, n_mo));
    const std::size_t est_bytes = checked_mul(est_elems, sizeof(double));
    if (est_bytes > options.host_memory_budget_bytes) {
      throw std::runtime_error(
          "SmoothPairLocalF12Uhf host_memory_budget_bytes exceeded: required ~" +
          std::to_string(est_bytes) + " bytes > budget " +
          std::to_string(options.host_memory_budget_bytes) + " bytes");
    }
  }
  const std::size_t n_atoms = obs_system.atoms.size();
  const bool f12_active = options.enable_f12 && (n_cabs > 0);
  const bool ccsd_f12_coupling = f12_active && options.enable_f12_ccsd_coupling;

  // Resolve frozen-core and active occupied indices per spin channel (#3602 / #3621 §2c).
  const auto& frozen_b = options.frozen_occupied_indices_beta.empty()
                             ? options.frozen_occupied_indices
                             : options.frozen_occupied_indices_beta;
  const auto occ_space_a = f12::resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs_alpha,
      state.orbital_energies_obs_alpha, oa_full, options.n_frozen_core,
      options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh, plan,
      "compute_smooth_pair_local_f12_uhf(alpha)", /*allow_empty=*/true, "alpha");
  const auto occ_space_b = f12::resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs_beta,
      state.orbital_energies_obs_beta, ob_full, options.n_frozen_core, frozen_b,
      options.frozen_core_policy, options.use_shell_character_frozen_core,
      options.frozen_core_min_shell_gap_eh, plan, "compute_smooth_pair_local_f12_uhf(beta)",
      /*allow_empty=*/true, "beta");
  const auto& active_occ_a = occ_space_a.active_indices;
  const auto& active_occ_b = occ_space_b.active_indices;
  if (active_occ_a.empty() && active_occ_b.empty()) {
    throw std::invalid_argument(
        "compute_smooth_pair_local_f12_uhf: frozen-core selection leaves zero active occupied "
        "orbitals");
  }
  f12::validate_frozen_core_orbital_gap(oa_full, active_occ_a, state.fock_ri_alpha, n_ri,
                                        "compute_smooth_pair_local_f12_uhf(alpha)");
  f12::validate_frozen_core_orbital_gap(ob_full, active_occ_b, state.fock_ri_beta, n_ri,
                                        "compute_smooth_pair_local_f12_uhf(beta)");
  const std::size_t oa = active_occ_a.size();
  const std::size_t ob = active_occ_b.size();
  std::size_t estimated_live_host_bytes = 0;
  std::size_t estimated_peak_host_bytes = 0;
  {
    // Charge molecular panels + dense MP2/UccsdIntegrals working set + retained per-pair
    // local-fit / local-CABS caches + amplitudes (and forward CCSD DIIS peak) against
    // `host_memory_budget_bytes` before allocation (#3621 §2c).
    auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
      if (a > 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("SmoothPairLocalF12Uhf host memory estimate overflow");
      }
      return a * b;
    };
    auto checked_add = [](std::size_t a, std::size_t b) -> std::size_t {
      if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error("SmoothPairLocalF12Uhf host memory estimate overflow");
      }
      return a + b;
    };
    const std::size_t ri2 = checked_mul(n_ri, n_ri);
    std::size_t est_elems =
        checked_add(checked_add(checked_mul(4, ri2), checked_mul(n_aux, n_aux)),
                    checked_mul(checked_mul(2, n_aux), checked_mul(n_mo, n_mo)));
    // Dense integral blocks built unconditionally in `g` + `g_loc` + `s_ord` + `t2_mp2_ord`
    // (always allocated even when include_ccsd == false).
    const std::size_t s2aa_est = checked_mul(checked_mul(oa, oa), checked_mul(va, va));
    const std::size_t s2bb_est = checked_mul(checked_mul(ob, ob), checked_mul(vb, vb));
    const std::size_t s2ab_est = checked_mul(checked_mul(oa, ob), checked_mul(va, vb));
    const std::size_t doubles_est = checked_add(checked_add(s2aa_est, s2bb_est), s2ab_est);
    const std::size_t amp_elems =
        checked_add(checked_add(checked_mul(oa, va), checked_mul(ob, vb)), doubles_est);
    const std::size_t goooo_est =
        checked_add(checked_add(checked_mul(checked_mul(oa, oa), checked_mul(oa, oa)),
                                checked_mul(checked_mul(ob, ob), checked_mul(ob, ob))),
                    checked_mul(checked_mul(oa, ob), checked_mul(oa, ob)));
    const std::size_t gooov_est =
        checked_add(checked_add(checked_mul(checked_mul(oa, oa), checked_mul(oa, va)),
                                checked_mul(checked_mul(ob, ob), checked_mul(ob, vb))),
                    checked_add(checked_mul(checked_mul(oa, ob), checked_mul(oa, vb)),
                                checked_mul(checked_mul(ob, oa), checked_mul(ob, va))));
    const std::size_t g_int_elems = checked_add(
        checked_add(goooo_est, gooov_est),
        checked_add(
            checked_add(checked_mul(2, doubles_est), s2ab_est),
            checked_mul(n_aux,
                        checked_add(checked_add(checked_mul(oa, va), checked_mul(ob, vb)),
                                    checked_add(checked_mul(va, va), checked_mul(vb, vb))))));
    // Retained dense MP2 arrays: g + g_loc + s_pao_ord + t2_seed + s_ord + t2_mp2_ord
    // (5 doubles-sized sets remain live simultaneously through MP2 and Lambda GMRES; F12 adds
    // c/v/c_eff/s_f12/t2_f12 only when f12_active).
    est_elems = checked_add(est_elems, checked_add(g_int_elems, checked_mul(5, doubles_est)));
    if (f12_active) {
      est_elems = checked_add(est_elems, checked_mul(5, doubles_est));
    }
    const std::size_t n_pairs_act = checked_add(
        checked_add((oa > 1 ? (oa * (oa - 1) / 2) : 0), (ob > 1 ? (ob * (ob - 1) / 2) : 0)),
        checked_mul(oa, ob));
    const bool keep_pair_slices =
        options.enable_local_fitting || (f12_active && options.enable_local_cabs);
    if (keep_pair_slices && n_pairs_act > 0) {
      // build_uhf_pair_local_slices populates all 13 [n_aux, n_ri] pair slices whenever local
      // fitting or local CABS is active (including non-F12 runs where unused F12 fields copy
      // rc_glob), plus fit_op (~4*n_aux^2) and cabs_op (n_cabs^2) when enabled.
      std::size_t per_pair_elems = checked_mul(13, checked_mul(n_aux, n_ri));
      if (options.enable_local_fitting) {
        per_pair_elems = checked_add(per_pair_elems, checked_mul(4, checked_mul(n_aux, n_aux)));
      }
      if (f12_active && options.enable_local_cabs && n_cabs > 0) {
        per_pair_elems = checked_add(per_pair_elems, checked_mul(n_cabs, n_cabs));
      }
      est_elems = checked_add(est_elems, checked_mul(n_pairs_act, per_pair_elems));
    }
    std::size_t peak_elems = est_elems;
    if (options.include_ccsd) {
      if (ccsd_f12_coupling) {
        est_elems = checked_add(est_elems, doubles_est);
      }
      // Retained during Lambda GMRES (t1/t2, converged r/inc caches, lambda/rhs/diag).
      const std::size_t retained_cc_elems = checked_mul(compute_forces ? 6 : 2, amp_elems);
      // Forward CCSD peak adds up to 8 DIIS amplitude + 8 DIIS error vectors + residual/step
      // buffers (freed once the forward CCSD loop exits, before Lambda GMRES starts).
      const std::size_t forward_diis_elems = checked_mul(20, amp_elems);
      peak_elems = checked_add(est_elems, std::max(retained_cc_elems, forward_diis_elems));
      est_elems = checked_add(est_elems, retained_cc_elems);
    }
    estimated_live_host_bytes = checked_mul(est_elems, sizeof(double));
    estimated_peak_host_bytes = checked_mul(peak_elems, sizeof(double));
    if (options.host_memory_budget_bytes > 0 &&
        estimated_peak_host_bytes > options.host_memory_budget_bytes) {
      throw std::runtime_error(
          "SmoothPairLocalF12Uhf host_memory_budget_bytes exceeded (including dense MP2/CC "
          "working set and retained pair fit/CABS caches): required ~" +
          std::to_string(estimated_peak_host_bytes) + " bytes > budget " +
          std::to_string(options.host_memory_budget_bytes) + " bytes");
    }
  }
  std::vector<std::size_t> vir_a_full(va, 0), vir_b_full(vb, 0);
  for (std::size_t a = 0; a < va; ++a) vir_a_full[a] = oa_full + a;
  for (std::size_t b = 0; b < vb; ++b) vir_b_full[b] = ob_full + b;

  std::size_t total_work = 0;
  std::size_t corr_work = 0;

  // 2. Spin-resolved CABS singles (invariant under active occupied rotation).
  const auto t_cabs0 = Clock::now();
  double e_cabs_total = 0.0;
  std::vector<double> bar_fock_cabs_a(n_ri * n_ri, 0.0);
  std::vector<double> bar_fock_cabs_b(n_ri * n_ri, 0.0);
  if (f12_active) {
    if (oa_full > 0) {
      const auto ca =
          f12::solve_cabs_singles_cpu(oa_full, n_ri, state.fock_ri_alpha, compute_forces, plan);
      e_cabs_total += 0.5 * ca.energy;
      total_work += ca.contraction_work;
      if (compute_forces) {
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_fock_cabs_a[k] = 0.5 * ca.bar_fock[k];
      }
    }
    if (ob_full > 0) {
      const auto cb =
          f12::solve_cabs_singles_cpu(ob_full, n_ri, state.fock_ri_beta, compute_forces, plan);
      e_cabs_total += 0.5 * cb.energy;
      total_work += cb.contraction_work;
      if (compute_forces) {
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_fock_cabs_b[k] = 0.5 * cb.bar_fock[k];
      }
    }
  }
  const auto t_cabs1 = Clock::now();

  // 3. Spin-resolved active occupied Pipek-Mezey localization and exact tensor rotation.
  const auto t_dom0 = Clock::now();
  std::vector<double> c_act_a(n_obs_ao * oa, 0.0), c_act_b(n_obs_ao * ob, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t i = 0; i < oa; ++i)
      c_act_a[mu * oa + i] = state.mo_coefficients_obs_alpha[mu * n_mo + active_occ_a[i]];
    for (std::size_t j = 0; j < ob; ++j)
      c_act_b[mu * ob + j] = state.mo_coefficients_obs_beta[mu * n_mo + active_occ_b[j]];
  }
  const bool loc_a = options.localize_occupied && (oa > 1);
  const bool loc_b = options.localize_occupied && (ob > 1);
  const bool localized_any = loc_a || loc_b;

  PipekMezeyResult pm_a{}, pm_b{};
  std::vector<double> u_a(oa * oa, 0.0), u_b(ob * ob, 0.0);
  for (std::size_t i = 0; i < oa; ++i) u_a[i * oa + i] = 1.0;
  for (std::size_t j = 0; j < ob; ++j) u_b[j * ob + j] = 1.0;
  std::vector<double> c_loc_a = c_act_a;
  std::vector<double> c_loc_b = c_act_b;
  if (loc_a) {
    pm_a = localize_pipek_mezey_mulliken(obs_system, c_act_a, state.obs_overlap, oa, 1.0e-12, 400,
                                         {}, plan);
    u_a = pm_a.rotation;
    c_loc_a = pm_a.localized_occ;
  }
  if (loc_b) {
    pm_b = localize_pipek_mezey_mulliken(obs_system, c_act_b, state.obs_overlap, ob, 1.0e-12, 400,
                                         {}, plan);
    u_b = pm_b.rotation;
    c_loc_b = pm_b.localized_occ;
  }

  const auto r_ri_a = build_embedded_rotation(n_ri, active_occ_a, u_a);
  const auto r_ri_b = build_embedded_rotation(n_ri, active_occ_b, u_b);
  const auto r_obs_a = build_embedded_rotation(n_mo, active_occ_a, u_a);
  const auto r_obs_b = build_embedded_rotation(n_mo, active_occ_b, u_b);

  const auto fock_a_rot =
      loc_a ? rotate_matrix_lr(n_ri, n_ri, r_ri_a, state.fock_ri_alpha, r_ri_a, plan)
            : state.fock_ri_alpha;
  const auto fock_b_rot =
      loc_b ? rotate_matrix_lr(n_ri, n_ri, r_ri_b, state.fock_ri_beta, r_ri_b, plan)
            : state.fock_ri_beta;
  const auto exch_a_rot =
      loc_a ? rotate_matrix_lr(n_ri, n_ri, r_ri_a, state.exchange_ri_alpha, r_ri_a, plan)
            : state.exchange_ri_alpha;
  const auto exch_b_rot =
      loc_b ? rotate_matrix_lr(n_ri, n_ri, r_ri_b, state.exchange_ri_beta, r_ri_b, plan)
            : state.exchange_ri_beta;
  const auto cross_rot =
      localized_any ? rotate_matrix_lr(n_ri, n_ri, r_ri_a, state.cross_overlap_ri, r_ri_b, plan)
                    : state.cross_overlap_ri;

  const auto fit_a_rot =
      loc_a ? rotate_occ_slices(state.fit_by_occ_alpha, oa_full, n_aux, n_ri, active_occ_a, u_a)
            : state.fit_by_occ_alpha;
  const auto fit_b_rot =
      loc_b ? rotate_occ_slices(state.fit_by_occ_beta, ob_full, n_aux, n_ri, active_occ_b, u_b)
            : state.fit_by_occ_beta;
  const auto rc_a_rot = loc_a ? rotate_occ_slices(state.raw_coulomb_by_occ_alpha, oa_full, n_aux,
                                                  n_ri, active_occ_a, u_a)
                              : state.raw_coulomb_by_occ_alpha;
  const auto rc_b_rot = loc_b ? rotate_occ_slices(state.raw_coulomb_by_occ_beta, ob_full, n_aux,
                                                  n_ri, active_occ_b, u_b)
                              : state.raw_coulomb_by_occ_beta;
  const auto rf_a_rot =
      (f12_active && loc_a)
          ? rotate_occ_slices(state.raw_f12_by_occ_alpha, oa_full, n_aux, n_ri, active_occ_a, u_a)
          : state.raw_f12_by_occ_alpha;
  const auto rf_b_rot =
      (f12_active && loc_b)
          ? rotate_occ_slices(state.raw_f12_by_occ_beta, ob_full, n_aux, n_ri, active_occ_b, u_b)
          : state.raw_f12_by_occ_beta;
  const auto rfs_a_rot = (f12_active && loc_a)
                             ? rotate_occ_slices(state.raw_f12_squared_by_occ_alpha, oa_full, n_aux,
                                                 n_ri, active_occ_a, u_a)
                             : state.raw_f12_squared_by_occ_alpha;
  const auto rfs_b_rot = (f12_active && loc_b)
                             ? rotate_occ_slices(state.raw_f12_squared_by_occ_beta, ob_full, n_aux,
                                                 n_ri, active_occ_b, u_b)
                             : state.raw_f12_squared_by_occ_beta;
  const auto rfg_a_rot = (f12_active && loc_a)
                             ? rotate_occ_slices(state.raw_f12_over_coulomb_by_occ_alpha, oa_full,
                                                 n_aux, n_ri, active_occ_a, u_a)
                             : state.raw_f12_over_coulomb_by_occ_alpha;
  const auto rfg_b_rot = (f12_active && loc_b)
                             ? rotate_occ_slices(state.raw_f12_over_coulomb_by_occ_beta, ob_full,
                                                 n_aux, n_ri, active_occ_b, u_b)
                             : state.raw_f12_over_coulomb_by_occ_beta;
  const auto rcm_a_rot = (f12_active && loc_a)
                             ? rotate_occ_slices(state.raw_double_commutator_by_occ_alpha, oa_full,
                                                 n_aux, n_ri, active_occ_a, u_a)
                             : state.raw_double_commutator_by_occ_alpha;
  const auto rcm_b_rot = (f12_active && loc_b)
                             ? rotate_occ_slices(state.raw_double_commutator_by_occ_beta, ob_full,
                                                 n_aux, n_ri, active_occ_b, u_b)
                             : state.raw_double_commutator_by_occ_beta;

  const auto b_mo_a_rot = loc_a
                              ? rotate_obs_3c(session.b_mo_corr_alpha(), n_aux, n_mo, r_obs_a, plan)
                              : session.b_mo_corr_alpha();
  const auto b_mo_b_rot = loc_b
                              ? rotate_obs_3c(session.b_mo_corr_beta(), n_aux, n_mo, r_obs_b, plan)
                              : session.b_mo_corr_beta();
  const auto fit_obs_a_rot =
      loc_a ? rotate_obs_3c(session.fit_coul_obs_alpha(), n_aux, n_mo, r_obs_a, plan)
            : session.fit_coul_obs_alpha();
  const auto fit_obs_b_rot =
      loc_b ? rotate_obs_3c(session.fit_coul_obs_beta(), n_aux, n_mo, r_obs_b, plan)
            : session.fit_coul_obs_beta();
  const auto raw_obs_a_rot =
      loc_a ? rotate_obs_3c(session.raw_coul_obs_alpha(), n_aux, n_mo, r_obs_a, plan)
            : session.raw_coul_obs_alpha();
  const auto raw_obs_b_rot =
      loc_b ? rotate_obs_3c(session.raw_coul_obs_beta(), n_aux, n_mo, r_obs_b, plan)
            : session.raw_coul_obs_beta();

  // Build active-localized UCCSD integral blocks (works in both canonical and localized frames!).
  const auto g = f12::detail::build_uccsd_integrals(active_occ_a, active_occ_b, oa_full, ob_full,
                                                    va, vb, n_aux, n_ri, fock_a_rot, fock_b_rot,
                                                    b_mo_a_rot, b_mo_b_rot, plan);

  std::vector<double> eps_oa_diag(oa, 0.0), eps_va(va, 0.0), eps_ob_diag(ob, 0.0), eps_vb(vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i) eps_oa_diag[i] = g.foo_a[i * oa + i];
  for (std::size_t a = 0; a < va; ++a) eps_va[a] = g.fvv_a[a * va + a];
  for (std::size_t j = 0; j < ob; ++j) eps_ob_diag[j] = g.foo_b[j * ob + j];
  for (std::size_t b = 0; b < vb; ++b) eps_vb[b] = g.fvv_b[b * vb + b];

  // 4. Mulliken atom weights, spatial pair weights, PAO virtual projectors, and local fit/CABS.
  const auto obs_atoms = ao_atom_map(obs_system);
  const auto aux_atoms = ao_atom_map(df_aux_system);
  std::vector<int> ri_atoms = obs_atoms;
  if (n_ri_ao > n_obs_ao) {
    // The RI integral builder appends CABS shells using the OBS basis representation (#3621 §2c).
    const auto cabs_atoms = ao_atom_map(cabs_system, obs_system.basis_representation);
    ri_atoms.insert(ri_atoms.end(), cabs_atoms.begin(), cabs_atoms.end());
    if (ri_atoms.size() != n_ri_ao) {
      throw std::runtime_error("compute_smooth_pair_local_f12_uhf: RI atom map size mismatch (" +
                               std::to_string(ri_atoms.size()) + " != " + std::to_string(n_ri_ao) +
                               ")");
    }
  }
  const GlobalMetricSubspace metric_sub =
      options.enable_local_fitting
          ? build_global_metric_subspace(session.corr_coulomb_metric(), n_aux,
                                         options.metric_relative_threshold,
                                         state.used_inverse_cholesky_whitening, plan)
          : GlobalMetricSubspace{};
  std::vector<double> c_cabs(n_ri_ao * n_cabs, 0.0);
  if (n_cabs > 0) {
    const auto& cri = session.c_ri_alpha();
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu)
      for (std::size_t x = 0; x < n_cabs; ++x) c_cabs[mu * n_cabs + x] = cri[mu * n_ri + n_mo + x];
  }

  std::vector<double> s_c_loc_a(n_obs_ao * oa, 0.0), s_c_loc_b(n_obs_ao * ob, 0.0);
  if (oa > 0) {
    tensor::cpu_gemm('N', 'N', n_obs_ao, oa, n_obs_ao, state.obs_overlap.data(), c_loc_a.data(),
                     s_c_loc_a.data(), 1.0, 0.0, plan);
  }
  if (ob > 0) {
    tensor::cpu_gemm('N', 'N', n_obs_ao, ob, n_obs_ao, state.obs_overlap.data(), c_loc_b.data(),
                     s_c_loc_b.data(), 1.0, 0.0, plan);
  }
  std::vector<double> d_atom_a(oa * n_atoms, 0.0), d_atom_b(ob * n_atoms, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    const int atom = obs_atoms[mu];
    for (std::size_t i = 0; i < oa; ++i)
      d_atom_a[i * n_atoms + atom] += c_loc_a[mu * oa + i] * s_c_loc_a[mu * oa + i];
    for (std::size_t j = 0; j < ob; ++j)
      d_atom_b[j * n_atoms + atom] += c_loc_b[mu * ob + j] * s_c_loc_b[mu * ob + j];
  }

  // Pair weights w_pair_aa [oa*oa], w_pair_bb [ob*ob], w_pair_ab [oa*ob] and derivatives dw/ds.
  std::vector<double> w_pair_aa(oa * oa, 1.0), dw_pair_aa(oa * oa, 0.0);
  std::vector<double> w_pair_bb(ob * ob, 1.0), dw_pair_bb(ob * ob, 0.0);
  std::vector<double> w_pair_ab(oa * ob, 1.0), dw_pair_ab(oa * ob, 0.0);
  double pair_w_sum = 0.0, min_pair_w = 1.0;
  std::size_t n_total_pairs = 0;
  auto eval_pair_w = [&](const double* di, const double* dj, double& w_out, double& dw_out) {
    if (!options.enable_pair_screening) {
      w_out = 1.0;
      dw_out = 0.0;
    } else {
      double s = 0.0;
      for (std::size_t a = 0; a < n_atoms; ++a) s += di[a] * dj[a];
      w_out = quintic_smoothstep(s, options.pair_lo, options.pair_hi);
      dw_out = quintic_smoothstep_deriv(s, options.pair_lo, options.pair_hi);
    }
    pair_w_sum += w_out;
    min_pair_w = std::min(min_pair_w, w_out);
    ++n_total_pairs;
  };
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t j = i + 1; j < oa; ++j) {
      double w = 1.0, dw = 0.0;
      eval_pair_w(d_atom_a.data() + i * n_atoms, d_atom_a.data() + j * n_atoms, w, dw);
      w_pair_aa[i * oa + j] = w_pair_aa[j * oa + i] = w;
      dw_pair_aa[i * oa + j] = dw_pair_aa[j * oa + i] = dw;
    }
  }
  for (std::size_t i = 0; i < ob; ++i) {
    for (std::size_t j = i + 1; j < ob; ++j) {
      double w = 1.0, dw = 0.0;
      eval_pair_w(d_atom_b.data() + i * n_atoms, d_atom_b.data() + j * n_atoms, w, dw);
      w_pair_bb[i * ob + j] = w_pair_bb[j * ob + i] = w;
      dw_pair_bb[i * ob + j] = dw_pair_bb[j * ob + i] = dw;
    }
  }
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t j = 0; j < ob; ++j) {
      eval_pair_w(d_atom_a.data() + i * n_atoms, d_atom_b.data() + j * n_atoms,
                  w_pair_ab[i * ob + j], dw_pair_ab[i * ob + j]);
    }
  }

  // Smooth PAO virtual domain projectors F_pao = U_v^T diag(w_pao) U_v when enabled.
  tensor::CpuSymmetricEigenResult s_obs_eig;
  std::vector<double> s_obs_half, u_va, u_vb, c_vir_a, c_vir_b;
  std::vector<std::vector<double>> f_pao_aa, f_pao_bb, f_pao_ab_a, f_pao_ab_b;
  std::vector<std::vector<double>> wpao_aa, dwpao_aa, wpao_bb, dwpao_bb, wpao_ab, dwpao_ab;
  double pao_rank_sum = 0.0;
  std::size_t pao_rank_cnt = 0;
  if (options.enable_pao_domain) {
    s_obs_eig = tensor::cpu_symmetric_eigen(state.obs_overlap, n_obs_ao, plan);
    s_obs_half.assign(n_obs_ao * n_obs_ao, 0.0);
    std::vector<double> vs(n_obs_ao * n_obs_ao, 0.0);
    for (std::size_t k = 0; k < n_obs_ao; ++k) {
      const double sk = std::sqrt(std::max(0.0, s_obs_eig.values[k]));
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
        vs[mu * n_obs_ao + k] = s_obs_eig.vectors[mu * n_obs_ao + k] * sk;
    }
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_obs_ao, vs.data(), s_obs_eig.vectors.data(),
                     s_obs_half.data(), 1.0, 0.0, plan);
    c_vir_a.assign(n_obs_ao * va, 0.0);
    c_vir_b.assign(n_obs_ao * vb, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t a = 0; a < va; ++a)
        c_vir_a[mu * va + a] = state.mo_coefficients_obs_alpha[mu * n_mo + oa_full + a];
      for (std::size_t b = 0; b < vb; ++b)
        c_vir_b[mu * vb + b] = state.mo_coefficients_obs_beta[mu * n_mo + ob_full + b];
    }
    u_va.assign(n_obs_ao * va, 0.0);
    u_vb.assign(n_obs_ao * vb, 0.0);
    if (va > 0)
      tensor::cpu_gemm('N', 'N', n_obs_ao, va, n_obs_ao, s_obs_half.data(), c_vir_a.data(),
                       u_va.data(), 1.0, 0.0, plan);
    if (vb > 0)
      tensor::cpu_gemm('N', 'N', n_obs_ao, vb, n_obs_ao, s_obs_half.data(), c_vir_b.data(),
                       u_vb.data(), 1.0, 0.0, plan);

    auto build_pao_mat = [&](const double* di, const double* dj, const std::vector<double>& uv,
                             std::size_t nv, std::vector<double>& w_vec,
                             std::vector<double>& dw_vec) -> std::vector<double> {
      w_vec.assign(n_obs_ao, 0.0);
      dw_vec.assign(n_obs_ao, 0.0);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        const int atom = obs_atoms[mu];
        const double s = di[atom] + dj[atom];
        w_vec[mu] = quintic_smoothstep(s, options.pao_lo, options.pao_hi);
        dw_vec[mu] = quintic_smoothstep_deriv(s, options.pao_lo, options.pao_hi);
      }
      std::vector<double> fmat(nv * nv, 0.0);
      if (nv == 0) return fmat;
      std::vector<double> wuv(n_obs_ao * nv, 0.0);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
        for (std::size_t a = 0; a < nv; ++a) wuv[mu * nv + a] = w_vec[mu] * uv[mu * nv + a];
      tensor::cpu_gemm('T', 'N', nv, nv, n_obs_ao, uv.data(), wuv.data(), fmat.data(), 1.0, 0.0,
                       plan);
      double tr = 0.0;
      for (std::size_t a = 0; a < nv; ++a) tr += fmat[a * nv + a];
      pao_rank_sum += tr;
      ++pao_rank_cnt;
      return fmat;
    };
    f_pao_aa.resize(oa * oa);
    wpao_aa.resize(oa * oa);
    dwpao_aa.resize(oa * oa);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = i + 1; j < oa; ++j) {
        f_pao_aa[i * oa + j] =
            build_pao_mat(d_atom_a.data() + i * n_atoms, d_atom_a.data() + j * n_atoms, u_va, va,
                          wpao_aa[i * oa + j], dwpao_aa[i * oa + j]);
        f_pao_aa[j * oa + i] = f_pao_aa[i * oa + j];
      }
    f_pao_bb.resize(ob * ob);
    wpao_bb.resize(ob * ob);
    dwpao_bb.resize(ob * ob);
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = i + 1; j < ob; ++j) {
        f_pao_bb[i * ob + j] =
            build_pao_mat(d_atom_b.data() + i * n_atoms, d_atom_b.data() + j * n_atoms, u_vb, vb,
                          wpao_bb[i * ob + j], dwpao_bb[i * ob + j]);
        f_pao_bb[j * ob + i] = f_pao_bb[i * ob + j];
      }
    f_pao_ab_a.resize(oa * ob);
    f_pao_ab_b.resize(oa * ob);
    wpao_ab.resize(oa * ob);
    dwpao_ab.resize(oa * ob);
    for (std::size_t i = 0; i < oa; ++i) {
      for (std::size_t j = 0; j < ob; ++j) {
        std::vector<double> dummy_w, dummy_dw;
        f_pao_ab_a[i * ob + j] =
            build_pao_mat(d_atom_a.data() + i * n_atoms, d_atom_b.data() + j * n_atoms, u_va, va,
                          wpao_ab[i * ob + j], dwpao_ab[i * ob + j]);
        f_pao_ab_b[i * ob + j] =
            build_pao_mat(d_atom_a.data() + i * n_atoms, d_atom_b.data() + j * n_atoms, u_vb, vb,
                          dummy_w, dummy_dw);
      }
    }
  }
  const auto t_dom1 = Clock::now();

  // 5. Pair-local UHF MP2-F12/3C(FIX), C/V/V_vo/V_ov blocks, and off-diagonal occupied Fock-X.
  const auto t_mp20 = Clock::now();
  const std::size_t c_dim = std::max<std::size_t>(1, n_cabs);
  const std::size_t va_dim = std::max<std::size_t>(1, va);
  const std::size_t vb_dim = std::max<std::size_t>(1, vb);
  const std::size_t lf12_arena_sz = std::max({
      lf12_aot::pair_local_f12_fit_apply_arena_elements(n_aux, n_ri, n_mo, c_dim, 1, 1),
      lf12_aot::pair_local_f12_fit_apply_vjp_arena_elements(n_aux, n_ri, n_mo, c_dim, 1, 1),
      lf12_aot::pair_local_cabs_project_arena_elements(n_aux, n_ri, n_mo, c_dim, 1, 1),
      lf12_aot::pair_local_cabs_project_vjp_arena_elements(n_aux, n_ri, n_mo, c_dim, 1, 1),
      lf12_aot::pair_local_f12_anchored_singles_arena_elements(n_aux, n_ri, n_mo, c_dim, 1,
                                                               std::max(va_dim, vb_dim)),
      lf12_aot::pair_local_f12_anchored_singles_vjp_arena_elements(n_aux, n_ri, n_mo, c_dim, 1,
                                                                   std::max(va_dim, vb_dim)),
  });
  std::vector<double> lf12_arena(lf12_arena_sz, 0.0);

  const std::size_t ulf_oa = std::max<std::size_t>({1, oa_full, ob_full});
  const std::size_t ulf_ob = std::max<std::size_t>({1, oa_full, ob_full});
  const std::size_t ulf_va = std::max<std::size_t>({1, va, vb});
  const std::size_t ulf_vb = std::max<std::size_t>({1, va, vb});
  const std::size_t ulf12_arena_sz = std::max({
      ulf12_aot::uhf_f12_offdiag_fx_ss_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va, ulf_vb),
      ulf12_aot::uhf_f12_offdiag_fx_ss_vjp_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va,
                                                          ulf_vb),
      ulf12_aot::uhf_f12_offdiag_fx_ab_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va, ulf_vb),
      ulf12_aot::uhf_f12_offdiag_fx_ab_vjp_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va,
                                                          ulf_vb),
      ulf12_aot::uhf_f12_pair_project_ss_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va,
                                                        ulf_vb),
      ulf12_aot::uhf_f12_pair_project_ss_vjp_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va,
                                                            ulf_vb),
      ulf12_aot::uhf_f12_pair_project_ab_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va,
                                                        ulf_vb),
      ulf12_aot::uhf_f12_pair_project_ab_vjp_arena_elements(n_mo, ulf_oa, ulf_ob, c_dim, ulf_va,
                                                            ulf_vb),
  });
  std::vector<double> ulf12_arena(ulf12_arena_sz, 0.0);

  const std::size_t tile_v = std::max<std::size_t>(1, options.v_tile_size);
  const std::size_t max_tile_v =
      std::max<std::size_t>(1, std::min(tile_v, std::max({va, vb, oa, ob})));
  std::vector<double> vtile_arena;
  if (f12_active) {
    vtile_arena.assign(
        std::max(vtile_aot::cc_f12_v_tile_arena_elements(n_mo, n_aux, max_tile_v, max_tile_v),
                 compute_forces ? vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                      n_mo, n_aux, max_tile_v, max_tile_v)
                                : std::size_t{0}),
        0.0);
  }

  // Pair-local storage for g_loc, C, V, V_vo, V_ov, uncoupled F12 energies, and pair slices.
  // Skip F12-only c/v tensors when F12 is disabled (#3621 §2c).
  std::vector<double> g_loc_aa = g.goovv_aa;
  std::vector<double> g_loc_bb = g.goovv_bb;
  std::vector<double> g_loc_ab = g.goovv_ab;
  std::vector<double> c_aa(f12_active ? oa * oa * va * va : 0, 0.0),
      c_bb(f12_active ? ob * ob * vb * vb : 0, 0.0), c_ab(f12_active ? oa * ob * va * vb : 0, 0.0);
  std::vector<double> v_aa(f12_active ? oa * oa * va * va : 0, 0.0),
      v_bb(f12_active ? ob * ob * vb * vb : 0, 0.0), v_ab(f12_active ? oa * ob * va * vb : 0, 0.0);
  std::vector<double> v_vo_aa(f12_active ? oa * oa * va * oa : 0, 0.0);
  std::vector<double> v_vo_bb(f12_active ? ob * ob * vb * ob : 0, 0.0);
  std::vector<double> v_vo_ab(f12_active ? oa * ob * va * ob : 0, 0.0);
  std::vector<double> v_ov_ab(f12_active ? oa * ob * oa * vb : 0, 0.0);

  // Pair-local slices cached when local fit/CABS enabled or forces requested.
  std::vector<UhfPairLocalSlices> slices_aa(oa * oa), slices_bb(ob * ob), slices_ab(oa * ob);
  const bool run_offdiag_fx = f12_active && localized_any;
  // Off-diagonal Fock-X cached geminal blocks per pair:
  std::vector<std::vector<double>> gem_aa_obs(run_offdiag_fx ? oa * oa : 0);
  std::vector<std::vector<double>> gem_aa_oc(run_offdiag_fx ? oa * oa : 0);
  std::vector<std::vector<double>> gem_aa_co(run_offdiag_fx ? oa * oa : 0);
  std::vector<std::vector<double>> f2_aa_occ(run_offdiag_fx ? oa * oa : 0);
  std::vector<std::vector<double>> gem_bb_obs(run_offdiag_fx ? ob * ob : 0);
  std::vector<std::vector<double>> gem_bb_oc(run_offdiag_fx ? ob * ob : 0);
  std::vector<std::vector<double>> gem_bb_co(run_offdiag_fx ? ob * ob : 0);
  std::vector<std::vector<double>> f2_bb_occ(run_offdiag_fx ? ob * ob : 0);
  std::vector<std::vector<double>> gem_ab_obs(run_offdiag_fx ? oa * ob : 0);
  std::vector<std::vector<double>> gem_ab_oc(run_offdiag_fx ? oa * ob : 0);
  std::vector<std::vector<double>> gem_ab_co(run_offdiag_fx ? oa * ob : 0);
  std::vector<std::vector<double>> ff_ab_dr(run_offdiag_fx ? oa * ob : 0);

  double fit_rank_sum = 0.0, cabs_rank_sum = 0.0;
  std::size_t fit_rank_cnt = 0, cabs_rank_cnt = 0;

  double e_f12_uncoupled = 0.0;
  std::vector<double> e_f12_occ_a(oa, 0.0), e_f12_occ_b(ob, 0.0);
  std::vector<double> e_unc_aa(oa * oa, 0.0), e_unc_bb(ob * ob, 0.0), e_unc_ab(oa * ob, 0.0);

  // Build CABS Fock blocks for C_vv construction.
  std::vector<double> fa_vc(va * n_cabs, 0.0), fb_vc(vb * n_cabs, 0.0);
  for (std::size_t a = 0; a < va; ++a)
    for (std::size_t x = 0; x < n_cabs; ++x)
      fa_vc[a * n_cabs + x] = fock_a_rot[(oa_full + a) * n_ri + n_mo + x];
  for (std::size_t b = 0; b < vb; ++b)
    for (std::size_t x = 0; x < n_cabs; ++x)
      fb_vc[b * n_cabs + x] = fock_b_rot[(ob_full + b) * n_ri + n_mo + x];

  // 5a. Same-spin pairs (alpha-alpha and beta-beta).
  auto eval_same_spin_pairs = [&](bool is_alpha) {
    const std::size_t o = is_alpha ? oa : ob;
    const std::size_t o_full = is_alpha ? oa_full : ob_full;
    const std::size_t v = is_alpha ? va : vb;
    if (o < 2 || v == 0) return;
    const auto& act_occ = is_alpha ? active_occ_a : active_occ_b;
    const auto& vir_idx = is_alpha ? vir_a_full : vir_b_full;
    const auto& eps_o = is_alpha ? eps_oa_diag : eps_ob_diag;
    const auto& eps_v = is_alpha ? eps_va : eps_vb;
    const auto& d_atom = is_alpha ? d_atom_a : d_atom_b;
    const auto& fock_ri = is_alpha ? fock_a_rot : fock_b_rot;
    const auto& exch_ri = is_alpha ? exch_a_rot : exch_b_rot;
    const auto& f_vc = is_alpha ? fa_vc : fb_vc;
    const auto& fit_glob = is_alpha ? fit_a_rot : fit_b_rot;
    const auto& rc_glob = is_alpha ? rc_a_rot : rc_b_rot;
    const auto& rf_glob = is_alpha ? rf_a_rot : rf_b_rot;
    const auto& rfs_glob = is_alpha ? rfs_a_rot : rfs_b_rot;
    const auto& rfg_glob = is_alpha ? rfg_a_rot : rfg_b_rot;
    const auto& rcm_glob = is_alpha ? rcm_a_rot : rcm_b_rot;
    const auto& fit_obs = is_alpha ? fit_obs_a_rot : fit_obs_b_rot;
    const auto& raw_obs = is_alpha ? raw_obs_a_rot : raw_obs_b_rot;
    auto& w_pair = is_alpha ? w_pair_aa : w_pair_bb;
    auto& g_loc = is_alpha ? g_loc_aa : g_loc_bb;
    auto& c_ss = is_alpha ? c_aa : c_bb;
    auto& v_ss = is_alpha ? v_aa : v_bb;
    auto& v_vo_ss = is_alpha ? v_vo_aa : v_vo_bb;
    auto& slices = is_alpha ? slices_aa : slices_bb;
    auto& e_unc = is_alpha ? e_unc_aa : e_unc_bb;
    auto& e_f12_occ = is_alpha ? e_f12_occ_a : e_f12_occ_b;
    auto& g_obs_cache = is_alpha ? gem_aa_obs : gem_bb_obs;
    auto& g_oc_cache = is_alpha ? gem_aa_oc : gem_bb_oc;
    auto& g_co_cache = is_alpha ? gem_aa_co : gem_bb_co;
    auto& f2_cache = is_alpha ? f2_aa_occ : f2_bb_occ;

    std::vector<double> ss_arena;
    if (f12_active) {
      ss_arena.assign(std::max(same_aot::mp2_f12_same_spin_arena_elements(o_full, v, n_cabs, n_aux),
                               compute_forces ? same_aot::mp2_f12_same_spin_vjp_arena_elements(
                                                    o_full, v, n_cabs, n_aux)
                                              : std::size_t{0}),
                      0.0);
    }
    std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
    for (std::size_t i = 0; i < o; ++i) {
      const std::size_t ifull = act_occ[i];
      for (std::size_t j = i + 1; j < o; ++j) {
        const std::size_t jfull = act_occ[j];
        const std::size_t pid = i * o + j;
        const double wp = w_pair[pid];
        if (options.enable_local_fitting || (f12_active && options.enable_local_cabs)) {
          slices[pid] = build_uhf_pair_local_slices(
              options.enable_local_fitting, f12_active && options.enable_local_cabs, n_aux, n_mo,
              n_cabs, session.corr_coulomb_metric(), metric_sub, aux_atoms, c_cabs, session.s_ri(),
              n_ri_ao, ri_atoms, d_atom.data() + i * n_atoms, d_atom.data() + j * n_atoms,
              options.fit_lo, options.fit_hi, options.fit_gamma, options.cabs_lo, options.cabs_hi,
              fit_glob[ifull], fit_glob[jfull], rc_glob[ifull], rc_glob[jfull],
              f12_active ? rf_glob[ifull] : rc_glob[ifull],
              f12_active ? rf_glob[jfull] : rc_glob[jfull],
              f12_active ? rfs_glob[ifull] : rc_glob[ifull],
              f12_active ? rfs_glob[jfull] : rc_glob[jfull],
              f12_active ? rfg_glob[ifull] : rc_glob[ifull],
              f12_active ? rfg_glob[jfull] : rc_glob[jfull],
              f12_active ? rcm_glob[ifull] : rc_glob[ifull],
              f12_active ? rcm_glob[jfull] : rc_glob[jfull], lf12_arena, plan, corr_work);
          if (slices[pid].fit_op.active) {
            fit_rank_sum += slices[pid].fit_op.eff_rank;
            ++fit_rank_cnt;
          }
          if (slices[pid].cabs_op.active) {
            cabs_rank_sum += slices[pid].cabs_op.eff_rank;
            ++cabs_rank_cnt;
          }
        }
        const auto& fit_i = slices[pid].fit_i.empty() ? fit_glob[ifull] : slices[pid].fit_i;
        const auto& fit_j = slices[pid].fit_j.empty() ? fit_glob[jfull] : slices[pid].fit_j;
        const auto& rc_j = slices[pid].rc_j.empty() ? rc_glob[jfull] : slices[pid].rc_j;
        if (options.enable_local_fitting) {
          const auto g_raw =
              eval_pair_g_loc_raw(n_aux, n_ri, v, o_full, v, o_full, fit_i, rc_j, plan);
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t b = 0; b < v; ++b) {
              const double gv = g_raw[a * v + b] - g_raw[b * v + a];
              g_loc[((i * o + j) * v + a) * v + b] = gv;
              g_loc[((j * o + i) * v + a) * v + b] = -gv;
            }
          }
        }
        if (!f12_active) continue;
        const auto& rf_i = slices[pid].rf_i.empty() ? rf_glob[ifull] : slices[pid].rf_i;
        const auto& rf_j = slices[pid].rf_j.empty() ? rf_glob[jfull] : slices[pid].rf_j;
        const auto& rfs_i = slices[pid].rfs_i.empty() ? rfs_glob[ifull] : slices[pid].rfs_i;
        const auto& rfs_j = slices[pid].rfs_j.empty() ? rfs_glob[jfull] : slices[pid].rfs_j;
        const auto& rfg_i = slices[pid].rfg_i.empty() ? rfg_glob[ifull] : slices[pid].rfg_i;
        const auto& rfg_j = slices[pid].rfg_j.empty() ? rfg_glob[jfull] : slices[pid].rfg_j;
        const auto& rcm_i = slices[pid].rcm_i.empty() ? rcm_glob[ifull] : slices[pid].rcm_i;
        const auto& rcm_j = slices[pid].rcm_j.empty() ? rcm_glob[jfull] : slices[pid].rcm_j;

        // Same-spin C_vv, V_vv, V_vo (using pair-local fit & CABS slices).
        const auto f_vc_raw = f12::detail::build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, v, o_full, n_cabs, n_mo, fit_i, fit_j, rf_i, rf_j, state.metric_f12, plan);
        const auto f_cv_raw = f12::detail::build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_cabs, n_mo, v, o_full, fit_i, fit_j, rf_i, rf_j, state.metric_f12, plan);
        std::vector<double> c_raw(v * v, 0.0);
        tensor::cpu_gemm('N', 'T', v, v, n_cabs, f_vc_raw.data(), f_vc.data(), c_raw.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', v, v, n_cabs, f_vc.data(), f_cv_raw.data(), c_raw.data(), 1.0,
                         1.0, plan);
        for (std::size_t a = 0; a < v; ++a) {
          for (std::size_t b = 0; b < v; ++b) {
            const double cab = 0.25 * (c_raw[a * v + b] - c_raw[b * v + a]);
            c_ss[((i * o + j) * v + a) * v + b] = cab;
            c_ss[((j * o + i) * v + a) * v + b] = -cab;
          }
        }
        const auto g_obs_raw = f12::detail::build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_mo, 0, n_mo, 0, fit_i, fit_j, rf_i, rf_j, state.metric_f12, plan);
        if (options.include_ccsd && ccsd_f12_coupling) {
          const auto fg_obs_raw = f12::detail::build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_mo, 0, n_mo, 0, fit_i, fit_j, rfg_i, rfg_j,
              state.metric_f12_over_coulomb, plan);
          std::vector<double> g_obs_as(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q)
              g_obs_as[p * n_mo + q] = 0.25 * (g_obs_raw[p * n_mo + q] - g_obs_raw[q * n_mo + p]);
          std::vector<double> fg_vv_as(v * v, 0.0);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t b = 0; b < v; ++b)
              fg_vv_as[a * v + b] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + (o_full + b)] -
                                            fg_obs_raw[(o_full + b) * n_mo + (o_full + a)]);
          const auto v_pair =
              eval_uhf_v_from_dressed(vir_idx, vir_idx, n_mo, n_aux, tile_v, g_obs_as, fg_vv_as,
                                      fit_obs, raw_obs, vtile_arena, corr_work);
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t b = 0; b < v; ++b) {
              v_ss[((i * o + j) * v + a) * v + b] = v_pair[a * v + b];
              v_ss[((j * o + i) * v + a) * v + b] = -v_pair[a * v + b];
            }
          }
          std::vector<double> fg_vo_as(v * o, 0.0);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t k = 0; k < o; ++k)
              fg_vo_as[a * o + k] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + act_occ[k]] -
                                            fg_obs_raw[act_occ[k] * n_mo + (o_full + a)]);
          const auto v_vo_pair =
              eval_uhf_v_from_dressed(vir_idx, act_occ, n_mo, n_aux, tile_v, g_obs_as, fg_vo_as,
                                      fit_obs, raw_obs, vtile_arena, corr_work);
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t k = 0; k < o; ++k) {
              v_vo_ss[((i * o + j) * v + a) * o + k] = v_vo_pair[a * o + k];
              v_vo_ss[((j * o + i) * v + a) * o + k] = -v_vo_pair[a * o + k];
            }
          }
        }
        if (run_offdiag_fx) {
          g_obs_cache[pid] = g_obs_raw;
          g_oc_cache[pid] = f12::detail::build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, o_full, 0, n_cabs, n_mo, fit_i, fit_j, rf_i, rf_j, state.metric_f12,
              plan);
          g_co_cache[pid] = f12::detail::build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_cabs, n_mo, o_full, 0, fit_i, fit_j, rf_i, rf_j, state.metric_f12,
              plan);
          f2_cache[pid] = f12::detail::build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, o_full, 0, o_full, 0, fit_i, fit_j, rfs_i, rfs_j,
              state.metric_f12_squared, plan);
        }

        // Uncoupled 3C(FIX) pair energy via compiler AOT `mp2_f12_same_spin`.
        std::fill(sel_i.begin(), sel_i.end(), 0.0);
        std::fill(sel_j.begin(), sel_j.end(), 0.0);
        sel_i[ifull] = 1.0;
        sel_j[jfull] = 1.0;
        same_aot::mp2_f12_same_spin_Inputs sin{};
        sin.exchange = exch_ri.data();
        sin.fit_i = fit_i.data();
        sin.fit_j = fit_j.data();
        sin.fock = fock_ri.data();
        sin.metric_double_commutator = state.metric_double_commutator.data();
        sin.metric_f12 = state.metric_f12.data();
        sin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
        sin.metric_f12_squared = state.metric_f12_squared.data();
        sin.raw_coulomb_j = rc_j.data();
        sin.raw_double_commutator_i = rcm_i.data();
        sin.raw_double_commutator_j = rcm_j.data();
        sin.raw_f12_i = rf_i.data();
        sin.raw_f12_j = rf_j.data();
        sin.raw_f12_over_coulomb_i = rfg_i.data();
        sin.raw_f12_over_coulomb_j = rfg_j.data();
        sin.raw_f12_squared_i = rfs_i.data();
        sin.raw_f12_squared_j = rfs_j.data();
        sin.select_i = sel_i.data();
        sin.select_j = sel_j.data();
        const auto sout = same_aot::run_mp2_f12_same_spin_cpu(
            o_full, v, n_cabs, n_aux, sin, ss_arena.data(), ss_arena.size(),
            &f12::detail::dispatch_uccsd_pair_gemm);
        corr_work += same_aot::mp2_f12_same_spin_contraction_work(o_full, v, n_cabs, n_aux);
        double e_c_diag = 0.0;
        for (std::size_t a = 0; a < v; ++a) {
          for (std::size_t b = 0; b < v; ++b) {
            const std::size_t idx = ((i * o + j) * v + a) * v + b;
            const double gv = g_loc[idx];
            const double cv = c_ss[idx];
            const double gap = eps_v[a] + eps_v[b] - eps_o[i] - eps_o[j];
            e_c_diag -= 0.5 * ((gv + cv) * (gv + cv) - gv * gv) / gap;
          }
        }
        const double eu = sout.pair_energy[0] - e_c_diag;
        e_unc[pid] = eu;
        e_f12_uncoupled += wp * eu;
        e_f12_occ[i] += 0.5 * wp * eu;
        e_f12_occ[j] += 0.5 * wp * eu;
      }
    }
  };
  eval_same_spin_pairs(true);
  eval_same_spin_pairs(false);

  // 5b. Opposite-spin pairs (alpha-beta).
  {
    std::vector<double> opp_arena;
    if (f12_active && oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
      opp_arena.assign(
          std::max(opp_aot::mp2_f12_opp_spin_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux),
                   compute_forces ? opp_aot::mp2_f12_opp_spin_vjp_arena_elements(oa_full, ob_full,
                                                                                 n_mo, n_ri, n_aux)
                                  : std::size_t{0}),
          0.0);
    }
    std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < ob; ++j) {
        const std::size_t jfull = active_occ_b[j];
        const std::size_t pid = i * ob + j;
        const double wp = w_pair_ab[pid];
        if (options.enable_local_fitting || (f12_active && options.enable_local_cabs)) {
          slices_ab[pid] = build_uhf_pair_local_slices(
              options.enable_local_fitting, f12_active && options.enable_local_cabs, n_aux, n_mo,
              n_cabs, session.corr_coulomb_metric(), metric_sub, aux_atoms, c_cabs, session.s_ri(),
              n_ri_ao, ri_atoms, d_atom_a.data() + i * n_atoms, d_atom_b.data() + j * n_atoms,
              options.fit_lo, options.fit_hi, options.fit_gamma, options.cabs_lo, options.cabs_hi,
              fit_a_rot[ifull], fit_b_rot[jfull], rc_a_rot[ifull], rc_b_rot[jfull],
              f12_active ? rf_a_rot[ifull] : rc_a_rot[ifull],
              f12_active ? rf_b_rot[jfull] : rc_b_rot[jfull],
              f12_active ? rfs_a_rot[ifull] : rc_a_rot[ifull],
              f12_active ? rfs_b_rot[jfull] : rc_b_rot[jfull],
              f12_active ? rfg_a_rot[ifull] : rc_a_rot[ifull],
              f12_active ? rfg_b_rot[jfull] : rc_b_rot[jfull],
              f12_active ? rcm_a_rot[ifull] : rc_a_rot[ifull],
              f12_active ? rcm_b_rot[jfull] : rc_b_rot[jfull], lf12_arena, plan, corr_work);
          if (slices_ab[pid].fit_op.active) {
            fit_rank_sum += slices_ab[pid].fit_op.eff_rank;
            ++fit_rank_cnt;
          }
          if (slices_ab[pid].cabs_op.active) {
            cabs_rank_sum += slices_ab[pid].cabs_op.eff_rank;
            ++cabs_rank_cnt;
          }
        }
        const auto& fit_i = slices_ab[pid].fit_i.empty() ? fit_a_rot[ifull] : slices_ab[pid].fit_i;
        const auto& fit_j = slices_ab[pid].fit_j.empty() ? fit_b_rot[jfull] : slices_ab[pid].fit_j;
        const auto& rc_j = slices_ab[pid].rc_j.empty() ? rc_b_rot[jfull] : slices_ab[pid].rc_j;
        if (options.enable_local_fitting && va > 0 && vb > 0) {
          const auto g_raw =
              eval_pair_g_loc_raw(n_aux, n_ri, va, oa_full, vb, ob_full, fit_i, rc_j, plan);
          std::copy_n(g_raw.data(), va * vb, g_loc_ab.data() + pid * va * vb);
        }
        if (!f12_active || va == 0 || vb == 0) continue;
        const auto& rf_i = slices_ab[pid].rf_i.empty() ? rf_a_rot[ifull] : slices_ab[pid].rf_i;
        const auto& rf_j = slices_ab[pid].rf_j.empty() ? rf_b_rot[jfull] : slices_ab[pid].rf_j;
        const auto& rfs_i = slices_ab[pid].rfs_i.empty() ? rfs_a_rot[ifull] : slices_ab[pid].rfs_i;
        const auto& rfs_j = slices_ab[pid].rfs_j.empty() ? rfs_b_rot[jfull] : slices_ab[pid].rfs_j;
        const auto& rfg_i = slices_ab[pid].rfg_i.empty() ? rfg_a_rot[ifull] : slices_ab[pid].rfg_i;
        const auto& rfg_j = slices_ab[pid].rfg_j.empty() ? rfg_b_rot[jfull] : slices_ab[pid].rfg_j;
        const auto& rcm_i = slices_ab[pid].rcm_i.empty() ? rcm_a_rot[ifull] : slices_ab[pid].rcm_i;
        const auto& rcm_j = slices_ab[pid].rcm_j.empty() ? rcm_b_rot[jfull] : slices_ab[pid].rcm_j;

        const auto f_raw_ri = f12::detail::build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_ri, 0, n_ri, 0, fit_i, fit_j, rf_i, rf_j, state.metric_f12, plan);
        const auto f_dr = f12::detail::dress_opp_spin_ri(n_ri, f_raw_ri, cross_rot, plan);
        std::vector<double> f_vc(va * n_cabs, 0.0), f_cv(n_cabs * vb, 0.0);
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            f_vc[a * n_cabs + x] = f_dr[(oa_full + a) * n_ri + (n_mo + x)];
        for (std::size_t x = 0; x < n_cabs; ++x)
          for (std::size_t b = 0; b < vb; ++b)
            f_cv[x * vb + b] = f_dr[(n_mo + x) * n_ri + (ob_full + b)];
        std::vector<double> c_pair(va * vb, 0.0);
        tensor::cpu_gemm('N', 'T', va, vb, n_cabs, f_vc.data(), fb_vc.data(), c_pair.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', va, vb, n_cabs, fa_vc.data(), f_cv.data(), c_pair.data(), 1.0,
                         1.0, plan);
        std::copy_n(c_pair.data(), va * vb, c_ab.data() + pid * va * vb);

        if (options.include_ccsd && ccsd_f12_coupling) {
          const auto fg_raw_ri = f12::detail::build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, fit_i, fit_j, rfg_i, rfg_j,
              state.metric_f12_over_coulomb, plan);
          const auto fg_dr = f12::detail::dress_opp_spin_ri(n_ri, fg_raw_ri, cross_rot, plan);
          std::vector<double> gem_obs(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q) gem_obs[p * n_mo + q] = f_dr[p * n_ri + q];
          std::vector<double> fg_vv(va * vb, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b)
              fg_vv[a * vb + b] = fg_dr[(oa_full + a) * n_ri + (ob_full + b)];
          const auto v_pair =
              eval_uhf_v_from_dressed(vir_a_full, vir_b_full, n_mo, n_aux, tile_v, gem_obs, fg_vv,
                                      fit_obs_a_rot, raw_obs_b_rot, vtile_arena, corr_work);
          std::copy_n(v_pair.data(), va * vb, v_ab.data() + pid * va * vb);

          std::vector<double> fg_vo(va * ob, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t l = 0; l < ob; ++l)
              fg_vo[a * ob + l] = fg_dr[(oa_full + a) * n_ri + active_occ_b[l]];
          const auto v_vo_pair =
              eval_uhf_v_from_dressed(vir_a_full, active_occ_b, n_mo, n_aux, tile_v, gem_obs, fg_vo,
                                      fit_obs_a_rot, raw_obs_b_rot, vtile_arena, corr_work);
          std::copy_n(v_vo_pair.data(), va * ob, v_vo_ab.data() + pid * va * ob);

          std::vector<double> fg_ov(oa * vb, 0.0);
          for (std::size_t k = 0; k < oa; ++k)
            for (std::size_t b = 0; b < vb; ++b)
              fg_ov[k * vb + b] = fg_dr[active_occ_a[k] * n_ri + (ob_full + b)];
          const auto v_ov_pair =
              eval_uhf_v_from_dressed(active_occ_a, vir_b_full, n_mo, n_aux, tile_v, gem_obs, fg_ov,
                                      fit_obs_a_rot, raw_obs_b_rot, vtile_arena, corr_work);
          std::copy_n(v_ov_pair.data(), oa * vb, v_ov_ab.data() + pid * oa * vb);
        }
        if (run_offdiag_fx) {
          gem_ab_obs[pid].assign(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q)
              gem_ab_obs[pid][p * n_mo + q] = f_dr[p * n_ri + q];
          gem_ab_oc[pid].assign(oa_full * n_cabs, 0.0);
          for (std::size_t m = 0; m < oa_full; ++m)
            for (std::size_t x = 0; x < n_cabs; ++x)
              gem_ab_oc[pid][m * n_cabs + x] = f_dr[m * n_ri + n_mo + x];
          gem_ab_co[pid].assign(n_cabs * ob_full, 0.0);
          for (std::size_t x = 0; x < n_cabs; ++x)
            for (std::size_t m = 0; m < ob_full; ++m)
              gem_ab_co[pid][x * ob_full + m] = f_dr[(n_mo + x) * n_ri + m];
          const auto ff_raw_ri = f12::detail::build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, fit_i, fit_j, rfs_i, rfs_j, state.metric_f12_squared,
              plan);
          ff_ab_dr[pid] = f12::detail::dress_opp_spin_ri(n_ri, ff_raw_ri, cross_rot, plan);
        }

        std::fill(sel_i.begin(), sel_i.end(), 0.0);
        std::fill(sel_j.begin(), sel_j.end(), 0.0);
        sel_i[ifull] = 1.0;
        sel_j[jfull] = 1.0;
        opp_aot::mp2_f12_opp_spin_Inputs oin{};
        oin.cross_overlap = cross_rot.data();
        oin.exchange_alpha = exch_a_rot.data();
        oin.exchange_beta = exch_b_rot.data();
        oin.fit_i_alpha = fit_i.data();
        oin.fit_j_beta = fit_j.data();
        oin.fock_alpha = fock_a_rot.data();
        oin.fock_beta = fock_b_rot.data();
        oin.metric_double_commutator = state.metric_double_commutator.data();
        oin.metric_geminal = state.metric_f12.data();
        oin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
        oin.metric_squared_geminal = state.metric_f12_squared.data();
        oin.raw_coulomb_j_beta = rc_j.data();
        oin.raw_double_commutator_i_alpha = rcm_i.data();
        oin.raw_double_commutator_j_beta = rcm_j.data();
        oin.raw_geminal_coulomb_i_alpha = rfg_i.data();
        oin.raw_geminal_coulomb_j_beta = rfg_j.data();
        oin.raw_geminal_i_alpha = rf_i.data();
        oin.raw_geminal_j_beta = rf_j.data();
        oin.raw_squared_geminal_i_alpha = rfs_i.data();
        oin.raw_squared_geminal_j_beta = rfs_j.data();
        oin.select_i = sel_i.data();
        oin.select_j = sel_j.data();
        const auto oout = opp_aot::run_mp2_f12_opp_spin_cpu(oa_full, ob_full, n_mo, n_ri, n_aux,
                                                            oin, opp_arena.data(), opp_arena.size(),
                                                            &f12::detail::dispatch_uccsd_pair_gemm);
        corr_work +=
            opp_aot::mp2_f12_opp_spin_contraction_work(oa_full, ob_full, n_mo, n_ri, n_aux);
        double e_c_diag = 0.0;
        for (std::size_t a = 0; a < va; ++a) {
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = (pid * va + a) * vb + b;
            const double gv = g_loc_ab[idx];
            const double cv = c_ab[idx];
            const double gap = eps_va[a] + eps_vb[b] - eps_oa_diag[i] - eps_ob_diag[j];
            e_c_diag -= ((gv + cv) * (gv + cv) - gv * gv) / gap;
          }
        }
        const double eu = oout.pair_energy[0] - e_c_diag;
        e_unc_ab[pid] = eu;
        e_f12_uncoupled += wp * eu;
        e_f12_occ_a[i] += 0.5 * wp * eu;
        e_f12_occ_b[j] += 0.5 * wp * eu;
      }
    }
  }

  // 5c. Off-diagonal occupied Fock-X coupling (exact rotation invariance in UHF 3C(FIX), #3621
  // §2c).
  auto build_w_ab_ket = [&](std::size_t ifull, std::size_t jfull) {
    // w(i, j)[p, q] = 3/8 delta_{p,ifull} delta_{q,jfull} + 1/8 S_ab[p, jfull] S_ab[ifull, q].
    std::vector<double> w(n_ri * n_ri, 0.0);
    w[ifull * n_ri + jfull] += 0.375;
    for (std::size_t p = 0; p < n_ri; ++p) {
      const double spj = 0.125 * cross_rot[p * n_ri + jfull];
      for (std::size_t q = 0; q < n_ri; ++q) {
        w[p * n_ri + q] += spj * cross_rot[ifull * n_ri + q];
      }
    }
    return w;
  };
  auto dot_mat = [](const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) s += a[k] * b[k];
    return s;
  };
  double e_f12_fx_offdiag = 0.0;
  if (run_offdiag_fx) {
    // Helper: orient same-spin geminal blocks (p, q) -> stored pair (min(p,q), max(p,q)).
    auto orient_ss_gem = [&](bool is_alpha, std::size_t p, std::size_t q,
                             std::vector<double>& out_obs, std::vector<double>& out_oc,
                             std::vector<double>& out_co) {
      const std::size_t o = is_alpha ? oa : ob;
      const std::size_t o_full = is_alpha ? oa_full : ob_full;
      const auto& g_obs = is_alpha ? gem_aa_obs : gem_bb_obs;
      const auto& g_oc = is_alpha ? gem_aa_oc : gem_bb_oc;
      const auto& g_co = is_alpha ? gem_aa_co : gem_bb_co;
      if (p < q) {
        const std::size_t pid = p * o + q;
        out_obs = g_obs[pid];
        out_oc = g_oc[pid];
        out_co = g_co[pid];
      } else {
        const std::size_t pid = q * o + p;
        out_obs.assign(n_mo * n_mo, 0.0);
        for (std::size_t r = 0; r < n_mo; ++r)
          for (std::size_t s = 0; s < n_mo; ++s) out_obs[r * n_mo + s] = g_obs[pid][s * n_mo + r];
        out_oc.assign(o_full * n_cabs, 0.0);
        out_co.assign(n_cabs * o_full, 0.0);
        for (std::size_t m = 0; m < o_full; ++m)
          for (std::size_t x = 0; x < n_cabs; ++x) {
            out_oc[m * n_cabs + x] = g_co[pid][x * o_full + m];
            out_co[x * o_full + m] = g_oc[pid][m * n_cabs + x];
          }
      }
    };
    auto eval_ss_offdiag_fx = [&](bool is_alpha) {
      const std::size_t o = is_alpha ? oa : ob;
      const std::size_t o_full = is_alpha ? oa_full : ob_full;
      if (o < 3) return;
      const auto& act_occ = is_alpha ? active_occ_a : active_occ_b;
      const auto& foo = is_alpha ? g.foo_a : g.foo_b;
      const auto& wp = is_alpha ? w_pair_aa : w_pair_bb;
      const auto& f2_cache = is_alpha ? f2_aa_occ : f2_bb_occ;
      auto& e_f12_occ = is_alpha ? e_f12_occ_a : e_f12_occ_b;
      std::vector<double> gk_obs, gk_oc, gk_co, gi_obs, gi_oc, gi_co;
      for (std::size_t i = 0; i < o; ++i) {
        const std::size_t ifull = act_occ[i];
        for (std::size_t k = i + 1; k < o; ++k) {
          const std::size_t kfull = act_occ[k];
          const double f_ik = foo[i * o + k];
          if (f_ik == 0.0) continue;
          for (std::size_t j = 0; j < o; ++j) {
            if (j == i || j == k) continue;
            const std::size_t jfull = act_occ[j];
            const std::size_t pid_ij = std::min(i, j) * o + std::max(i, j);
            const std::size_t pid_kj = std::min(k, j) * o + std::max(k, j);
            const double w_ij = wp[pid_ij], w_kj = wp[pid_kj];
            if (w_ij == 0.0 || w_kj == 0.0) continue;
            orient_ss_gem(is_alpha, k, j, gk_obs, gk_oc, gk_co);
            orient_ss_gem(is_alpha, i, j, gi_obs, gi_oc, gi_co);
            const double f2_kj_ij = (k < j) ? f2_cache[pid_kj][ifull * o_full + jfull]
                                            : f2_cache[pid_kj][jfull * o_full + ifull];
            const double f2_ij_kj = (i < j) ? f2_cache[pid_ij][kfull * o_full + jfull]
                                            : f2_cache[pid_ij][jfull * o_full + kfull];
            const double f2_kj_ji = (k < j) ? f2_cache[pid_kj][jfull * o_full + ifull]
                                            : f2_cache[pid_kj][ifull * o_full + jfull];
            const double f2_ij_jk = (i < j) ? f2_cache[pid_ij][jfull * o_full + kfull]
                                            : f2_cache[pid_ij][kfull * o_full + jfull];
            const double f2_dir = 0.5 * (f2_kj_ij + f2_ij_kj);
            const double f2_exch = 0.5 * (f2_kj_ji + f2_ij_jk);
            ulf12_aot::uhf_f12_offdiag_fx_ss_Inputs fxin{};
            fxin.f2_dir = &f2_dir;
            fxin.f2_exch = &f2_exch;
            fxin.f_ik = &f_ik;
            fxin.gem_ij_co = gi_co.data();
            fxin.gem_ij_obs = gi_obs.data();
            fxin.gem_ij_oc = gi_oc.data();
            fxin.gem_kj_co = gk_co.data();
            fxin.gem_kj_obs = gk_obs.data();
            fxin.gem_kj_oc = gk_oc.data();
            fxin.w_ij = &w_ij;
            fxin.w_kj = &w_kj;
            const auto fxout = ulf12_aot::run_uhf_f12_offdiag_fx_ss_cpu(
                n_mo, o_full, 1, n_cabs, 1, 1, fxin, ulf12_arena.data(), ulf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            corr_work +=
                ulf12_aot::uhf_f12_offdiag_fx_ss_contraction_work(n_mo, o_full, 1, n_cabs, 1, 1);
            const double e_fx = fxout.energy[0];
            e_f12_fx_offdiag += e_fx;
            e_f12_occ[i] += 0.25 * e_fx;
            e_f12_occ[k] += 0.25 * e_fx;
            e_f12_occ[j] += 0.50 * e_fx;
          }
        }
      }
    };
    if (loc_a) eval_ss_offdiag_fx(true);
    if (loc_b) eval_ss_offdiag_fx(false);

    // Opposite-spin alpha off-diagonal (i < k in alpha, fixed j in beta).
    if (loc_a && oa >= 2 && ob >= 1) {
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t k = i + 1; k < oa; ++k) {
          const double f_ik = g.foo_a[i * oa + k];
          if (f_ik == 0.0) continue;
          for (std::size_t j = 0; j < ob; ++j) {
            const std::size_t pid1 = k * ob + j, pid2 = i * ob + j;
            const double w1 = w_pair_ab[pid1], w2 = w_pair_ab[pid2];
            if (w1 == 0.0 || w2 == 0.0) continue;
            const auto w_kj = build_w_ab_ket(active_occ_a[k], active_occ_b[j]);
            const auto w_ij = build_w_ab_ket(active_occ_a[i], active_occ_b[j]);
            const double f2_ab =
                0.5 * (dot_mat(w_kj, ff_ab_dr[pid2]) + dot_mat(w_ij, ff_ab_dr[pid1]));
            ulf12_aot::uhf_f12_offdiag_fx_ab_Inputs fxin{};
            fxin.f2_ab = &f2_ab;
            fxin.f_off = &f_ik;
            fxin.gem_1_co = gem_ab_co[pid1].data();
            fxin.gem_1_obs = gem_ab_obs[pid1].data();
            fxin.gem_1_oc = gem_ab_oc[pid1].data();
            fxin.gem_2_co = gem_ab_co[pid2].data();
            fxin.gem_2_obs = gem_ab_obs[pid2].data();
            fxin.gem_2_oc = gem_ab_oc[pid2].data();
            fxin.w_1 = &w1;
            fxin.w_2 = &w2;
            const auto fxout = ulf12_aot::run_uhf_f12_offdiag_fx_ab_cpu(
                n_mo, oa_full, ob_full, n_cabs, 1, 1, fxin, ulf12_arena.data(), ulf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            corr_work += ulf12_aot::uhf_f12_offdiag_fx_ab_contraction_work(n_mo, oa_full, ob_full,
                                                                           n_cabs, 1, 1);
            const double e_fx = fxout.energy[0];
            e_f12_fx_offdiag += e_fx;
            e_f12_occ_a[i] += 0.25 * e_fx;
            e_f12_occ_a[k] += 0.25 * e_fx;
            e_f12_occ_b[j] += 0.50 * e_fx;
          }
        }
      }
    }
    // Opposite-spin beta off-diagonal (j < l in beta, fixed i in alpha).
    if (loc_b && oa >= 1 && ob >= 2) {
      for (std::size_t j = 0; j < ob; ++j) {
        for (std::size_t l = j + 1; l < ob; ++l) {
          const double f_jl = g.foo_b[j * ob + l];
          if (f_jl == 0.0) continue;
          for (std::size_t i = 0; i < oa; ++i) {
            const std::size_t pid1 = i * ob + l, pid2 = i * ob + j;
            const double w1 = w_pair_ab[pid1], w2 = w_pair_ab[pid2];
            if (w1 == 0.0 || w2 == 0.0) continue;
            const auto w_il = build_w_ab_ket(active_occ_a[i], active_occ_b[l]);
            const auto w_ij = build_w_ab_ket(active_occ_a[i], active_occ_b[j]);
            const double f2_ab =
                0.5 * (dot_mat(w_il, ff_ab_dr[pid2]) + dot_mat(w_ij, ff_ab_dr[pid1]));
            ulf12_aot::uhf_f12_offdiag_fx_ab_Inputs fxin{};
            fxin.f2_ab = &f2_ab;
            fxin.f_off = &f_jl;
            fxin.gem_1_co = gem_ab_co[pid1].data();
            fxin.gem_1_obs = gem_ab_obs[pid1].data();
            fxin.gem_1_oc = gem_ab_oc[pid1].data();
            fxin.gem_2_co = gem_ab_co[pid2].data();
            fxin.gem_2_obs = gem_ab_obs[pid2].data();
            fxin.gem_2_oc = gem_ab_oc[pid2].data();
            fxin.w_1 = &w1;
            fxin.w_2 = &w2;
            const auto fxout = ulf12_aot::run_uhf_f12_offdiag_fx_ab_cpu(
                n_mo, oa_full, ob_full, n_cabs, 1, 1, fxin, ulf12_arena.data(), ulf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            corr_work += ulf12_aot::uhf_f12_offdiag_fx_ab_contraction_work(n_mo, oa_full, ob_full,
                                                                           n_cabs, 1, 1);
            const double e_fx = fxout.energy[0];
            e_f12_fx_offdiag += e_fx;
            e_f12_occ_b[j] += 0.25 * e_fx;
            e_f12_occ_b[l] += 0.25 * e_fx;
            e_f12_occ_a[i] += 0.50 * e_fx;
          }
        }
      }
    }
  }

  // 6. Coupled localized low-order UMP2 & MP2-F12 (supports PAO + independent MP2-PNO).
  std::vector<double> tmp_proj;
  auto project_tensor_pairs =
      [&](const std::vector<double>& src_aa, const std::vector<double>& src_bb,
          const std::vector<double>& src_ab, const std::vector<std::vector<double>>& p_aa,
          const std::vector<std::vector<double>>& p_bb,
          const std::vector<std::vector<double>>& p_ab_a,
          const std::vector<std::vector<double>>& p_ab_b, std::vector<double>& dst_aa,
          std::vector<double>& dst_bb, std::vector<double>& dst_ab) {
        dst_aa.assign(oa * oa * va * va, 0.0);
        dst_bb.assign(ob * ob * vb * vb, 0.0);
        dst_ab.assign(oa * ob * va * vb, 0.0);
        const bool has_p_aa = !p_aa.empty();
        const bool has_p_bb = !p_bb.empty();
        const bool has_p_ab = !p_ab_a.empty();
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < oa; ++j) {
            if (i == j) continue;
            const std::size_t pid = i * oa + j;
            const double* pm = has_p_aa ? p_aa[pid].data() : nullptr;
            apply_pair_proj_vv(va, va, pm, pm, src_aa.data() + pid * va * va,
                               dst_aa.data() + pid * va * va, w_pair_aa[pid], tmp_proj, plan);
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (i == j) continue;
            const std::size_t pid = i * ob + j;
            const double* pm = has_p_bb ? p_bb[pid].data() : nullptr;
            apply_pair_proj_vv(vb, vb, pm, pm, src_bb.data() + pid * vb * vb,
                               dst_bb.data() + pid * vb * vb, w_pair_bb[pid], tmp_proj, plan);
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            const std::size_t pid = i * ob + j;
            const double* pma = has_p_ab ? p_ab_a[pid].data() : nullptr;
            const double* pmb = has_p_ab ? p_ab_b[pid].data() : nullptr;
            apply_pair_proj_vv(va, vb, pma, pmb, src_ab.data() + pid * va * vb,
                               dst_ab.data() + pid * va * vb, w_pair_ab[pid], tmp_proj, plan);
          }
      };

  // Seed PAO-projected UMP2 amplitudes (used to build PNO pair densities when MP2-PNO or CC-PNO is
  // enabled, and equals final ordinary UMP2 when MP2-PNO is off).
  std::vector<double> s_pao_ord_aa, s_pao_ord_bb, s_pao_ord_ab;
  project_tensor_pairs(g_loc_aa, g_loc_bb, g_loc_ab, f_pao_aa, f_pao_bb, f_pao_ab_a, f_pao_ab_b,
                       s_pao_ord_aa, s_pao_ord_bb, s_pao_ord_ab);
  const auto t2_seed_aa = solve_ump2_linear_system(oa, oa, va, va, g.foo_a, g.foo_a, eps_va, eps_va,
                                                   s_pao_ord_aa, true, true);
  const auto t2_seed_bb = solve_ump2_linear_system(ob, ob, vb, vb, g.foo_b, g.foo_b, eps_vb, eps_vb,
                                                   s_pao_ord_bb, true, true);
  const auto t2_seed_ab = solve_ump2_linear_system(oa, ob, va, vb, g.foo_a, g.foo_b, eps_va, eps_vb,
                                                   s_pao_ord_ab, true, false);

  // Build pair densities D_aa [oa*oa][va,va], D_bb [ob*ob][vb,vb], D_ab_a [oa*ob][va,va],
  // D_ab_b [oa*ob][vb,vb] from seed UMP2 amplitudes via compiler AOT when MP2-PNO or CC-PNO
  // enabled.
  const bool need_pno_densities = options.enable_mp2_pno || options.enable_pno_filter;
  std::vector<double> uhf_pno_arena;
  if (need_pno_densities && va > 0 && vb > 0) {
    uhf_pno_arena.assign(
        std::max(uhf_pno_aot::smooth_uhf_ab_pair_densities_arena_elements(va, vb),
                 compute_forces
                     ? uhf_pno_aot::smooth_uhf_ab_pair_densities_vjp_arena_elements(va, vb)
                     : std::size_t{0}),
        0.0);
  }
  std::vector<std::vector<double>> d_pair_aa(need_pno_densities ? oa * oa : 0);
  std::vector<std::vector<double>> d_pair_bb(need_pno_densities ? ob * ob : 0);
  std::vector<std::vector<double>> d_pair_ab_a(need_pno_densities ? oa * ob : 0);
  std::vector<std::vector<double>> d_pair_ab_b(need_pno_densities ? oa * ob : 0);
  if (need_pno_densities) {
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j) {
        if (i == j || va == 0) continue;
        const std::size_t pid = i * oa + j;
        d_pair_aa[pid].assign(va * va, 0.0);
        const double* tij = t2_seed_aa.data() + pid * va * va;
        tensor::cpu_gemm('N', 'T', va, va, va, tij, tij, d_pair_aa[pid].data(), 1.0, 0.0, plan);
      }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        if (i == j || vb == 0) continue;
        const std::size_t pid = i * ob + j;
        d_pair_bb[pid].assign(vb * vb, 0.0);
        const double* tij = t2_seed_bb.data() + pid * vb * vb;
        tensor::cpu_gemm('N', 'T', vb, vb, vb, tij, tij, d_pair_bb[pid].data(), 1.0, 0.0, plan);
      }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        if (va == 0 || vb == 0) continue;
        const std::size_t pid = i * ob + j;
        uhf_pno_aot::smooth_uhf_ab_pair_densities_Inputs din{};
        din.t_ab = t2_seed_ab.data() + pid * va * vb;
        const auto dout = uhf_pno_aot::run_smooth_uhf_ab_pair_densities_cpu(
            va, vb, din, uhf_pno_arena.data(), uhf_pno_arena.size(), &detail::dispatch_smooth_gemm);
        corr_work += uhf_pno_aot::smooth_uhf_ab_pair_densities_contraction_work(va, vb);
        d_pair_ab_a[pid].assign(dout.d_a, dout.d_a + va * va);
        d_pair_ab_b[pid].assign(dout.d_b, dout.d_b + vb * vb);
      }
  }

  // Independent MP2-PNO spectral filter (when enable_mp2_pno).
  std::vector<SpectralFilterPair> mp2_pno_aa, mp2_pno_bb, mp2_pno_ab_a, mp2_pno_ab_b;
  std::vector<std::vector<double>> w_mp2_aa, w_mp2_bb, w_mp2_ab_a, w_mp2_ab_b;
  double mp2_pno_rank_sum = 0.0;
  std::size_t mp2_pno_rank_cnt = 0;
  auto compose_pair_proj = [&](const std::vector<double>& p1, const std::vector<double>& p2,
                               std::size_t v) {
    if (p1.empty()) return p2;
    if (p2.empty()) return p1;
    std::vector<double> out(v * v, 0.0);
    tensor::cpu_gemm('N', 'N', v, v, v, p1.data(), p2.data(), out.data(), 1.0, 0.0, plan);
    // Symmetrize product 0.5*(P1 P2 + P2 P1) so virtual projector stays symmetric.
    std::vector<double> sym(v * v, 0.0);
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b) sym[a * v + b] = 0.5 * (out[a * v + b] + out[b * v + a]);
    return sym;
  };
  if (options.enable_mp2_pno) {
    mp2_pno_aa.resize(oa * oa);
    w_mp2_aa.resize(oa * oa);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j) {
        if (i == j || va == 0) continue;
        const std::size_t pid = i * oa + j;
        mp2_pno_aa[pid] =
            build_spectral_filter(d_pair_aa[pid], va, options.mp2_n_lo, options.mp2_n_hi, plan);
        mp2_pno_rank_sum += mp2_pno_aa[pid].eff_rank;
        ++mp2_pno_rank_cnt;
        w_mp2_aa[pid] = options.enable_pao_domain
                            ? compose_pair_proj(f_pao_aa[pid], mp2_pno_aa[pid].w, va)
                            : mp2_pno_aa[pid].w;
      }
    mp2_pno_bb.resize(ob * ob);
    w_mp2_bb.resize(ob * ob);
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        if (i == j || vb == 0) continue;
        const std::size_t pid = i * ob + j;
        mp2_pno_bb[pid] =
            build_spectral_filter(d_pair_bb[pid], vb, options.mp2_n_lo, options.mp2_n_hi, plan);
        mp2_pno_rank_sum += mp2_pno_bb[pid].eff_rank;
        ++mp2_pno_rank_cnt;
        w_mp2_bb[pid] = options.enable_pao_domain
                            ? compose_pair_proj(f_pao_bb[pid], mp2_pno_bb[pid].w, vb)
                            : mp2_pno_bb[pid].w;
      }
    mp2_pno_ab_a.resize(oa * ob);
    mp2_pno_ab_b.resize(oa * ob);
    w_mp2_ab_a.resize(oa * ob);
    w_mp2_ab_b.resize(oa * ob);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        if (va == 0 || vb == 0) continue;
        const std::size_t pid = i * ob + j;
        mp2_pno_ab_a[pid] =
            build_spectral_filter(d_pair_ab_a[pid], va, options.mp2_n_lo, options.mp2_n_hi, plan);
        mp2_pno_ab_b[pid] =
            build_spectral_filter(d_pair_ab_b[pid], vb, options.mp2_n_lo, options.mp2_n_hi, plan);
        mp2_pno_rank_sum += 0.5 * (mp2_pno_ab_a[pid].eff_rank + mp2_pno_ab_b[pid].eff_rank);
        ++mp2_pno_rank_cnt;
        w_mp2_ab_a[pid] = options.enable_pao_domain
                              ? compose_pair_proj(f_pao_ab_a[pid], mp2_pno_ab_a[pid].w, va)
                              : mp2_pno_ab_a[pid].w;
        w_mp2_ab_b[pid] = options.enable_pao_domain
                              ? compose_pair_proj(f_pao_ab_b[pid], mp2_pno_ab_b[pid].w, vb)
                              : mp2_pno_ab_b[pid].w;
      }
  } else if (options.enable_pao_domain) {
    w_mp2_aa = f_pao_aa;
    w_mp2_bb = f_pao_bb;
    w_mp2_ab_a = f_pao_ab_a;
    w_mp2_ab_b = f_pao_ab_b;
  }

  // Final low-order ordinary UMP2 and C-coupled MP2-F12 amplitudes & energies.
  std::vector<double> s_ord_aa, s_ord_bb, s_ord_ab;
  std::vector<double> t2_mp2_ord_aa, t2_mp2_ord_bb, t2_mp2_ord_ab;
  if (options.enable_mp2_pno) {
    project_tensor_pairs(g_loc_aa, g_loc_bb, g_loc_ab, w_mp2_aa, w_mp2_bb, w_mp2_ab_a, w_mp2_ab_b,
                         s_ord_aa, s_ord_bb, s_ord_ab);
    t2_mp2_ord_aa = solve_ump2_linear_system(oa, oa, va, va, g.foo_a, g.foo_a, eps_va, eps_va,
                                             s_ord_aa, true, true);
    t2_mp2_ord_bb = solve_ump2_linear_system(ob, ob, vb, vb, g.foo_b, g.foo_b, eps_vb, eps_vb,
                                             s_ord_bb, true, true);
    t2_mp2_ord_ab = solve_ump2_linear_system(oa, ob, va, vb, g.foo_a, g.foo_b, eps_va, eps_vb,
                                             s_ord_ab, true, false);
  } else {
    s_ord_aa = s_pao_ord_aa;
    s_ord_bb = s_pao_ord_bb;
    s_ord_ab = s_pao_ord_ab;
    t2_mp2_ord_aa = t2_seed_aa;
    t2_mp2_ord_bb = t2_seed_bb;
    t2_mp2_ord_ab = t2_seed_ab;
  }

  double e_mp2_ord = 0.0;
  std::vector<double> e_mp2_occ_a(oa, 0.0), e_mp2_occ_b(ob, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j) {
      double eij = 0.0;
      const std::size_t off = (i * oa + j) * va * va;
      for (std::size_t ab = 0; ab < va * va; ++ab)
        eij += s_ord_aa[off + ab] * t2_mp2_ord_aa[off + ab];
      e_mp2_ord += 0.25 * eij;
      e_mp2_occ_a[i] += 0.25 * eij;
    }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j) {
      double eij = 0.0;
      const std::size_t off = (i * ob + j) * vb * vb;
      for (std::size_t ab = 0; ab < vb * vb; ++ab)
        eij += s_ord_bb[off + ab] * t2_mp2_ord_bb[off + ab];
      e_mp2_ord += 0.25 * eij;
      e_mp2_occ_b[i] += 0.25 * eij;
    }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j) {
      double eij = 0.0;
      const std::size_t off = (i * ob + j) * va * vb;
      for (std::size_t ab = 0; ab < va * vb; ++ab)
        eij += s_ord_ab[off + ab] * t2_mp2_ord_ab[off + ab];
      e_mp2_ord += eij;
      e_mp2_occ_a[i] += 0.5 * eij;
      e_mp2_occ_b[j] += 0.5 * eij;
    }

  std::vector<double> c_mp2_eff_aa, c_mp2_eff_bb, c_mp2_eff_ab;
  std::vector<double> s_f12_aa, s_f12_bb, s_f12_ab;
  std::vector<double> t2_mp2_f12_aa, t2_mp2_f12_bb, t2_mp2_f12_ab;
  double e_c_coupled = 0.0;
  if (f12_active) {
    s_f12_aa = s_ord_aa;
    s_f12_bb = s_ord_bb;
    s_f12_ab = s_ord_ab;
    project_tensor_pairs(c_aa, c_bb, c_ab, w_mp2_aa, w_mp2_bb, w_mp2_ab_a, w_mp2_ab_b, c_mp2_eff_aa,
                         c_mp2_eff_bb, c_mp2_eff_ab);
    for (std::size_t k = 0; k < s_f12_aa.size(); ++k) s_f12_aa[k] += c_mp2_eff_aa[k];
    for (std::size_t k = 0; k < s_f12_bb.size(); ++k) s_f12_bb[k] += c_mp2_eff_bb[k];
    for (std::size_t k = 0; k < s_f12_ab.size(); ++k) s_f12_ab[k] += c_mp2_eff_ab[k];
    t2_mp2_f12_aa = solve_ump2_linear_system(oa, oa, va, va, g.foo_a, g.foo_a, eps_va, eps_va,
                                             s_f12_aa, true, true);
    t2_mp2_f12_bb = solve_ump2_linear_system(ob, ob, vb, vb, g.foo_b, g.foo_b, eps_vb, eps_vb,
                                             s_f12_bb, true, true);
    t2_mp2_f12_ab = solve_ump2_linear_system(oa, ob, va, vb, g.foo_a, g.foo_b, eps_va, eps_vb,
                                             s_f12_ab, true, false);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j) {
        double eij = 0.0;
        const std::size_t off = (i * oa + j) * va * va;
        for (std::size_t ab = 0; ab < va * va; ++ab)
          eij += s_f12_aa[off + ab] * t2_mp2_f12_aa[off + ab] -
                 s_ord_aa[off + ab] * t2_mp2_ord_aa[off + ab];
        e_c_coupled += 0.25 * eij;
        e_f12_occ_a[i] += 0.25 * eij;
      }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        double eij = 0.0;
        const std::size_t off = (i * ob + j) * vb * vb;
        for (std::size_t ab = 0; ab < vb * vb; ++ab)
          eij += s_f12_bb[off + ab] * t2_mp2_f12_bb[off + ab] -
                 s_ord_bb[off + ab] * t2_mp2_ord_bb[off + ab];
        e_c_coupled += 0.25 * eij;
        e_f12_occ_b[i] += 0.25 * eij;
      }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        double eij = 0.0;
        const std::size_t off = (i * ob + j) * va * vb;
        for (std::size_t ab = 0; ab < va * vb; ++ab)
          eij += s_f12_ab[off + ab] * t2_mp2_f12_ab[off + ab] -
                 s_ord_ab[off + ab] * t2_mp2_ord_ab[off + ab];
        e_c_coupled += eij;
        e_f12_occ_a[i] += 0.5 * eij;
        e_f12_occ_b[j] += 0.5 * eij;
      }
  } else {
    c_mp2_eff_aa.assign(oa * oa * va * va, 0.0);
    c_mp2_eff_bb.assign(ob * ob * vb * vb, 0.0);
    c_mp2_eff_ab.assign(oa * ob * va * vb, 0.0);
  }
  const double e_mp2_f12_inc =
      f12_active ? (e_f12_uncoupled + e_f12_fx_offdiag + e_c_coupled) : 0.0;
  const double e_mp2_f12_tot = e_mp2_ord + e_mp2_f12_inc;
  const auto t_mp21 = Clock::now();

  // 7. CC-PNO virtual projectors, anchored singles projectors, and pair-local UCCSD-F12b blocks.
  const auto t_cc0 = Clock::now();
  const bool cc_vir_active = options.enable_pno_filter || options.enable_pao_domain;
  std::vector<SpectralFilterPair> cc_pno_aa, cc_pno_bb, cc_pno_ab_a, cc_pno_ab_b;
  std::vector<std::vector<double>> w_cc_aa, w_cc_bb, w_cc_ab_a, w_cc_ab_b;
  double cc_pno_rank_sum = 0.0;
  std::size_t cc_pno_rank_cnt = 0;
  if (options.enable_pno_filter) {
    cc_pno_aa.resize(oa * oa);
    w_cc_aa.resize(oa * oa);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j) {
        if (i == j || va == 0) continue;
        const std::size_t pid = i * oa + j;
        cc_pno_aa[pid] =
            build_spectral_filter(d_pair_aa[pid], va, options.pno_n_lo, options.pno_n_hi, plan);
        cc_pno_rank_sum += cc_pno_aa[pid].eff_rank;
        ++cc_pno_rank_cnt;
        w_cc_aa[pid] = options.enable_pao_domain
                           ? compose_pair_proj(f_pao_aa[pid], cc_pno_aa[pid].w, va)
                           : cc_pno_aa[pid].w;
      }
    cc_pno_bb.resize(ob * ob);
    w_cc_bb.resize(ob * ob);
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        if (i == j || vb == 0) continue;
        const std::size_t pid = i * ob + j;
        cc_pno_bb[pid] =
            build_spectral_filter(d_pair_bb[pid], vb, options.pno_n_lo, options.pno_n_hi, plan);
        cc_pno_rank_sum += cc_pno_bb[pid].eff_rank;
        ++cc_pno_rank_cnt;
        w_cc_bb[pid] = options.enable_pao_domain
                           ? compose_pair_proj(f_pao_bb[pid], cc_pno_bb[pid].w, vb)
                           : cc_pno_bb[pid].w;
      }
    cc_pno_ab_a.resize(oa * ob);
    cc_pno_ab_b.resize(oa * ob);
    w_cc_ab_a.resize(oa * ob);
    w_cc_ab_b.resize(oa * ob);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j) {
        if (va == 0 || vb == 0) continue;
        const std::size_t pid = i * ob + j;
        cc_pno_ab_a[pid] =
            build_spectral_filter(d_pair_ab_a[pid], va, options.pno_n_lo, options.pno_n_hi, plan);
        cc_pno_ab_b[pid] =
            build_spectral_filter(d_pair_ab_b[pid], vb, options.pno_n_lo, options.pno_n_hi, plan);
        cc_pno_rank_sum += 0.5 * (cc_pno_ab_a[pid].eff_rank + cc_pno_ab_b[pid].eff_rank);
        ++cc_pno_rank_cnt;
        w_cc_ab_a[pid] = options.enable_pao_domain
                             ? compose_pair_proj(f_pao_ab_a[pid], cc_pno_ab_a[pid].w, va)
                             : cc_pno_ab_a[pid].w;
        w_cc_ab_b[pid] = options.enable_pao_domain
                             ? compose_pair_proj(f_pao_ab_b[pid], cc_pno_ab_b[pid].w, vb)
                             : cc_pno_ab_b[pid].w;
      }
  } else if (options.enable_pao_domain) {
    w_cc_aa = f_pao_aa;
    w_cc_bb = f_pao_bb;
    w_cc_ab_a = f_pao_ab_a;
    w_cc_ab_b = f_pao_ab_b;
  }

  // Anchored singles projectors W_singles_a[i] and W_singles_b[j]: average of active pair
  // projectors touching orbital i (or I when !cc_vir_active && !enable_pair_screening).
  const bool use_singles_anchor = cc_vir_active || options.enable_pair_screening;
  std::vector<std::vector<double>> w_sing_a(use_singles_anchor ? oa : 0);
  std::vector<std::vector<double>> w_sing_b(use_singles_anchor ? ob : 0);
  std::vector<double> ident_va(va * va, 0.0), ident_vb(vb * vb, 0.0);
  for (std::size_t a = 0; a < va; ++a) ident_va[a * va + a] = 1.0;
  for (std::size_t b = 0; b < vb; ++b) ident_vb[b * vb + b] = 1.0;
  if (use_singles_anchor) {
    const std::size_t cnt_a = (oa > 1 ? (oa - 1) : 0) + ob;
    for (std::size_t i = 0; i < oa; ++i) {
      w_sing_a[i].assign(va * va, 0.0);
      if (cnt_a == 0 || va == 0) continue;
      const double inv_cnt = 1.0 / static_cast<double>(cnt_a);
      for (std::size_t k = 0; k < oa; ++k) {
        if (k == i) continue;
        const std::size_t pid = i * oa + k;
        const double wp = w_pair_aa[pid];
        const auto& pm = cc_vir_active ? w_cc_aa[pid] : ident_va;
        for (std::size_t q = 0; q < va * va; ++q) w_sing_a[i][q] += inv_cnt * wp * pm[q];
      }
      for (std::size_t j = 0; j < ob; ++j) {
        const std::size_t pid = i * ob + j;
        const double wp = w_pair_ab[pid];
        const auto& pm = cc_vir_active ? w_cc_ab_a[pid] : ident_va;
        for (std::size_t q = 0; q < va * va; ++q) w_sing_a[i][q] += inv_cnt * wp * pm[q];
      }
    }
    const std::size_t cnt_b = (ob > 1 ? (ob - 1) : 0) + oa;
    for (std::size_t j = 0; j < ob; ++j) {
      w_sing_b[j].assign(vb * vb, 0.0);
      if (cnt_b == 0 || vb == 0) continue;
      const double inv_cnt = 1.0 / static_cast<double>(cnt_b);
      for (std::size_t l = 0; l < ob; ++l) {
        if (l == j) continue;
        const std::size_t pid = j * ob + l;
        const double wp = w_pair_bb[pid];
        const auto& pm = cc_vir_active ? w_cc_bb[pid] : ident_vb;
        for (std::size_t q = 0; q < vb * vb; ++q) w_sing_b[j][q] += inv_cnt * wp * pm[q];
      }
      for (std::size_t i = 0; i < oa; ++i) {
        const std::size_t pid = i * ob + j;
        const double wp = w_pair_ab[pid];
        const auto& pm = cc_vir_active ? w_cc_ab_b[pid] : ident_vb;
        for (std::size_t q = 0; q < vb * vb; ++q) w_sing_b[j][q] += inv_cnt * wp * pm[q];
      }
    }
  }

  // Smooth pair/PNO-projected UCCSD-F12b blocks (v_eff, v_vo_eff, v_ov_eff) via compiler AOT
  // `uhf_f12_pair_project_{ss,ab}`. Note c_eff uses c_mp2_eff (already in R2_mp2_lin).
  std::vector<double> v_aa_eff(ccsd_f12_coupling ? oa * oa * va * va : 0, 0.0),
      v_bb_eff(ccsd_f12_coupling ? ob * ob * vb * vb : 0, 0.0),
      v_ab_eff(ccsd_f12_coupling ? oa * ob * va * vb : 0, 0.0);
  std::vector<double> v_vo_aa_eff(ccsd_f12_coupling ? oa * oa * va * oa : 0, 0.0);
  std::vector<double> v_vo_bb_eff(ccsd_f12_coupling ? ob * ob * vb * ob : 0, 0.0);
  std::vector<double> v_vo_ab_eff(ccsd_f12_coupling ? oa * ob * va * ob : 0, 0.0);
  std::vector<double> v_ov_ab_eff(ccsd_f12_coupling ? oa * ob * oa * vb : 0, 0.0);
  std::vector<double> c_zero_va(va * va, 0.0), c_zero_vb(vb * vb, 0.0), c_zero_ab(va * vb, 0.0);
  if (options.include_ccsd && ccsd_f12_coupling) {
    if (oa >= 2 && va >= 1) {
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t j = 0; j < oa; ++j) {
          if (i == j) continue;
          const std::size_t pid = i * oa + j;
          ulf12_aot::uhf_f12_pair_project_ss_Inputs pin{};
          pin.c_vv = c_zero_va.data();
          pin.p_vir = cc_vir_active ? w_cc_aa[pid].data() : ident_va.data();
          pin.v_vo = v_vo_aa.data() + pid * va * oa;
          pin.v_vv = v_aa.data() + pid * va * va;
          pin.w_pair = &w_pair_aa[pid];
          const auto pout = ulf12_aot::run_uhf_f12_pair_project_ss_cpu(
              n_mo, oa, 1, c_dim, va, 1, pin, ulf12_arena.data(), ulf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          corr_work +=
              ulf12_aot::uhf_f12_pair_project_ss_contraction_work(n_mo, oa, 1, c_dim, va, 1);
          std::copy_n(pout.v_vv_eff, va * va, v_aa_eff.data() + pid * va * va);
          std::copy_n(pout.v_vo_eff, va * oa, v_vo_aa_eff.data() + pid * va * oa);
        }
      }
    }
    if (ob >= 2 && vb >= 1) {
      for (std::size_t i = 0; i < ob; ++i) {
        for (std::size_t j = 0; j < ob; ++j) {
          if (i == j) continue;
          const std::size_t pid = i * ob + j;
          ulf12_aot::uhf_f12_pair_project_ss_Inputs pin{};
          pin.c_vv = c_zero_vb.data();
          pin.p_vir = cc_vir_active ? w_cc_bb[pid].data() : ident_vb.data();
          pin.v_vo = v_vo_bb.data() + pid * vb * ob;
          pin.v_vv = v_bb.data() + pid * vb * vb;
          pin.w_pair = &w_pair_bb[pid];
          const auto pout = ulf12_aot::run_uhf_f12_pair_project_ss_cpu(
              n_mo, ob, 1, c_dim, vb, 1, pin, ulf12_arena.data(), ulf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          corr_work +=
              ulf12_aot::uhf_f12_pair_project_ss_contraction_work(n_mo, ob, 1, c_dim, vb, 1);
          std::copy_n(pout.v_vv_eff, vb * vb, v_bb_eff.data() + pid * vb * vb);
          std::copy_n(pout.v_vo_eff, vb * ob, v_vo_bb_eff.data() + pid * vb * ob);
        }
      }
    }
    if (oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t j = 0; j < ob; ++j) {
          const std::size_t pid = i * ob + j;
          ulf12_aot::uhf_f12_pair_project_ab_Inputs pin{};
          pin.c_vv = c_zero_ab.data();
          pin.p_vir_a = cc_vir_active ? w_cc_ab_a[pid].data() : ident_va.data();
          pin.p_vir_b = cc_vir_active ? w_cc_ab_b[pid].data() : ident_vb.data();
          pin.v_ov = v_ov_ab.data() + pid * oa * vb;
          pin.v_vo = v_vo_ab.data() + pid * va * ob;
          pin.v_vv = v_ab.data() + pid * va * vb;
          pin.w_pair = &w_pair_ab[pid];
          const auto pout = ulf12_aot::run_uhf_f12_pair_project_ab_cpu(
              n_mo, oa, ob, c_dim, va, vb, pin, ulf12_arena.data(), ulf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          corr_work +=
              ulf12_aot::uhf_f12_pair_project_ab_contraction_work(n_mo, oa, ob, c_dim, va, vb);
          std::copy_n(pout.v_vv_eff, va * vb, v_ab_eff.data() + pid * va * vb);
          std::copy_n(pout.v_vo_eff, va * ob, v_vo_ab_eff.data() + pid * va * ob);
          std::copy_n(pout.v_ov_eff, oa * vb, v_ov_ab_eff.data() + pid * oa * vb);
        }
      }
    }
  }

  // 8. Local UCCSD-F12b solver (CPU AOT or CUDA UhfCcsdCudaEngine).
  const std::size_t s_t1a = oa * va, s_t1b = ob * vb;
  const std::size_t s_t2aa = oa * oa * va * va, s_t2ab = oa * ob * va * vb,
                    s_t2bb = ob * ob * vb * vb;
  const std::size_t n_amp = s_t1a + s_t1b + s_t2aa + s_t2ab + s_t2bb;
  const std::size_t aux_tile = std::max<std::size_t>(1, std::min<std::size_t>(n_aux, 32));
  const bool need_doubles_anchor = cc_vir_active || options.enable_pair_screening ||
                                   options.enable_local_fitting || options.enable_mp2_pno;
  const auto& s_cc_base_aa = ccsd_f12_coupling ? s_f12_aa : s_ord_aa;
  const auto& s_cc_base_bb = ccsd_f12_coupling ? s_f12_bb : s_ord_bb;
  const auto& s_cc_base_ab = ccsd_f12_coupling ? s_f12_ab : s_ord_ab;
  const auto& t2_cc_seed_aa = ccsd_f12_coupling ? t2_mp2_f12_aa : t2_mp2_ord_aa;
  const auto& t2_cc_seed_bb = ccsd_f12_coupling ? t2_mp2_f12_bb : t2_mp2_ord_bb;
  const auto& t2_cc_seed_ab = ccsd_f12_coupling ? t2_mp2_f12_ab : t2_mp2_ord_ab;
  const double e_mp2_cc_base = ccsd_f12_coupling ? (e_mp2_ord + e_c_coupled) : e_mp2_ord;

  std::size_t cuda_fwd_batches = 0, cuda_fwd_kernels = 0;
  std::size_t cuda_rev_batches = 0, cuda_rev_kernels = 0;
  std::size_t cuda_peak_device_bytes = 0;
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<f12::detail::UhfCcsdCudaEngine> cuda_engine;
  if (cuda_device_id >= 0 && options.include_ccsd && (oa > 0 || ob > 0)) {
    f12::detail::UccsdIntegralsView view{};
    view.oa = g.oa;
    view.ob = g.ob;
    view.va = g.va;
    view.vb = g.vb;
    view.n_aux = g.n_aux;
    view.foo_a = g.foo_a;
    view.fov_a = g.fov_a;
    view.fvv_a = g.fvv_a;
    view.foo_b = g.foo_b;
    view.fov_b = g.fov_b;
    view.fvv_b = g.fvv_b;
    view.goooo_aa = g.goooo_aa;
    view.goooo_bb = g.goooo_bb;
    view.goooo_ab = g.goooo_ab;
    view.gooov_aa = g.gooov_aa;
    view.gooov_bb = g.gooov_bb;
    view.gooov_ab = g.gooov_ab;
    view.gooov_ba = g.gooov_ba;
    view.goovv_aa = g.goovv_aa;
    view.goovv_bb = g.goovv_bb;
    view.goovv_ab = g.goovv_ab;
    view.govov_aa = g.govov_aa;
    view.govov_bb = g.govov_bb;
    view.govov_ab = g.govov_ab;
    view.govov_ba = g.govov_ba;
    view.ba_ov = g.ba_ov;
    view.ba_vv = g.ba_vv;
    view.bb_ov = g.bb_ov;
    view.bb_vv = g.bb_vv;
    const std::size_t uhf_eng_est_bytes = f12::detail::UhfCcsdCudaEngine::estimate_device_bytes(
        view, aux_tile, compute_forces, options.triples_model != SmoothTriplesModel::None);
    const bool uhf_cuda_fits = (options.device_memory_budget_bytes == 0) ||
                               (uhf_eng_est_bytes <= options.device_memory_budget_bytes);
    if (uhf_cuda_fits) {
      cuda_engine = std::make_unique<f12::detail::UhfCcsdCudaEngine>(cuda_device_id, view);
      cuda_peak_device_bytes = uhf_eng_est_bytes;
    }
  }
#else
  (void)cuda_device_id;
#endif

  std::vector<double> f12_ss_a_arena, f12_ss_b_arena, f12_ab_arena;
  if (options.include_ccsd && ccsd_f12_coupling) {
    if (oa > 0 && va > 0) {
      f12_ss_a_arena.assign(std::max({f12_ss_aot::ucc_f12_ss_res_arena_elements(oa, va),
                                      f12_ss_aot::ucc_f12_ss_res_vjp_arena_elements(oa, va),
                                      f12_ss_aot::ucc_f12_ss_ene_arena_elements(oa, va),
                                      f12_ss_aot::ucc_f12_ss_ene_vjp_arena_elements(oa, va)}),
                            0.0);
    }
    if (ob > 0 && vb > 0) {
      f12_ss_b_arena.assign(std::max({f12_ss_aot::ucc_f12_ss_res_arena_elements(ob, vb),
                                      f12_ss_aot::ucc_f12_ss_res_vjp_arena_elements(ob, vb),
                                      f12_ss_aot::ucc_f12_ss_ene_arena_elements(ob, vb),
                                      f12_ss_aot::ucc_f12_ss_ene_vjp_arena_elements(ob, vb)}),
                            0.0);
    }
    if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
      f12_ab_arena.assign(std::max({f12_ab_aot::ucc_f12_ab_res_arena_elements(oa, ob, va, vb),
                                    f12_ab_aot::ucc_f12_ab_res_vjp_arena_elements(oa, ob, va, vb),
                                    f12_ab_aot::ucc_f12_ab_ene_arena_elements(oa, ob, va, vb),
                                    f12_ab_aot::ucc_f12_ab_ene_vjp_arena_elements(oa, ob, va, vb)}),
                          0.0);
    }
  }

  // Evaluate local UCCSD-F12b residuals (with anchored singles + MP2-anchored doubles).
  auto eval_local_uccsd =
      [&](const std::vector<double>& t1a_in, const std::vector<double>& t1b_in,
          const std::vector<double>& t2aa_in, const std::vector<double>& t2ab_in,
          const std::vector<double>& t2bb_in, double& e_conv_out, std::vector<double>& r1a_out,
          std::vector<double>& r1b_out, std::vector<double>& r2aa_out,
          std::vector<double>& r2ab_out, std::vector<double>& r2bb_out,
          std::vector<double>* r1a_tot_save = nullptr, std::vector<double>* r1b_tot_save = nullptr,
          std::vector<double>* inc_aa_save = nullptr, std::vector<double>* inc_bb_save = nullptr,
          std::vector<double>* inc_ab_save = nullptr) {
        std::vector<double> r1a_tot, r1b_tot, r2aa_tot, r2ab_tot, r2bb_tot;
#if GENERATIVEQC_HAS_CUDA
        if (cuda_engine) {
          cuda_engine->eval_residuals(t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in, aux_tile,
                                      e_conv_out, r1a_tot, r1b_tot, r2aa_tot, r2ab_tot, r2bb_tot,
                                      corr_work);
          ++cuda_fwd_batches;
          cuda_fwd_kernels += 2;
        } else
#endif
        {
          f12::detail::eval_uccsd_residuals_aot(g, t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in,
                                                aux_tile, e_conv_out, r1a_tot, r1b_tot, r2aa_tot,
                                                r2ab_tot, r2bb_tot, corr_work);
        }
        // Replace bare g.goovv with pair-local s_ord in doubles residual so T1=0, T2=T2_seed is an
        // exact fixed point of the linear MP2 operator for arbitrary local-fit / PAO / MP2-PNO
        // settings.
        for (std::size_t k = 0; k < s_t2aa; ++k) r2aa_tot[k] += (s_ord_aa[k] - g.goovv_aa[k]);
        for (std::size_t k = 0; k < s_t2bb; ++k) r2bb_tot[k] += (s_ord_bb[k] - g.goovv_bb[k]);
        for (std::size_t k = 0; k < s_t2ab; ++k) r2ab_tot[k] += (s_ord_ab[k] - g.goovv_ab[k]);

        if (ccsd_f12_coupling) {
          if (oa > 0 && va > 0) {
            f12_ss_aot::ucc_f12_ss_res_Inputs fin{};
            fin.c_ss = c_mp2_eff_aa.data();
            fin.t1 = t1a_in.data();
            fin.v_ss = v_aa_eff.data();
            fin.v_vo_ss = v_vo_aa_eff.data();
            const auto fout = f12_ss_aot::run_ucc_f12_ss_res_cpu(oa, va, fin, f12_ss_a_arena.data(),
                                                                 f12_ss_a_arena.size(),
                                                                 &f12::detail::dispatch_uccsd_gemm);
            corr_work += f12_ss_aot::ucc_f12_ss_res_contraction_work(oa, va);
            for (std::size_t k = 0; k < s_t1a; ++k) r1a_tot[k] += fout.r1_f12[k];
            for (std::size_t k = 0; k < s_t2aa; ++k) r2aa_tot[k] += fout.r2_f12[k];
          }
          if (ob > 0 && vb > 0) {
            f12_ss_aot::ucc_f12_ss_res_Inputs fin{};
            fin.c_ss = c_mp2_eff_bb.data();
            fin.t1 = t1b_in.data();
            fin.v_ss = v_bb_eff.data();
            fin.v_vo_ss = v_vo_bb_eff.data();
            const auto fout = f12_ss_aot::run_ucc_f12_ss_res_cpu(ob, vb, fin, f12_ss_b_arena.data(),
                                                                 f12_ss_b_arena.size(),
                                                                 &f12::detail::dispatch_uccsd_gemm);
            corr_work += f12_ss_aot::ucc_f12_ss_res_contraction_work(ob, vb);
            for (std::size_t k = 0; k < s_t1b; ++k) r1b_tot[k] += fout.r1_f12[k];
            for (std::size_t k = 0; k < s_t2bb; ++k) r2bb_tot[k] += fout.r2_f12[k];
          }
          if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
            f12_ab_aot::ucc_f12_ab_res_Inputs fin{};
            fin.c_ab = c_mp2_eff_ab.data();
            fin.t1a = t1a_in.data();
            fin.t1b = t1b_in.data();
            fin.v_ab = v_ab_eff.data();
            fin.v_ov_ab = v_ov_ab_eff.data();
            fin.v_vo_ab = v_vo_ab_eff.data();
            const auto fout = f12_ab_aot::run_ucc_f12_ab_res_cpu(
                oa, ob, va, vb, fin, f12_ab_arena.data(), f12_ab_arena.size(),
                &f12::detail::dispatch_uccsd_gemm);
            corr_work += f12_ab_aot::ucc_f12_ab_res_contraction_work(oa, ob, va, vb);
            for (std::size_t k = 0; k < s_t1a; ++k) r1a_tot[k] += fout.r1a_f12[k];
            for (std::size_t k = 0; k < s_t1b; ++k) r1b_tot[k] += fout.r1b_f12[k];
            for (std::size_t k = 0; k < s_t2ab; ++k) r2ab_tot[k] += fout.r2ab_f12[k];
          }
        }

        // Dimensionally consistent anchored singles (#3621 §2b/§2c).
        if (!use_singles_anchor) {
          r1a_out = r1a_tot;
          r1b_out = r1b_tot;
        } else {
          r1a_out.assign(s_t1a, 0.0);
          for (std::size_t i = 0; i < oa && va > 0; ++i) {
            lf12_aot::pair_local_f12_anchored_singles_Inputs sin{};
            sin.kappa = &options.kappa;
            sin.p_vir = w_sing_a[i].data();
            sin.r1_tot_i = r1a_tot.data() + i * va;
            sin.t1_i = t1a_in.data() + i * va;
            const auto sout = lf12_aot::run_pair_local_f12_anchored_singles_cpu(
                n_aux, n_ri, n_mo, c_dim, 1, va, sin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            corr_work += lf12_aot::pair_local_f12_anchored_singles_contraction_work(
                n_aux, n_ri, n_mo, c_dim, 1, va);
            std::copy_n(sout.r1_loc, va, r1a_out.data() + i * va);
          }
          r1b_out.assign(s_t1b, 0.0);
          for (std::size_t j = 0; j < ob && vb > 0; ++j) {
            lf12_aot::pair_local_f12_anchored_singles_Inputs sin{};
            sin.kappa = &options.kappa;
            sin.p_vir = w_sing_b[j].data();
            sin.r1_tot_i = r1b_tot.data() + j * vb;
            sin.t1_i = t1b_in.data() + j * vb;
            const auto sout = lf12_aot::run_pair_local_f12_anchored_singles_cpu(
                n_aux, n_ri, n_mo, c_dim, 1, vb, sin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            corr_work += lf12_aot::pair_local_f12_anchored_singles_contraction_work(
                n_aux, n_ri, n_mo, c_dim, 1, vb);
            std::copy_n(sout.r1_loc, vb, r1b_out.data() + j * vb);
          }
        }
        if (r1a_tot_save != nullptr) *r1a_tot_save = std::move(r1a_tot);
        if (r1b_tot_save != nullptr) *r1b_tot_save = std::move(r1b_tot);

        // Smooth MP2-anchored local doubles residual:
        //   R2_loc[i,j] = R2_mp2_lin[i,j] + w_pair[i,j] * W_cc[i,j] (R2_tot - R2_mp2_lin)
        //   W_cc[i,j]^T.
        if (!need_doubles_anchor) {
          r2aa_out = std::move(r2aa_tot);
          r2bb_out = std::move(r2bb_tot);
          r2ab_out = std::move(r2ab_tot);
          return;
        }
        std::vector<double> r2_lin_aa, r2_lin_bb, r2_lin_ab;
        apply_ump2_linear_op(oa, oa, va, va, g.foo_a, g.foo_a, eps_va, eps_va, t2aa_in, r2_lin_aa);
        apply_ump2_linear_op(ob, ob, vb, vb, g.foo_b, g.foo_b, eps_vb, eps_vb, t2bb_in, r2_lin_bb);
        apply_ump2_linear_op(oa, ob, va, vb, g.foo_a, g.foo_b, eps_va, eps_vb, t2ab_in, r2_lin_ab);
        for (std::size_t k = 0; k < s_t2aa; ++k) r2_lin_aa[k] += s_cc_base_aa[k];
        for (std::size_t k = 0; k < s_t2bb; ++k) r2_lin_bb[k] += s_cc_base_bb[k];
        for (std::size_t k = 0; k < s_t2ab; ++k) r2_lin_ab[k] += s_cc_base_ab[k];
        for (std::size_t i = 0; i < oa; ++i)
          std::fill_n(r2_lin_aa.data() + (i * oa + i) * va * va, va * va, 0.0);
        for (std::size_t i = 0; i < ob; ++i)
          std::fill_n(r2_lin_bb.data() + (i * ob + i) * vb * vb, vb * vb, 0.0);

        std::vector<double> inc_aa(s_t2aa, 0.0), inc_bb(s_t2bb, 0.0), inc_ab(s_t2ab, 0.0);
        for (std::size_t k = 0; k < s_t2aa; ++k) inc_aa[k] = r2aa_tot[k] - r2_lin_aa[k];
        for (std::size_t k = 0; k < s_t2bb; ++k) inc_bb[k] = r2bb_tot[k] - r2_lin_bb[k];
        for (std::size_t k = 0; k < s_t2ab; ++k) inc_ab[k] = r2ab_tot[k] - r2_lin_ab[k];

        std::vector<double> proj_aa, proj_bb, proj_ab;
        project_tensor_pairs(inc_aa, inc_bb, inc_ab, w_cc_aa, w_cc_bb, w_cc_ab_a, w_cc_ab_b,
                             proj_aa, proj_bb, proj_ab);
        r2aa_out.assign(s_t2aa, 0.0);
        r2bb_out.assign(s_t2bb, 0.0);
        r2ab_out.assign(s_t2ab, 0.0);
        for (std::size_t k = 0; k < s_t2aa; ++k) r2aa_out[k] = r2_lin_aa[k] + proj_aa[k];
        for (std::size_t k = 0; k < s_t2bb; ++k) r2bb_out[k] = r2_lin_bb[k] + proj_bb[k];
        for (std::size_t k = 0; k < s_t2ab; ++k) r2ab_out[k] = r2_lin_ab[k] + proj_ab[k];
        if (inc_aa_save != nullptr) *inc_aa_save = std::move(inc_aa);
        if (inc_bb_save != nullptr) *inc_bb_save = std::move(inc_bb);
        if (inc_ab_save != nullptr) *inc_ab_save = std::move(inc_ab);
      };

  std::vector<double> t1a(s_t1a, 0.0), t1b(s_t1b, 0.0);
  std::vector<double> t2aa = t2_cc_seed_aa, t2ab = t2_cc_seed_ab, t2bb = t2_cc_seed_bb;
  std::size_t ccsd_iters = 0;
  double ccsd_res_norm = 0.0;
  double e_cc_conv = 0.0, e_c_cc = 0.0, e_v_cc = 0.0, e_s_cc = 0.0;
  double delta_cc_energy = 0.0;
  std::vector<double> r1a_tot_conv, r1b_tot_conv, inc_aa_conv, inc_bb_conv, inc_ab_conv;

  if (options.include_ccsd && n_amp > 0) {
    const double eff_amp_tol = std::min(options.amplitude_tolerance, 1.0e-11);
    const double eff_ene_tol = std::min(options.energy_tolerance, 1.0e-11);
    std::vector<std::vector<double>> diis_vecs, diis_errs;
    double prev_e = 0.0;
    bool converged = false;
    std::vector<double> r1a, r1b, r2aa, r2ab, r2bb;
    for (std::size_t iter = 0; iter < options.max_iterations; ++iter) {
      eval_local_uccsd(t1a, t1b, t2aa, t2ab, t2bb, e_cc_conv, r1a, r1b, r2aa, r2ab, r2bb);
      double max_r = 0.0;
      for (double v : r1a) max_r = std::max(max_r, std::abs(v));
      for (double v : r1b) max_r = std::max(max_r, std::abs(v));
      for (double v : r2aa) max_r = std::max(max_r, std::abs(v));
      for (double v : r2ab) max_r = std::max(max_r, std::abs(v));
      for (double v : r2bb) max_r = std::max(max_r, std::abs(v));
      ccsd_iters = iter + 1;
      ccsd_res_norm = max_r;
      if (max_r < eff_amp_tol && (iter > 0 && std::abs(e_cc_conv - prev_e) < eff_ene_tol)) {
        converged = true;
        break;
      }
      prev_e = e_cc_conv;

      // Diagonal Jacobi preconditioned step (anchored singles use w_sing*gap + (1-w_sing)*kappa).
      std::vector<double> err(n_amp, 0.0), next(n_amp, 0.0);
      std::size_t off = 0;
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t a = 0; a < va; ++a) {
          const double w_diag = use_singles_anchor ? w_sing_a[i][a * va + a] : 1.0;
          const double d = w_diag * (eps_va[a] - eps_oa_diag[i]) + (1.0 - w_diag) * options.kappa;
          const double step = -r1a[i * va + a] / (std::abs(d) > 1.0e-8 ? d : 1.0);
          t1a[i * va + a] += step;
          err[off] = step;
          next[off] = t1a[i * va + a];
          ++off;
        }
      }
      for (std::size_t j = 0; j < ob; ++j) {
        for (std::size_t b = 0; b < vb; ++b) {
          const double w_diag = use_singles_anchor ? w_sing_b[j][b * vb + b] : 1.0;
          const double d = w_diag * (eps_vb[b] - eps_ob_diag[j]) + (1.0 - w_diag) * options.kappa;
          const double step = -r1b[j * vb + b] / (std::abs(d) > 1.0e-8 ? d : 1.0);
          t1b[j * vb + b] += step;
          err[off] = step;
          next[off] = t1b[j * vb + b];
          ++off;
        }
      }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < va; ++b) {
              const std::size_t idx = ((i * oa + j) * va + a) * va + b;
              double step = 0.0;
              if (i != j && a != b) {
                const double d = eps_va[a] + eps_va[b] - eps_oa_diag[i] - eps_oa_diag[j];
                step = -r2aa[idx] / d;
              }
              t2aa[idx] += step;
              err[off] = step;
              next[off] = t2aa[idx];
              ++off;
            }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
              const double d = eps_va[a] + eps_vb[b] - eps_oa_diag[i] - eps_ob_diag[j];
              const double step = -r2ab[idx] / d;
              t2ab[idx] += step;
              err[off] = step;
              next[off] = t2ab[idx];
              ++off;
            }
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
              double step = 0.0;
              if (i != j && a != b) {
                const double d = eps_vb[a] + eps_vb[b] - eps_ob_diag[i] - eps_ob_diag[j];
                step = -r2bb[idx] / d;
              }
              t2bb[idx] += step;
              err[off] = step;
              next[off] = t2bb[idx];
              ++off;
            }
      diis_vecs.push_back(std::move(next));
      diis_errs.push_back(std::move(err));
      if (diis_vecs.size() > 8) {
        diis_vecs.erase(diis_vecs.begin());
        diis_errs.erase(diis_errs.begin());
      }
      if (diis_vecs.size() >= 2) {
        std::vector<double> ext(n_amp, 0.0), dummy;
        if (detail::extrapolate_pulay_diis(diis_vecs, diis_errs, ext, dummy, n_amp, 0)) {
          std::size_t p = 0;
          std::copy_n(ext.data() + p, s_t1a, t1a.data());
          p += s_t1a;
          std::copy_n(ext.data() + p, s_t1b, t1b.data());
          p += s_t1b;
          std::copy_n(ext.data() + p, s_t2aa, t2aa.data());
          p += s_t2aa;
          std::copy_n(ext.data() + p, s_t2ab, t2ab.data());
          p += s_t2ab;
          std::copy_n(ext.data() + p, s_t2bb, t2bb.data());
        }
      }
    }
    if (!converged) {
      throw std::runtime_error(
          "compute_smooth_pair_local_f12_uhf: local UCCSD-F12b failed to converge (max_res=" +
          std::to_string(ccsd_res_norm) + ")");
    }
    // Capture exact converged intermediates for reverse-mode Lambda VJP.
    eval_local_uccsd(t1a, t1b, t2aa, t2ab, t2bb, e_cc_conv, r1a, r1b, r2aa, r2ab, r2bb,
                     &r1a_tot_conv, &r1b_tot_conv, &inc_aa_conv, &inc_bb_conv, &inc_ab_conv);

    // Adjust e_cc_conv for local-fit / PAO / MP2-PNO s_ord difference (0 identically at full
    // support) so that W_cc = 0 gives delta_cc_energy == 0 identically.
    double e_conv_adj = e_cc_conv;
    for (std::size_t k = 0; k < s_t2aa; ++k)
      e_conv_adj += 0.25 * (s_ord_aa[k] - g.goovv_aa[k]) * t2aa[k];
    for (std::size_t k = 0; k < s_t2bb; ++k)
      e_conv_adj += 0.25 * (s_ord_bb[k] - g.goovv_bb[k]) * t2bb[k];
    for (std::size_t k = 0; k < s_t2ab; ++k) e_conv_adj += (s_ord_ab[k] - g.goovv_ab[k]) * t2ab[k];
    e_cc_conv = e_conv_adj;

    if (ccsd_f12_coupling) {
      if (oa > 0 && va > 0) {
        f12_ss_aot::ucc_f12_ss_ene_Inputs ein{};
        ein.c_ss = c_mp2_eff_aa.data();
        ein.t1 = t1a.data();
        ein.t2 = t2aa.data();
        ein.v_ss = v_aa_eff.data();
        ein.v_vo_ss = v_vo_aa_eff.data();
        const auto eout = f12_ss_aot::run_ucc_f12_ss_ene_cpu(oa, va, ein, f12_ss_a_arena.data(),
                                                             f12_ss_a_arena.size(),
                                                             &f12::detail::dispatch_uccsd_gemm);
        corr_work += f12_ss_aot::ucc_f12_ss_ene_contraction_work(oa, va);
        e_c_cc += *eout.e_c;
        e_v_cc += *eout.e_v;
        e_s_cc += *eout.e_s;
      }
      if (ob > 0 && vb > 0) {
        f12_ss_aot::ucc_f12_ss_ene_Inputs ein{};
        ein.c_ss = c_mp2_eff_bb.data();
        ein.t1 = t1b.data();
        ein.t2 = t2bb.data();
        ein.v_ss = v_bb_eff.data();
        ein.v_vo_ss = v_vo_bb_eff.data();
        const auto eout = f12_ss_aot::run_ucc_f12_ss_ene_cpu(ob, vb, ein, f12_ss_b_arena.data(),
                                                             f12_ss_b_arena.size(),
                                                             &f12::detail::dispatch_uccsd_gemm);
        corr_work += f12_ss_aot::ucc_f12_ss_ene_contraction_work(ob, vb);
        e_c_cc += *eout.e_c;
        e_v_cc += *eout.e_v;
        e_s_cc += *eout.e_s;
      }
      if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
        f12_ab_aot::ucc_f12_ab_ene_Inputs ein{};
        ein.c_ab = c_mp2_eff_ab.data();
        ein.t1a = t1a.data();
        ein.t1b = t1b.data();
        ein.t2ab = t2ab.data();
        ein.v_ab = v_ab_eff.data();
        ein.v_ov_ab = v_ov_ab_eff.data();
        ein.v_vo_ab = v_vo_ab_eff.data();
        const auto eout = f12_ab_aot::run_ucc_f12_ab_ene_cpu(
            oa, ob, va, vb, ein, f12_ab_arena.data(), f12_ab_arena.size(),
            &f12::detail::dispatch_uccsd_gemm);
        corr_work += f12_ab_aot::ucc_f12_ab_ene_contraction_work(oa, ob, va, vb);
        e_c_cc += *eout.e_c;
        e_v_cc += *eout.e_v;
        e_s_cc += *eout.e_s;
      }
    }
    delta_cc_energy = (e_cc_conv + e_c_cc + e_v_cc + e_s_cc) - e_mp2_cc_base;
  }
  const auto t_cc1 = Clock::now();

  // 9. Single-pass spin-resolved per-orbital UHF perturbative triples / (T+) (#3621 §2c).
  const auto t_tri0 = Clock::now();
  double e_t_conv = 0.0;
  double e_triples = 0.0;
  f12::F12EffectiveTriplesModel effective_triples_model = f12::F12EffectiveTriplesModel::None;
  std::vector<double> e_t_occ_a(oa, 0.0), e_t_occ_b(ob, 0.0);
  std::vector<double> w_t_occ_a(oa, 1.0), w_t_occ_b(ob, 1.0);
  std::optional<f12::TPlusResult> tplus_res;
  if (options.triples_model != SmoothTriplesModel::None) {
    if (options.enable_tplus_scaling) {
      effective_triples_model = ccsd_f12_coupling
                                    ? f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes
                                    : f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes;
    } else {
      effective_triples_model = f12::F12EffectiveTriplesModel::ConventionalT;
    }
    f12::detail::UhfTriplesEvalResult t_fwd{};
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      cuda_engine->eval_triples(eps_oa_diag, eps_va, eps_ob_diag, eps_vb, t1a, t1b, t2aa, t2ab,
                                t2bb, g.fov_a, g.fov_b, false, {}, {}, t_fwd.e_total,
                                t_fwd.sector_energies, t_fwd.sector_triples, t_fwd.e_occ_alpha,
                                t_fwd.e_occ_beta, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, t_fwd.work);
      ++cuda_fwd_batches;
      ++cuda_fwd_kernels;
    } else
#endif
    {
      t_fwd = f12::detail::run_uhf_spin_blocked_triples(g, eps_oa_diag, eps_va, eps_ob_diag, eps_vb,
                                                        t1a, t1b, t2aa, t2ab, t2bb, nullptr, plan);
    }
    corr_work += t_fwd.work;
    e_t_conv = t_fwd.e_total;
    e_t_occ_a = t_fwd.e_occ_alpha;
    e_t_occ_b = t_fwd.e_occ_beta;
    if (options.enable_tplus_scaling) {
      std::vector<double> mp2_all(oa + ob, 0.0), f12_all(oa + ob, 0.0), t_all(oa + ob, 0.0);
      std::unique_ptr<bool[]> inactive(new bool[oa + ob]{});
      const bool alpha_structurally_inactive = (va == 0 || ((oa > 0 ? (oa - 1) : 0) + ob) == 0);
      const bool beta_structurally_inactive = (vb == 0 || ((ob > 0 ? (ob - 1) : 0) + oa) == 0);
      for (std::size_t i = 0; i < oa; ++i) {
        mp2_all[i] = e_mp2_occ_a[i];
        f12_all[i] = e_f12_occ_a[i];
        t_all[i] = e_t_occ_a[i];
        inactive[i] = alpha_structurally_inactive;
      }
      for (std::size_t j = 0; j < ob; ++j) {
        mp2_all[oa + j] = e_mp2_occ_b[j];
        f12_all[oa + j] = e_f12_occ_b[j];
        t_all[oa + j] = e_t_occ_b[j];
        inactive[oa + j] = beta_structurally_inactive;
      }
      tplus_res = f12::compute_tplus_correction_cpu(mp2_all, f12_all, t_all,
                                                    std::span<const bool>(inactive.get(), oa + ob));
      e_triples = tplus_res->energy;
      for (std::size_t i = 0; i < oa; ++i) w_t_occ_a[i] = tplus_res->triples_cotangent[i];
      for (std::size_t j = 0; j < ob; ++j) w_t_occ_b[j] = tplus_res->triples_cotangent[oa + j];
    } else {
      e_triples = e_t_conv;
    }
  }
  const auto t_tri1 = Clock::now();

  // 10. Exact reverse-mode nuclear-force pullback (Lambda + triples + MP2-F12 + domains + CPL +
  //     coupled UHF CPHF).
  const auto t_rev0 = Clock::now();
  std::vector<double> hf_forces, cabs_forces, mp2_ord_forces, mp2_f12_inc_forces,
      local_mp2_f12_forces, delta_cc_forces, triples_forces, total_forces;
  std::size_t lambda_iters = 0;
  double lambda_res_norm = 0.0;
  double cpl_res_a = 0.0, cpl_res_b = 0.0;
  double t_rev_mp2_sec = 0.0, t_rev_cc_sec = 0.0, t_rev_cphf_sec = 0.0;

  if (compute_forces) {
    struct ReverseRequest {
      std::vector<double> w_ord_occ_a, w_ord_occ_b;
      std::vector<double> w_f12_occ_a, w_f12_occ_b;
      std::vector<double> w_unc_occ_a, w_unc_occ_b;
      std::vector<double> bar_s_ord_aa, bar_s_ord_bb, bar_s_ord_ab;
      std::vector<double> bar_c_mp2_eff_aa, bar_c_mp2_eff_bb, bar_c_mp2_eff_ab;
      std::vector<double> bar_v_aa_ext, bar_v_bb_ext, bar_v_ab_ext;
      std::vector<double> bar_v_vo_aa_ext, bar_v_vo_bb_ext, bar_v_vo_ab_ext, bar_v_ov_ab_ext;
      std::vector<std::vector<double>> bar_w_cc_aa, bar_w_cc_bb, bar_w_cc_ab_a, bar_w_cc_ab_b;
      std::vector<double> bar_w_pair_aa, bar_w_pair_bb, bar_w_pair_ab;
      std::vector<double> bar_foo_a_ext, bar_foo_b_ext, bar_eps_va_ext, bar_eps_vb_ext;
      f12::detail::UccsdIntegralCotangents bg;
      explicit ReverseRequest(const f12::detail::UccsdIntegrals& g_in)
          : w_ord_occ_a(g_in.oa, 0.0),
            w_ord_occ_b(g_in.ob, 0.0),
            w_f12_occ_a(g_in.oa, 0.0),
            w_f12_occ_b(g_in.ob, 0.0),
            w_unc_occ_a(g_in.oa, 0.0),
            w_unc_occ_b(g_in.ob, 0.0),
            bar_s_ord_aa(g_in.oa * g_in.oa * g_in.va * g_in.va, 0.0),
            bar_s_ord_bb(g_in.ob * g_in.ob * g_in.vb * g_in.vb, 0.0),
            bar_s_ord_ab(g_in.oa * g_in.ob * g_in.va * g_in.vb, 0.0),
            bar_c_mp2_eff_aa(g_in.oa * g_in.oa * g_in.va * g_in.va, 0.0),
            bar_c_mp2_eff_bb(g_in.ob * g_in.ob * g_in.vb * g_in.vb, 0.0),
            bar_c_mp2_eff_ab(g_in.oa * g_in.ob * g_in.va * g_in.vb, 0.0),
            bar_v_aa_ext(g_in.oa * g_in.oa * g_in.va * g_in.va, 0.0),
            bar_v_bb_ext(g_in.ob * g_in.ob * g_in.vb * g_in.vb, 0.0),
            bar_v_ab_ext(g_in.oa * g_in.ob * g_in.va * g_in.vb, 0.0),
            bar_v_vo_aa_ext(g_in.oa * g_in.oa * g_in.va * g_in.oa, 0.0),
            bar_v_vo_bb_ext(g_in.ob * g_in.ob * g_in.vb * g_in.ob, 0.0),
            bar_v_vo_ab_ext(g_in.oa * g_in.ob * g_in.va * g_in.ob, 0.0),
            bar_v_ov_ab_ext(g_in.oa * g_in.ob * g_in.oa * g_in.vb, 0.0),
            bar_w_pair_aa(g_in.oa * g_in.oa, 0.0),
            bar_w_pair_bb(g_in.ob * g_in.ob, 0.0),
            bar_w_pair_ab(g_in.oa * g_in.ob, 0.0),
            bar_foo_a_ext(g_in.oa * g_in.oa, 0.0),
            bar_foo_b_ext(g_in.ob * g_in.ob, 0.0),
            bar_eps_va_ext(g_in.va, 0.0),
            bar_eps_vb_ext(g_in.vb, 0.0),
            bg(g_in) {}
    };

    auto pullback_request_to_forces = [&](ReverseRequest& rev) -> std::vector<double> {
      const auto t_pb0 = Clock::now();
      f12::MolecularF12UhfRiCotangents cot_rot(oa_full, ob_full, n_ri, n_aux);
      cot_rot.bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
      cot_rot.bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
      if (f12_active) {
        cot_rot.bar_fit_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
        cot_rot.bar_fit_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
        cot_rot.bar_raw_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
        cot_rot.bar_raw_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
      }

      std::vector<double> bar_foo_a = rev.bar_foo_a_ext;
      std::vector<double> bar_foo_b = rev.bar_foo_b_ext;
      std::vector<double> bar_eps_va = rev.bar_eps_va_ext;
      std::vector<double> bar_eps_vb = rev.bar_eps_vb_ext;

      // 10a. Pull back weighted coupled UMP2 (s_ord) and MP2-F12 (s_f12) energies.
      auto pullback_weighted_quad =
          [&](std::size_t o1, std::size_t o2, std::size_t v1, std::size_t v2, bool same_spin,
              const std::vector<double>& w1, const std::vector<double>& w2,
              const std::vector<double>& foo1, const std::vector<double>& foo2,
              const std::vector<double>& ev1, const std::vector<double>& ev2,
              const std::vector<double>& src, const std::vector<double>& amp,
              std::vector<double>& bar_src, std::vector<double>& bfoo1, std::vector<double>& bfoo2,
              std::vector<double>& bev1, std::vector<double>& bev2) {
            const std::size_t vv = v1 * v2;
            if (o1 == 0 || o2 == 0 || vv == 0) return;
            bool any_w = false;
            for (double v : w1)
              if (v != 0.0) any_w = true;
            for (double v : w2)
              if (v != 0.0) any_w = true;
            if (!any_w) return;
            std::vector<double> bar_t(o1 * o2 * vv, 0.0);
            for (std::size_t i = 0; i < o1; ++i) {
              for (std::size_t j = 0; j < o2; ++j) {
                if (same_spin && i == j) continue;
                const double wij = same_spin ? (0.125 * (w1[i] + w2[j])) : (0.5 * (w1[i] + w2[j]));
                if (wij == 0.0) continue;
                const std::size_t off = (i * o2 + j) * vv;
                for (std::size_t ab = 0; ab < vv; ++ab) {
                  bar_src[off + ab] += wij * amp[off + ab];
                  bar_t[off + ab] += wij * src[off + ab];
                }
              }
            }
            const auto z = solve_ump2_linear_system(o1, o2, v1, v2, foo1, foo2, ev1, ev2, bar_t,
                                                    false, same_spin);
            for (std::size_t k = 0; k < z.size(); ++k) bar_src[k] -= z[k];
            std::vector<double> neg_z(z.size(), 0.0);
            for (std::size_t k = 0; k < z.size(); ++k) neg_z[k] = -z[k];
            pullback_ump2_linear_op_fock(o1, o2, v1, v2, amp, neg_z, bfoo1, bfoo2, bev1, bev2);
          };

      std::vector<double> bar_s_ord_aa = rev.bar_s_ord_aa;
      std::vector<double> bar_s_ord_bb = rev.bar_s_ord_bb;
      std::vector<double> bar_s_ord_ab = rev.bar_s_ord_ab;
      std::vector<double> bar_s_f12_aa(f12_active ? s_t2aa : 0, 0.0),
          bar_s_f12_bb(f12_active ? s_t2bb : 0, 0.0), bar_s_f12_ab(f12_active ? s_t2ab : 0, 0.0);

      pullback_weighted_quad(oa, oa, va, va, true, rev.w_ord_occ_a, rev.w_ord_occ_a, g.foo_a,
                             g.foo_a, eps_va, eps_va, s_ord_aa, t2_mp2_ord_aa, bar_s_ord_aa,
                             bar_foo_a, bar_foo_a, bar_eps_va, bar_eps_va);
      pullback_weighted_quad(ob, ob, vb, vb, true, rev.w_ord_occ_b, rev.w_ord_occ_b, g.foo_b,
                             g.foo_b, eps_vb, eps_vb, s_ord_bb, t2_mp2_ord_bb, bar_s_ord_bb,
                             bar_foo_b, bar_foo_b, bar_eps_vb, bar_eps_vb);
      pullback_weighted_quad(oa, ob, va, vb, false, rev.w_ord_occ_a, rev.w_ord_occ_b, g.foo_a,
                             g.foo_b, eps_va, eps_vb, s_ord_ab, t2_mp2_ord_ab, bar_s_ord_ab,
                             bar_foo_a, bar_foo_b, bar_eps_va, bar_eps_vb);

      std::vector<double> bar_c_mp2_eff_aa = rev.bar_c_mp2_eff_aa;
      std::vector<double> bar_c_mp2_eff_bb = rev.bar_c_mp2_eff_bb;
      std::vector<double> bar_c_mp2_eff_ab = rev.bar_c_mp2_eff_ab;
      if (f12_active) {
        pullback_weighted_quad(oa, oa, va, va, true, rev.w_f12_occ_a, rev.w_f12_occ_a, g.foo_a,
                               g.foo_a, eps_va, eps_va, s_f12_aa, t2_mp2_f12_aa, bar_s_f12_aa,
                               bar_foo_a, bar_foo_a, bar_eps_va, bar_eps_va);
        pullback_weighted_quad(ob, ob, vb, vb, true, rev.w_f12_occ_b, rev.w_f12_occ_b, g.foo_b,
                               g.foo_b, eps_vb, eps_vb, s_f12_bb, t2_mp2_f12_bb, bar_s_f12_bb,
                               bar_foo_b, bar_foo_b, bar_eps_vb, bar_eps_vb);
        pullback_weighted_quad(oa, ob, va, vb, false, rev.w_f12_occ_a, rev.w_f12_occ_b, g.foo_a,
                               g.foo_b, eps_va, eps_vb, s_f12_ab, t2_mp2_f12_ab, bar_s_f12_ab,
                               bar_foo_a, bar_foo_b, bar_eps_va, bar_eps_vb);
        // s_f12 = s_ord + c_mp2_eff.
        for (std::size_t k = 0; k < s_t2aa; ++k) {
          bar_s_ord_aa[k] += bar_s_f12_aa[k];
          bar_c_mp2_eff_aa[k] += bar_s_f12_aa[k];
        }
        for (std::size_t k = 0; k < s_t2bb; ++k) {
          bar_s_ord_bb[k] += bar_s_f12_bb[k];
          bar_c_mp2_eff_bb[k] += bar_s_f12_bb[k];
        }
        for (std::size_t k = 0; k < s_t2ab; ++k) {
          bar_s_ord_ab[k] += bar_s_f12_ab[k];
          bar_c_mp2_eff_ab[k] += bar_s_f12_ab[k];
        }
      }

      // 10b. Pull back project_tensor_pairs for s_ord and c_mp2_eff -> bar_g_loc, bar_c, bar_w_mp2,
      // bar_w_pair.
      std::vector<double> bar_g_loc_aa(s_t2aa, 0.0), bar_g_loc_bb(s_t2bb, 0.0),
          bar_g_loc_ab(s_t2ab, 0.0);
      std::vector<double> bar_c_aa(f12_active ? s_t2aa : 0, 0.0),
          bar_c_bb(f12_active ? s_t2bb : 0, 0.0), bar_c_ab(f12_active ? s_t2ab : 0, 0.0);
      std::vector<double> bar_w_pair_aa = rev.bar_w_pair_aa;
      std::vector<double> bar_w_pair_bb = rev.bar_w_pair_bb;
      std::vector<double> bar_w_pair_ab = rev.bar_w_pair_ab;

      const bool has_w_mp2 = !w_mp2_aa.empty() || !w_mp2_bb.empty() || !w_mp2_ab_a.empty();
      std::vector<std::vector<double>> bar_w_mp2_aa(has_w_mp2 ? oa * oa : 0);
      std::vector<std::vector<double>> bar_w_mp2_bb(has_w_mp2 ? ob * ob : 0);
      std::vector<std::vector<double>> bar_w_mp2_ab_a(has_w_mp2 ? oa * ob : 0);
      std::vector<std::vector<double>> bar_w_mp2_ab_b(has_w_mp2 ? oa * ob : 0);
      if (has_w_mp2) {
        for (std::size_t k = 0; k < oa * oa; ++k) bar_w_mp2_aa[k].assign(va * va, 0.0);
        for (std::size_t k = 0; k < ob * ob; ++k) bar_w_mp2_bb[k].assign(vb * vb, 0.0);
        for (std::size_t k = 0; k < oa * ob; ++k) {
          bar_w_mp2_ab_a[k].assign(va * va, 0.0);
          bar_w_mp2_ab_b[k].assign(vb * vb, 0.0);
        }
      }

      auto pb_proj_pairs = [&](const std::vector<double>& src_aa, const std::vector<double>& src_bb,
                               const std::vector<double>& src_ab,
                               const std::vector<double>& bout_aa,
                               const std::vector<double>& bout_bb,
                               const std::vector<double>& bout_ab,
                               const std::vector<std::vector<double>>& p_aa,
                               const std::vector<std::vector<double>>& p_bb,
                               const std::vector<std::vector<double>>& p_ab_a,
                               const std::vector<std::vector<double>>& p_ab_b,
                               std::vector<double>& bsrc_aa, std::vector<double>& bsrc_bb,
                               std::vector<double>& bsrc_ab,
                               std::vector<std::vector<double>>& bp_aa,
                               std::vector<std::vector<double>>& bp_bb,
                               std::vector<std::vector<double>>& bp_ab_a,
                               std::vector<std::vector<double>>& bp_ab_b) {
        const bool hp_aa = !p_aa.empty();
        const bool hp_bb = !p_bb.empty();
        const bool hp_ab = !p_ab_a.empty();
        std::vector<double> tmp_p;
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < oa; ++j) {
            if (i == j) continue;
            const std::size_t pid = i * oa + j;
            const double* pm = hp_aa ? p_aa[pid].data() : nullptr;
            double* bpm = hp_aa ? bp_aa[pid].data() : nullptr;
            pullback_pair_proj_vv(va, va, pm, pm, src_aa.data() + pid * va * va,
                                  bout_aa.data() + pid * va * va, w_pair_aa[pid], bpm, bpm,
                                  bsrc_aa.data() + pid * va * va, &bar_w_pair_aa[pid], tmp_p, plan);
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (i == j) continue;
            const std::size_t pid = i * ob + j;
            const double* pm = hp_bb ? p_bb[pid].data() : nullptr;
            double* bpm = hp_bb ? bp_bb[pid].data() : nullptr;
            pullback_pair_proj_vv(vb, vb, pm, pm, src_bb.data() + pid * vb * vb,
                                  bout_bb.data() + pid * vb * vb, w_pair_bb[pid], bpm, bpm,
                                  bsrc_bb.data() + pid * vb * vb, &bar_w_pair_bb[pid], tmp_p, plan);
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            const std::size_t pid = i * ob + j;
            const double* pma = hp_ab ? p_ab_a[pid].data() : nullptr;
            const double* pmb = hp_ab ? p_ab_b[pid].data() : nullptr;
            double* bpma = hp_ab ? bp_ab_a[pid].data() : nullptr;
            double* bpmb = hp_ab ? bp_ab_b[pid].data() : nullptr;
            pullback_pair_proj_vv(va, vb, pma, pmb, src_ab.data() + pid * va * vb,
                                  bout_ab.data() + pid * va * vb, w_pair_ab[pid], bpma, bpmb,
                                  bsrc_ab.data() + pid * va * vb, &bar_w_pair_ab[pid], tmp_p, plan);
          }
      };

      pb_proj_pairs(g_loc_aa, g_loc_bb, g_loc_ab, bar_s_ord_aa, bar_s_ord_bb, bar_s_ord_ab,
                    w_mp2_aa, w_mp2_bb, w_mp2_ab_a, w_mp2_ab_b, bar_g_loc_aa, bar_g_loc_bb,
                    bar_g_loc_ab, bar_w_mp2_aa, bar_w_mp2_bb, bar_w_mp2_ab_a, bar_w_mp2_ab_b);
      if (f12_active) {
        pb_proj_pairs(c_aa, c_bb, c_ab, bar_c_mp2_eff_aa, bar_c_mp2_eff_bb, bar_c_mp2_eff_ab,
                      w_mp2_aa, w_mp2_bb, w_mp2_ab_a, w_mp2_ab_b, bar_c_aa, bar_c_bb, bar_c_ab,
                      bar_w_mp2_aa, bar_w_mp2_bb, bar_w_mp2_ab_a, bar_w_mp2_ab_b);
      }

      // 10c. Pull back W_cc and W_mp2 through compose_pair_proj & PNO spectral filters & seed UMP2.
      std::vector<std::vector<double>> bar_f_pao_aa(options.enable_pao_domain ? oa * oa : 0);
      std::vector<std::vector<double>> bar_f_pao_bb(options.enable_pao_domain ? ob * ob : 0);
      std::vector<std::vector<double>> bar_f_pao_ab_a(options.enable_pao_domain ? oa * ob : 0);
      std::vector<std::vector<double>> bar_f_pao_ab_b(options.enable_pao_domain ? oa * ob : 0);
      if (options.enable_pao_domain) {
        for (std::size_t k = 0; k < oa * oa; ++k) bar_f_pao_aa[k].assign(va * va, 0.0);
        for (std::size_t k = 0; k < ob * ob; ++k) bar_f_pao_bb[k].assign(vb * vb, 0.0);
        for (std::size_t k = 0; k < oa * ob; ++k) {
          bar_f_pao_ab_a[k].assign(va * va, 0.0);
          bar_f_pao_ab_b[k].assign(vb * vb, 0.0);
        }
      }

      auto pb_compose_sym = [&](const std::vector<double>& p1, const std::vector<double>& p2,
                                const std::vector<double>& bar_sym, std::size_t v,
                                std::vector<double>& bp1, std::vector<double>& bp2) {
        if (v == 0) return;
        std::vector<double> bs(v * v, 0.0);
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b)
            bs[a * v + b] = 0.5 * (bar_sym[a * v + b] + bar_sym[b * v + a]);
        // sym = 0.5*(P1 P2 + P2 P1) -> <bs, P1 P2> = tr(bs^T P1 P2) -> bar_P1 += bs * P2^T, bar_P2
        // += P1^T * bs.
        tensor::cpu_gemm('N', 'T', v, v, v, bs.data(), p2.data(), bp1.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', v, v, v, p1.data(), bs.data(), bp2.data(), 1.0, 1.0, plan);
      };

      std::vector<std::vector<double>> bar_d_pair_aa(need_pno_densities ? oa * oa : 0);
      std::vector<std::vector<double>> bar_d_pair_bb(need_pno_densities ? ob * ob : 0);
      std::vector<std::vector<double>> bar_d_pair_ab_a(need_pno_densities ? oa * ob : 0);
      std::vector<std::vector<double>> bar_d_pair_ab_b(need_pno_densities ? oa * ob : 0);
      if (need_pno_densities) {
        for (std::size_t k = 0; k < oa * oa; ++k) bar_d_pair_aa[k].assign(va * va, 0.0);
        for (std::size_t k = 0; k < ob * ob; ++k) bar_d_pair_bb[k].assign(vb * vb, 0.0);
        for (std::size_t k = 0; k < oa * ob; ++k) {
          bar_d_pair_ab_a[k].assign(va * va, 0.0);
          bar_d_pair_ab_b[k].assign(vb * vb, 0.0);
        }
      }

      auto accum_filter_pb = [&](bool has_filter, double n_lo, double n_hi,
                                 const std::vector<SpectralFilterPair>& flt_aa,
                                 const std::vector<SpectralFilterPair>& flt_bb,
                                 const std::vector<SpectralFilterPair>& flt_ab_a,
                                 const std::vector<SpectralFilterPair>& flt_ab_b,
                                 const std::vector<std::vector<double>>& bw_aa,
                                 const std::vector<std::vector<double>>& bw_bb,
                                 const std::vector<std::vector<double>>& bw_ab_a,
                                 const std::vector<std::vector<double>>& bw_ab_b) {
        if (bw_aa.empty() && bw_bb.empty() && bw_ab_a.empty()) return;
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < oa; ++j) {
            if (i == j || va == 0) continue;
            const std::size_t pid = i * oa + j;
            if (has_filter && options.enable_pao_domain) {
              std::vector<double> bpno(va * va, 0.0);
              pb_compose_sym(f_pao_aa[pid], flt_aa[pid].w, bw_aa[pid], va, bar_f_pao_aa[pid], bpno);
              const auto bd =
                  detail::frechet_filter_vjp(flt_aa[pid].eig, bpno, va, n_lo, n_hi, plan);
              for (std::size_t k = 0; k < va * va; ++k) bar_d_pair_aa[pid][k] += bd[k];
            } else if (has_filter) {
              const auto bd =
                  detail::frechet_filter_vjp(flt_aa[pid].eig, bw_aa[pid], va, n_lo, n_hi, plan);
              for (std::size_t k = 0; k < va * va; ++k) bar_d_pair_aa[pid][k] += bd[k];
            } else if (options.enable_pao_domain) {
              for (std::size_t k = 0; k < va * va; ++k) bar_f_pao_aa[pid][k] += bw_aa[pid][k];
            }
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (i == j || vb == 0) continue;
            const std::size_t pid = i * ob + j;
            if (has_filter && options.enable_pao_domain) {
              std::vector<double> bpno(vb * vb, 0.0);
              pb_compose_sym(f_pao_bb[pid], flt_bb[pid].w, bw_bb[pid], vb, bar_f_pao_bb[pid], bpno);
              const auto bd =
                  detail::frechet_filter_vjp(flt_bb[pid].eig, bpno, vb, n_lo, n_hi, plan);
              for (std::size_t k = 0; k < vb * vb; ++k) bar_d_pair_bb[pid][k] += bd[k];
            } else if (has_filter) {
              const auto bd =
                  detail::frechet_filter_vjp(flt_bb[pid].eig, bw_bb[pid], vb, n_lo, n_hi, plan);
              for (std::size_t k = 0; k < vb * vb; ++k) bar_d_pair_bb[pid][k] += bd[k];
            } else if (options.enable_pao_domain) {
              for (std::size_t k = 0; k < vb * vb; ++k) bar_f_pao_bb[pid][k] += bw_bb[pid][k];
            }
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (va == 0 || vb == 0) continue;
            const std::size_t pid = i * ob + j;
            if (has_filter && options.enable_pao_domain) {
              std::vector<double> bpno_a(va * va, 0.0), bpno_b(vb * vb, 0.0);
              pb_compose_sym(f_pao_ab_a[pid], flt_ab_a[pid].w, bw_ab_a[pid], va,
                             bar_f_pao_ab_a[pid], bpno_a);
              pb_compose_sym(f_pao_ab_b[pid], flt_ab_b[pid].w, bw_ab_b[pid], vb,
                             bar_f_pao_ab_b[pid], bpno_b);
              const auto bda =
                  detail::frechet_filter_vjp(flt_ab_a[pid].eig, bpno_a, va, n_lo, n_hi, plan);
              const auto bdb =
                  detail::frechet_filter_vjp(flt_ab_b[pid].eig, bpno_b, vb, n_lo, n_hi, plan);
              for (std::size_t k = 0; k < va * va; ++k) bar_d_pair_ab_a[pid][k] += bda[k];
              for (std::size_t k = 0; k < vb * vb; ++k) bar_d_pair_ab_b[pid][k] += bdb[k];
            } else if (has_filter) {
              const auto bda =
                  detail::frechet_filter_vjp(flt_ab_a[pid].eig, bw_ab_a[pid], va, n_lo, n_hi, plan);
              const auto bdb =
                  detail::frechet_filter_vjp(flt_ab_b[pid].eig, bw_ab_b[pid], vb, n_lo, n_hi, plan);
              for (std::size_t k = 0; k < va * va; ++k) bar_d_pair_ab_a[pid][k] += bda[k];
              for (std::size_t k = 0; k < vb * vb; ++k) bar_d_pair_ab_b[pid][k] += bdb[k];
            } else if (options.enable_pao_domain) {
              for (std::size_t k = 0; k < va * va; ++k) bar_f_pao_ab_a[pid][k] += bw_ab_a[pid][k];
              for (std::size_t k = 0; k < vb * vb; ++k) bar_f_pao_ab_b[pid][k] += bw_ab_b[pid][k];
            }
          }
      };

      if (has_w_mp2) {
        accum_filter_pb(options.enable_mp2_pno, options.mp2_n_lo, options.mp2_n_hi, mp2_pno_aa,
                        mp2_pno_bb, mp2_pno_ab_a, mp2_pno_ab_b, bar_w_mp2_aa, bar_w_mp2_bb,
                        bar_w_mp2_ab_a, bar_w_mp2_ab_b);
      }
      if (!rev.bar_w_cc_aa.empty() || !rev.bar_w_cc_bb.empty() || !rev.bar_w_cc_ab_a.empty()) {
        accum_filter_pb(options.enable_pno_filter, options.pno_n_lo, options.pno_n_hi, cc_pno_aa,
                        cc_pno_bb, cc_pno_ab_a, cc_pno_ab_b, rev.bar_w_cc_aa, rev.bar_w_cc_bb,
                        rev.bar_w_cc_ab_a, rev.bar_w_cc_ab_b);
      }

      // Pull back bar_d_pair -> bar_t2_seed -> bar_s_pao_ord -> bar_g_loc, bar_f_pao, bar_w_pair.
      if (need_pno_densities) {
        std::vector<double> bar_t2_seed_aa(s_t2aa, 0.0), bar_t2_seed_bb(s_t2bb, 0.0),
            bar_t2_seed_ab(s_t2ab, 0.0);
        bool any_d = false;
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < oa; ++j) {
            if (i == j || va == 0) continue;
            const std::size_t pid = i * oa + j;
            std::vector<double> bd_sym(va * va, 0.0);
            for (std::size_t a = 0; a < va; ++a)
              for (std::size_t b = 0; b < va; ++b) {
                const double s = bar_d_pair_aa[pid][a * va + b] + bar_d_pair_aa[pid][b * va + a];
                bd_sym[a * va + b] = s;
                if (s != 0.0) any_d = true;
              }
            tensor::cpu_gemm('N', 'N', va, va, va, bd_sym.data(), t2_seed_aa.data() + pid * va * va,
                             bar_t2_seed_aa.data() + pid * va * va, 1.0, 1.0, plan);
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (i == j || vb == 0) continue;
            const std::size_t pid = i * ob + j;
            std::vector<double> bd_sym(vb * vb, 0.0);
            for (std::size_t a = 0; a < vb; ++a)
              for (std::size_t b = 0; b < vb; ++b) {
                const double s = bar_d_pair_bb[pid][a * vb + b] + bar_d_pair_bb[pid][b * vb + a];
                bd_sym[a * vb + b] = s;
                if (s != 0.0) any_d = true;
              }
            tensor::cpu_gemm('N', 'N', vb, vb, vb, bd_sym.data(), t2_seed_bb.data() + pid * vb * vb,
                             bar_t2_seed_bb.data() + pid * vb * vb, 1.0, 1.0, plan);
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (va == 0 || vb == 0) continue;
            const std::size_t pid = i * ob + j;
            bool nz = false;
            for (double v : bar_d_pair_ab_a[pid])
              if (v != 0.0) nz = true;
            for (double v : bar_d_pair_ab_b[pid])
              if (v != 0.0) nz = true;
            if (!nz) continue;
            any_d = true;
            uhf_pno_aot::smooth_uhf_ab_pair_densities_vjp_Inputs dvin{};
            dvin.bar_d_a = bar_d_pair_ab_a[pid].data();
            dvin.bar_d_b = bar_d_pair_ab_b[pid].data();
            dvin.t_ab = t2_seed_ab.data() + pid * va * vb;
            const auto dvout = uhf_pno_aot::run_smooth_uhf_ab_pair_densities_vjp_cpu(
                va, vb, dvin, uhf_pno_arena.data(), uhf_pno_arena.size(),
                &detail::dispatch_smooth_gemm);
            corr_work += uhf_pno_aot::smooth_uhf_ab_pair_densities_vjp_contraction_work(va, vb);
            for (std::size_t k = 0; k < va * vb; ++k)
              bar_t2_seed_ab[pid * va * vb + k] += dvout.bar_t_ab[k];
          }
        if (any_d) {
          const auto za = solve_ump2_linear_system(oa, oa, va, va, g.foo_a, g.foo_a, eps_va, eps_va,
                                                   bar_t2_seed_aa, false, true);
          const auto zb = solve_ump2_linear_system(ob, ob, vb, vb, g.foo_b, g.foo_b, eps_vb, eps_vb,
                                                   bar_t2_seed_bb, false, true);
          const auto zab = solve_ump2_linear_system(oa, ob, va, vb, g.foo_a, g.foo_b, eps_va,
                                                    eps_vb, bar_t2_seed_ab, false, false);
          std::vector<double> bs_pao_aa(s_t2aa, 0.0), bs_pao_bb(s_t2bb, 0.0),
              bs_pao_ab(s_t2ab, 0.0);
          for (std::size_t k = 0; k < s_t2aa; ++k) bs_pao_aa[k] = -za[k];
          for (std::size_t k = 0; k < s_t2bb; ++k) bs_pao_bb[k] = -zb[k];
          for (std::size_t k = 0; k < s_t2ab; ++k) bs_pao_ab[k] = -zab[k];
          pullback_ump2_linear_op_fock(oa, oa, va, va, t2_seed_aa, bs_pao_aa, bar_foo_a, bar_foo_a,
                                       bar_eps_va, bar_eps_va);
          pullback_ump2_linear_op_fock(ob, ob, vb, vb, t2_seed_bb, bs_pao_bb, bar_foo_b, bar_foo_b,
                                       bar_eps_vb, bar_eps_vb);
          pullback_ump2_linear_op_fock(oa, ob, va, vb, t2_seed_ab, bs_pao_ab, bar_foo_a, bar_foo_b,
                                       bar_eps_va, bar_eps_vb);
          pb_proj_pairs(g_loc_aa, g_loc_bb, g_loc_ab, bs_pao_aa, bs_pao_bb, bs_pao_ab, f_pao_aa,
                        f_pao_bb, f_pao_ab_a, f_pao_ab_b, bar_g_loc_aa, bar_g_loc_bb, bar_g_loc_ab,
                        bar_f_pao_aa, bar_f_pao_bb, bar_f_pao_ab_a, bar_f_pao_ab_b);
        }
      }

      // 10d. Pull back PAO virtual projectors F_pao -> bar_d_atom, bar_c_obs_extra,
      // bar_s_obs_extra.
      std::vector<double> bar_d_atom_a(oa * n_atoms, 0.0), bar_d_atom_b(ob * n_atoms, 0.0);
      std::vector<double> bar_c_obs_a_extra(n_obs_ao * n_mo, 0.0),
          bar_c_obs_b_extra(n_obs_ao * n_mo, 0.0);
      std::vector<double> bar_s_obs_extra(n_obs_ao * n_obs_ao, 0.0);
      if (options.enable_pao_domain) {
        std::vector<double> bar_u_va(n_obs_ao * va, 0.0), bar_u_vb(n_obs_ao * vb, 0.0);
        auto pb_pao_one = [&](const std::vector<double>& uv, std::size_t nv,
                              const std::vector<double>& w_vec, const std::vector<double>& dw_vec,
                              const std::vector<double>& bf_mat, std::vector<double>& buv,
                              double* bdi, double* bdj) {
          if (nv == 0) return;
          std::vector<double> bfs(nv * nv, 0.0);
          for (std::size_t a = 0; a < nv; ++a)
            for (std::size_t b = 0; b < nv; ++b)
              bfs[a * nv + b] = bf_mat[a * nv + b] + bf_mat[b * nv + a];
          std::vector<double> u_bfs(n_obs_ao * nv, 0.0);
          tensor::cpu_gemm('N', 'N', n_obs_ao, nv, nv, uv.data(), bfs.data(), u_bfs.data(), 1.0,
                           0.0, plan);
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            double bw = 0.0;
            for (std::size_t a = 0; a < nv; ++a) {
              buv[mu * nv + a] += w_vec[mu] * u_bfs[mu * nv + a];
              bw += 0.5 * uv[mu * nv + a] * u_bfs[mu * nv + a];
            }
            const double bs = bw * dw_vec[mu];
            const int atom = obs_atoms[mu];
            bdi[atom] += bs;
            bdj[atom] += bs;
          }
        };
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = i + 1; j < oa; ++j) {
            std::vector<double> bf(va * va, 0.0);
            for (std::size_t k = 0; k < va * va; ++k)
              bf[k] = bar_f_pao_aa[i * oa + j][k] + bar_f_pao_aa[j * oa + i][k];
            pb_pao_one(u_va, va, wpao_aa[i * oa + j], dwpao_aa[i * oa + j], bf, bar_u_va,
                       bar_d_atom_a.data() + i * n_atoms, bar_d_atom_a.data() + j * n_atoms);
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = i + 1; j < ob; ++j) {
            std::vector<double> bf(vb * vb, 0.0);
            for (std::size_t k = 0; k < vb * vb; ++k)
              bf[k] = bar_f_pao_bb[i * ob + j][k] + bar_f_pao_bb[j * ob + i][k];
            pb_pao_one(u_vb, vb, wpao_bb[i * ob + j], dwpao_bb[i * ob + j], bf, bar_u_vb,
                       bar_d_atom_b.data() + i * n_atoms, bar_d_atom_b.data() + j * n_atoms);
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            const std::size_t pid = i * ob + j;
            pb_pao_one(u_va, va, wpao_ab[pid], dwpao_ab[pid], bar_f_pao_ab_a[pid], bar_u_va,
                       bar_d_atom_a.data() + i * n_atoms, bar_d_atom_b.data() + j * n_atoms);
            pb_pao_one(u_vb, vb, wpao_ab[pid], dwpao_ab[pid], bar_f_pao_ab_b[pid], bar_u_vb,
                       bar_d_atom_a.data() + i * n_atoms, bar_d_atom_b.data() + j * n_atoms);
          }
        std::vector<double> bar_s_half(n_obs_ao * n_obs_ao, 0.0);
        if (va > 0) {
          std::vector<double> bar_cv(n_obs_ao * va, 0.0);
          tensor::cpu_gemm('T', 'N', n_obs_ao, va, n_obs_ao, s_obs_half.data(), bar_u_va.data(),
                           bar_cv.data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
            for (std::size_t a = 0; a < va; ++a)
              bar_c_obs_a_extra[mu * n_mo + oa_full + a] += bar_cv[mu * va + a];
          tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, va, bar_u_va.data(), c_vir_a.data(),
                           bar_s_half.data(), 1.0, 1.0, plan);
        }
        if (vb > 0) {
          std::vector<double> bar_cv(n_obs_ao * vb, 0.0);
          tensor::cpu_gemm('T', 'N', n_obs_ao, vb, n_obs_ao, s_obs_half.data(), bar_u_vb.data(),
                           bar_cv.data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
            for (std::size_t b = 0; b < vb; ++b)
              bar_c_obs_b_extra[mu * n_mo + ob_full + b] += bar_cv[mu * vb + b];
          tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, vb, bar_u_vb.data(), c_vir_b.data(),
                           bar_s_half.data(), 1.0, 1.0, plan);
        }
        pullback_matrix_sqrt(s_obs_eig, bar_s_half, n_obs_ao, bar_s_obs_extra, plan);
      }

      // 10e. Pull back off-diagonal occupied Fock-X coupling via compiler AOT VJP.
      std::vector<std::vector<double>> bar_gem_aa_obs(run_offdiag_fx ? oa * oa : 0);
      std::vector<std::vector<double>> bar_gem_aa_oc(run_offdiag_fx ? oa * oa : 0);
      std::vector<std::vector<double>> bar_gem_aa_co(run_offdiag_fx ? oa * oa : 0);
      std::vector<std::vector<double>> bar_f2_aa_occ(run_offdiag_fx ? oa * oa : 0);
      std::vector<std::vector<double>> bar_gem_bb_obs(run_offdiag_fx ? ob * ob : 0);
      std::vector<std::vector<double>> bar_gem_bb_oc(run_offdiag_fx ? ob * ob : 0);
      std::vector<std::vector<double>> bar_gem_bb_co(run_offdiag_fx ? ob * ob : 0);
      std::vector<std::vector<double>> bar_f2_bb_occ(run_offdiag_fx ? ob * ob : 0);
      std::vector<std::vector<double>> bar_gem_ab_obs(run_offdiag_fx ? oa * ob : 0);
      std::vector<std::vector<double>> bar_gem_ab_oc(run_offdiag_fx ? oa * ob : 0);
      std::vector<std::vector<double>> bar_gem_ab_co(run_offdiag_fx ? oa * ob : 0);
      std::vector<std::vector<double>> bar_ff_ab_dr(run_offdiag_fx ? oa * ob : 0);

      if (run_offdiag_fx) {
        for (std::size_t k = 0; k < oa * oa; ++k) {
          bar_gem_aa_obs[k].assign(n_mo * n_mo, 0.0);
          bar_gem_aa_oc[k].assign(oa_full * n_cabs, 0.0);
          bar_gem_aa_co[k].assign(n_cabs * oa_full, 0.0);
          bar_f2_aa_occ[k].assign(oa_full * oa_full, 0.0);
        }
        for (std::size_t k = 0; k < ob * ob; ++k) {
          bar_gem_bb_obs[k].assign(n_mo * n_mo, 0.0);
          bar_gem_bb_oc[k].assign(ob_full * n_cabs, 0.0);
          bar_gem_bb_co[k].assign(n_cabs * ob_full, 0.0);
          bar_f2_bb_occ[k].assign(ob_full * ob_full, 0.0);
        }
        for (std::size_t k = 0; k < oa * ob; ++k) {
          bar_gem_ab_obs[k].assign(n_mo * n_mo, 0.0);
          bar_gem_ab_oc[k].assign(oa_full * n_cabs, 0.0);
          bar_gem_ab_co[k].assign(n_cabs * ob_full, 0.0);
          bar_ff_ab_dr[k].assign(n_ri * n_ri, 0.0);
        }
        auto orient_ss_gem = [&](bool is_alpha, std::size_t p, std::size_t q,
                                 std::vector<double>& out_obs, std::vector<double>& out_oc,
                                 std::vector<double>& out_co) {
          const std::size_t o = is_alpha ? oa : ob;
          const std::size_t o_full = is_alpha ? oa_full : ob_full;
          const auto& g_obs = is_alpha ? gem_aa_obs : gem_bb_obs;
          const auto& g_oc = is_alpha ? gem_aa_oc : gem_bb_oc;
          const auto& g_co = is_alpha ? gem_aa_co : gem_bb_co;
          if (p < q) {
            const std::size_t pid = p * o + q;
            out_obs = g_obs[pid];
            out_oc = g_oc[pid];
            out_co = g_co[pid];
          } else {
            const std::size_t pid = q * o + p;
            out_obs.assign(n_mo * n_mo, 0.0);
            for (std::size_t r = 0; r < n_mo; ++r)
              for (std::size_t s = 0; s < n_mo; ++s)
                out_obs[r * n_mo + s] = g_obs[pid][s * n_mo + r];
            out_oc.assign(o_full * n_cabs, 0.0);
            out_co.assign(n_cabs * o_full, 0.0);
            for (std::size_t m = 0; m < o_full; ++m)
              for (std::size_t x = 0; x < n_cabs; ++x) {
                out_oc[m * n_cabs + x] = g_co[pid][x * o_full + m];
                out_co[x * o_full + m] = g_oc[pid][m * n_cabs + x];
              }
          }
        };
        auto scatter_ss_gem = [&](bool is_alpha, std::size_t p, std::size_t q, const double* b_obs,
                                  const double* b_oc, const double* b_co) {
          const std::size_t o = is_alpha ? oa : ob;
          const std::size_t o_full = is_alpha ? oa_full : ob_full;
          auto& bg_obs = is_alpha ? bar_gem_aa_obs : bar_gem_bb_obs;
          auto& bg_oc = is_alpha ? bar_gem_aa_oc : bar_gem_bb_oc;
          auto& bg_co = is_alpha ? bar_gem_aa_co : bar_gem_bb_co;
          if (p < q) {
            const std::size_t pid = p * o + q;
            for (std::size_t k = 0; k < n_mo * n_mo; ++k) bg_obs[pid][k] += b_obs[k];
            for (std::size_t k = 0; k < o_full * n_cabs; ++k) bg_oc[pid][k] += b_oc[k];
            for (std::size_t k = 0; k < n_cabs * o_full; ++k) bg_co[pid][k] += b_co[k];
          } else {
            const std::size_t pid = q * o + p;
            for (std::size_t r = 0; r < n_mo; ++r)
              for (std::size_t s = 0; s < n_mo; ++s)
                bg_obs[pid][s * n_mo + r] += b_obs[r * n_mo + s];
            for (std::size_t m = 0; m < o_full; ++m)
              for (std::size_t x = 0; x < n_cabs; ++x) {
                bg_co[pid][x * o_full + m] += b_oc[m * n_cabs + x];
                bg_oc[pid][m * n_cabs + x] += b_co[x * o_full + m];
              }
          }
        };
        auto pb_ss_offdiag_fx = [&](bool is_alpha) {
          const std::size_t o = is_alpha ? oa : ob;
          const std::size_t o_full = is_alpha ? oa_full : ob_full;
          if (o < 3) return;
          const auto& act_occ = is_alpha ? active_occ_a : active_occ_b;
          const auto& foo = is_alpha ? g.foo_a : g.foo_b;
          const auto& wp = is_alpha ? w_pair_aa : w_pair_bb;
          const auto& f2_cache = is_alpha ? f2_aa_occ : f2_bb_occ;
          const auto& w_occ = is_alpha ? rev.w_unc_occ_a : rev.w_unc_occ_b;
          auto& bfoo = is_alpha ? bar_foo_a : bar_foo_b;
          auto& bwp = is_alpha ? bar_w_pair_aa : bar_w_pair_bb;
          auto& bf2 = is_alpha ? bar_f2_aa_occ : bar_f2_bb_occ;
          std::vector<double> gk_obs, gk_oc, gk_co, gi_obs, gi_oc, gi_co;
          for (std::size_t i = 0; i < o; ++i) {
            const std::size_t ifull = act_occ[i];
            for (std::size_t k = i + 1; k < o; ++k) {
              const std::size_t kfull = act_occ[k];
              const double f_ik = foo[i * o + k];
              if (f_ik == 0.0) continue;
              for (std::size_t j = 0; j < o; ++j) {
                if (j == i || j == k) continue;
                const double bar_e = 0.25 * w_occ[i] + 0.25 * w_occ[k] + 0.50 * w_occ[j];
                if (bar_e == 0.0) continue;
                const std::size_t jfull = act_occ[j];
                const std::size_t pid_ij = std::min(i, j) * o + std::max(i, j);
                const std::size_t pid_kj = std::min(k, j) * o + std::max(k, j);
                const double w_ij = wp[pid_ij], w_kj = wp[pid_kj];
                if (w_ij == 0.0 || w_kj == 0.0) continue;
                orient_ss_gem(is_alpha, k, j, gk_obs, gk_oc, gk_co);
                orient_ss_gem(is_alpha, i, j, gi_obs, gi_oc, gi_co);
                const double f2_kj_ij = (k < j) ? f2_cache[pid_kj][ifull * o_full + jfull]
                                                : f2_cache[pid_kj][jfull * o_full + ifull];
                const double f2_ij_kj = (i < j) ? f2_cache[pid_ij][kfull * o_full + jfull]
                                                : f2_cache[pid_ij][jfull * o_full + kfull];
                const double f2_kj_ji = (k < j) ? f2_cache[pid_kj][jfull * o_full + ifull]
                                                : f2_cache[pid_kj][ifull * o_full + jfull];
                const double f2_ij_jk = (i < j) ? f2_cache[pid_ij][jfull * o_full + kfull]
                                                : f2_cache[pid_ij][kfull * o_full + jfull];
                const double f2_dir = 0.5 * (f2_kj_ij + f2_ij_kj);
                const double f2_exch = 0.5 * (f2_kj_ji + f2_ij_jk);
                ulf12_aot::uhf_f12_offdiag_fx_ss_vjp_Inputs fvin{};
                fvin.bar_energy = &bar_e;
                fvin.f2_dir = &f2_dir;
                fvin.f2_exch = &f2_exch;
                fvin.f_ik = &f_ik;
                fvin.gem_ij_co = gi_co.data();
                fvin.gem_ij_obs = gi_obs.data();
                fvin.gem_ij_oc = gi_oc.data();
                fvin.gem_kj_co = gk_co.data();
                fvin.gem_kj_obs = gk_obs.data();
                fvin.gem_kj_oc = gk_oc.data();
                fvin.w_ij = &w_ij;
                fvin.w_kj = &w_kj;
                const auto fvout = ulf12_aot::run_uhf_f12_offdiag_fx_ss_vjp_cpu(
                    n_mo, o_full, 1, n_cabs, 1, 1, fvin, ulf12_arena.data(), ulf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                corr_work += ulf12_aot::uhf_f12_offdiag_fx_ss_vjp_contraction_work(n_mo, o_full, 1,
                                                                                   n_cabs, 1, 1);
                bfoo[i * o + k] += fvout.bar_f_ik[0];
                bwp[pid_ij] += fvout.bar_w_ij[0];
                bwp[pid_kj] += fvout.bar_w_kj[0];
                const double bd = 0.5 * fvout.bar_f2_dir[0];
                const double bx = 0.5 * fvout.bar_f2_exch[0];
                if (k < j) {
                  bf2[pid_kj][ifull * o_full + jfull] += bd;
                  bf2[pid_kj][jfull * o_full + ifull] += bx;
                } else {
                  bf2[pid_kj][jfull * o_full + ifull] += bd;
                  bf2[pid_kj][ifull * o_full + jfull] += bx;
                }
                if (i < j) {
                  bf2[pid_ij][kfull * o_full + jfull] += bd;
                  bf2[pid_ij][jfull * o_full + kfull] += bx;
                } else {
                  bf2[pid_ij][jfull * o_full + kfull] += bd;
                  bf2[pid_ij][kfull * o_full + jfull] += bx;
                }
                scatter_ss_gem(is_alpha, k, j, fvout.bar_gem_kj_obs, fvout.bar_gem_kj_oc,
                               fvout.bar_gem_kj_co);
                scatter_ss_gem(is_alpha, i, j, fvout.bar_gem_ij_obs, fvout.bar_gem_ij_oc,
                               fvout.bar_gem_ij_co);
              }
            }
          }
        };
        if (loc_a) pb_ss_offdiag_fx(true);
        if (loc_b) pb_ss_offdiag_fx(false);

        auto accum_bar_w_ab_ket = [&](std::size_t ifull, std::size_t jfull,
                                      const std::vector<double>& ff_mat, double coeff) {
          // d/dS_ab [ coeff * sum_{p,q} 0.125 * S[p,jfull] * S[ifull,q] * ff[p,q] ]
          for (std::size_t p = 0; p < n_ri; ++p) {
            double acc_pj = 0.0;
            for (std::size_t q = 0; q < n_ri; ++q) {
              const double fval = ff_mat[p * n_ri + q];
              acc_pj += cross_rot[ifull * n_ri + q] * fval;
              cot_rot.bar_cross_overlap[ifull * n_ri + q] +=
                  0.125 * coeff * cross_rot[p * n_ri + jfull] * fval;
            }
            cot_rot.bar_cross_overlap[p * n_ri + jfull] += 0.125 * coeff * acc_pj;
          }
        };
        if (loc_a && oa >= 2 && ob >= 1) {
          for (std::size_t i = 0; i < oa; ++i) {
            for (std::size_t k = i + 1; k < oa; ++k) {
              const double f_ik = g.foo_a[i * oa + k];
              if (f_ik == 0.0) continue;
              for (std::size_t j = 0; j < ob; ++j) {
                const double bar_e = 0.25 * rev.w_unc_occ_a[i] + 0.25 * rev.w_unc_occ_a[k] +
                                     0.50 * rev.w_unc_occ_b[j];
                if (bar_e == 0.0) continue;
                const std::size_t pid1 = k * ob + j, pid2 = i * ob + j;
                const double w1 = w_pair_ab[pid1], w2 = w_pair_ab[pid2];
                if (w1 == 0.0 || w2 == 0.0) continue;
                const auto w_kj = build_w_ab_ket(active_occ_a[k], active_occ_b[j]);
                const auto w_ij = build_w_ab_ket(active_occ_a[i], active_occ_b[j]);
                const double f2_ab =
                    0.5 * (dot_mat(w_kj, ff_ab_dr[pid2]) + dot_mat(w_ij, ff_ab_dr[pid1]));
                ulf12_aot::uhf_f12_offdiag_fx_ab_vjp_Inputs fvin{};
                fvin.bar_energy = &bar_e;
                fvin.f2_ab = &f2_ab;
                fvin.f_off = &f_ik;
                fvin.gem_1_co = gem_ab_co[pid1].data();
                fvin.gem_1_obs = gem_ab_obs[pid1].data();
                fvin.gem_1_oc = gem_ab_oc[pid1].data();
                fvin.gem_2_co = gem_ab_co[pid2].data();
                fvin.gem_2_obs = gem_ab_obs[pid2].data();
                fvin.gem_2_oc = gem_ab_oc[pid2].data();
                fvin.w_1 = &w1;
                fvin.w_2 = &w2;
                const auto fvout = ulf12_aot::run_uhf_f12_offdiag_fx_ab_vjp_cpu(
                    n_mo, oa_full, ob_full, n_cabs, 1, 1, fvin, ulf12_arena.data(),
                    ulf12_arena.size(), &detail::dispatch_smooth_gemm);
                corr_work += ulf12_aot::uhf_f12_offdiag_fx_ab_vjp_contraction_work(
                    n_mo, oa_full, ob_full, n_cabs, 1, 1);
                bar_foo_a[i * oa + k] += fvout.bar_f_off[0];
                bar_w_pair_ab[pid1] += fvout.bar_w_1[0];
                bar_w_pair_ab[pid2] += fvout.bar_w_2[0];
                const double bf2 = 0.5 * fvout.bar_f2_ab[0];
                for (std::size_t q = 0; q < n_ri * n_ri; ++q) {
                  bar_ff_ab_dr[pid2][q] += bf2 * w_kj[q];
                  bar_ff_ab_dr[pid1][q] += bf2 * w_ij[q];
                }
                accum_bar_w_ab_ket(active_occ_a[k], active_occ_b[j], ff_ab_dr[pid2], bf2);
                accum_bar_w_ab_ket(active_occ_a[i], active_occ_b[j], ff_ab_dr[pid1], bf2);
                for (std::size_t q = 0; q < n_mo * n_mo; ++q) {
                  bar_gem_ab_obs[pid1][q] += fvout.bar_gem_1_obs[q];
                  bar_gem_ab_obs[pid2][q] += fvout.bar_gem_2_obs[q];
                }
                for (std::size_t q = 0; q < oa_full * n_cabs; ++q) {
                  bar_gem_ab_oc[pid1][q] += fvout.bar_gem_1_oc[q];
                  bar_gem_ab_oc[pid2][q] += fvout.bar_gem_2_oc[q];
                }
                for (std::size_t q = 0; q < n_cabs * ob_full; ++q) {
                  bar_gem_ab_co[pid1][q] += fvout.bar_gem_1_co[q];
                  bar_gem_ab_co[pid2][q] += fvout.bar_gem_2_co[q];
                }
              }
            }
          }
        }
        if (loc_b && oa >= 1 && ob >= 2) {
          for (std::size_t j = 0; j < ob; ++j) {
            for (std::size_t l = j + 1; l < ob; ++l) {
              const double f_jl = g.foo_b[j * ob + l];
              if (f_jl == 0.0) continue;
              for (std::size_t i = 0; i < oa; ++i) {
                const double bar_e = 0.25 * rev.w_unc_occ_b[j] + 0.25 * rev.w_unc_occ_b[l] +
                                     0.50 * rev.w_unc_occ_a[i];
                if (bar_e == 0.0) continue;
                const std::size_t pid1 = i * ob + l, pid2 = i * ob + j;
                const double w1 = w_pair_ab[pid1], w2 = w_pair_ab[pid2];
                if (w1 == 0.0 || w2 == 0.0) continue;
                const auto w_il = build_w_ab_ket(active_occ_a[i], active_occ_b[l]);
                const auto w_ij = build_w_ab_ket(active_occ_a[i], active_occ_b[j]);
                const double f2_ab =
                    0.5 * (dot_mat(w_il, ff_ab_dr[pid2]) + dot_mat(w_ij, ff_ab_dr[pid1]));
                ulf12_aot::uhf_f12_offdiag_fx_ab_vjp_Inputs fvin{};
                fvin.bar_energy = &bar_e;
                fvin.f2_ab = &f2_ab;
                fvin.f_off = &f_jl;
                fvin.gem_1_co = gem_ab_co[pid1].data();
                fvin.gem_1_obs = gem_ab_obs[pid1].data();
                fvin.gem_1_oc = gem_ab_oc[pid1].data();
                fvin.gem_2_co = gem_ab_co[pid2].data();
                fvin.gem_2_obs = gem_ab_obs[pid2].data();
                fvin.gem_2_oc = gem_ab_oc[pid2].data();
                fvin.w_1 = &w1;
                fvin.w_2 = &w2;
                const auto fvout = ulf12_aot::run_uhf_f12_offdiag_fx_ab_vjp_cpu(
                    n_mo, oa_full, ob_full, n_cabs, 1, 1, fvin, ulf12_arena.data(),
                    ulf12_arena.size(), &detail::dispatch_smooth_gemm);
                corr_work += ulf12_aot::uhf_f12_offdiag_fx_ab_vjp_contraction_work(
                    n_mo, oa_full, ob_full, n_cabs, 1, 1);
                bar_foo_b[j * ob + l] += fvout.bar_f_off[0];
                bar_w_pair_ab[pid1] += fvout.bar_w_1[0];
                bar_w_pair_ab[pid2] += fvout.bar_w_2[0];
                const double bf2 = 0.5 * fvout.bar_f2_ab[0];
                for (std::size_t q = 0; q < n_ri * n_ri; ++q) {
                  bar_ff_ab_dr[pid2][q] += bf2 * w_il[q];
                  bar_ff_ab_dr[pid1][q] += bf2 * w_ij[q];
                }
                accum_bar_w_ab_ket(active_occ_a[i], active_occ_b[l], ff_ab_dr[pid2], bf2);
                accum_bar_w_ab_ket(active_occ_a[i], active_occ_b[j], ff_ab_dr[pid1], bf2);
                for (std::size_t q = 0; q < n_mo * n_mo; ++q) {
                  bar_gem_ab_obs[pid1][q] += fvout.bar_gem_1_obs[q];
                  bar_gem_ab_obs[pid2][q] += fvout.bar_gem_2_obs[q];
                }
                for (std::size_t q = 0; q < oa_full * n_cabs; ++q) {
                  bar_gem_ab_oc[pid1][q] += fvout.bar_gem_1_oc[q];
                  bar_gem_ab_oc[pid2][q] += fvout.bar_gem_2_oc[q];
                }
                for (std::size_t q = 0; q < n_cabs * ob_full; ++q) {
                  bar_gem_ab_co[pid1][q] += fvout.bar_gem_1_co[q];
                  bar_gem_ab_co[pid2][q] += fvout.bar_gem_2_co[q];
                }
              }
            }
          }
        }
      }

      // 10f. Pull back per-pair F12, V, C, g_loc, local fitting, and local CABS+.
      std::vector<double> bar_j_corr_extra(n_aux * n_aux, 0.0);
      std::vector<double> bar_j_kept_extra(metric_sub.truncated ? n_aux * n_aux : 0, 0.0);
      std::vector<double> bar_s_kept_extra(metric_sub.truncated ? n_aux * metric_sub.r_kept : 0,
                                           0.0);
      std::vector<double> bar_c_cabs_extra(n_ri_ao * n_cabs, 0.0);
      std::vector<double> bar_s_ri_extra(n_ri_ao * n_ri_ao, 0.0);

      auto any_nz = [](const std::vector<double>& v) {
        for (double x : v)
          if (x != 0.0) return true;
        return false;
      };
      auto pb_robust_slice = [&](std::size_t n_rows, std::size_t row_off, std::size_t n_cols,
                                 std::size_t col_off, const std::vector<double>& bar_m,
                                 const std::vector<double>& fit_i, const std::vector<double>& fit_j,
                                 const std::vector<double>& raw_i, const std::vector<double>& raw_j,
                                 const std::vector<double>& metric_op, std::vector<double>& bfit_i,
                                 std::vector<double>& bfit_j, std::vector<double>& braw_i,
                                 std::vector<double>& braw_j, std::vector<double>& bar_metric_op) {
        if (!any_nz(bar_m)) return;
        // Reuse pullback_robust_df_pair_matrix_uhf with 1-slice buffers (n_occ=1, idx=0).
        f12::detail::pullback_robust_df_pair_matrix_uhf(
            n_aux, 1, 1, n_ri, 0, 0, n_rows, row_off, n_cols, col_off, bar_m, fit_i, fit_j, raw_i,
            raw_j, metric_op, bfit_i, bfit_j, braw_i, braw_j, bar_metric_op, plan);
      };

      // Same-spin pairs pullback (alpha-alpha and beta-beta).
      auto pb_same_spin_pairs = [&](bool is_alpha) {
        const std::size_t o = is_alpha ? oa : ob;
        const std::size_t o_full = is_alpha ? oa_full : ob_full;
        const std::size_t v = is_alpha ? va : vb;
        if (o < 2 || v == 0) return;
        const auto& act_occ = is_alpha ? active_occ_a : active_occ_b;
        const auto& vir_idx = is_alpha ? vir_a_full : vir_b_full;
        const auto& eps_o = is_alpha ? eps_oa_diag : eps_ob_diag;
        const auto& eps_v = is_alpha ? eps_va : eps_vb;
        const auto& fock_ri = is_alpha ? fock_a_rot : fock_b_rot;
        const auto& exch_ri = is_alpha ? exch_a_rot : exch_b_rot;
        const auto& f_vc = is_alpha ? fa_vc : fb_vc;
        const auto& fit_glob = is_alpha ? fit_a_rot : fit_b_rot;
        const auto& rc_glob = is_alpha ? rc_a_rot : rc_b_rot;
        const auto& rf_glob = is_alpha ? rf_a_rot : rf_b_rot;
        const auto& rfs_glob = is_alpha ? rfs_a_rot : rfs_b_rot;
        const auto& rfg_glob = is_alpha ? rfg_a_rot : rfg_b_rot;
        const auto& rcm_glob = is_alpha ? rcm_a_rot : rcm_b_rot;
        const auto& fit_obs = is_alpha ? fit_obs_a_rot : fit_obs_b_rot;
        const auto& raw_obs = is_alpha ? raw_obs_a_rot : raw_obs_b_rot;
        const auto& w_pair = is_alpha ? w_pair_aa : w_pair_bb;
        const auto& g_loc = is_alpha ? g_loc_aa : g_loc_bb;
        const auto& c_ss = is_alpha ? c_aa : c_bb;
        const auto& slices = is_alpha ? slices_aa : slices_bb;
        const auto& e_unc = is_alpha ? e_unc_aa : e_unc_bb;
        const auto& w_unc_occ = is_alpha ? rev.w_unc_occ_a : rev.w_unc_occ_b;
        auto& bar_wp = is_alpha ? bar_w_pair_aa : bar_w_pair_bb;
        auto& bar_g_loc = is_alpha ? bar_g_loc_aa : bar_g_loc_bb;
        auto& bar_c_ss = is_alpha ? bar_c_aa : bar_c_bb;
        const auto& bar_v_ss = is_alpha ? rev.bar_v_aa_ext : rev.bar_v_bb_ext;
        const auto& bar_v_vo_ss = is_alpha ? rev.bar_v_vo_aa_ext : rev.bar_v_vo_bb_ext;
        auto& bfoo = is_alpha ? bar_foo_a : bar_foo_b;
        auto& bev = is_alpha ? bar_eps_va : bar_eps_vb;
        auto& bd_atom = is_alpha ? bar_d_atom_a : bar_d_atom_b;
        auto& bfock_ri = is_alpha ? cot_rot.bar_fock_alpha : cot_rot.bar_fock_beta;
        auto& bexch_ri = is_alpha ? cot_rot.bar_exchange_alpha : cot_rot.bar_exchange_beta;
        auto& bfit_all = is_alpha ? cot_rot.bar_fit_corr_alpha : cot_rot.bar_fit_corr_beta;
        auto& brc_all = is_alpha ? cot_rot.bar_raw_coul_corr_alpha : cot_rot.bar_raw_coul_corr_beta;
        auto& brf_all = is_alpha ? cot_rot.bar_raw_f12_alpha : cot_rot.bar_raw_f12_beta;
        auto& brfs_all = is_alpha ? cot_rot.bar_raw_f12_sq_alpha : cot_rot.bar_raw_f12_sq_beta;
        auto& brfg_all =
            is_alpha ? cot_rot.bar_raw_f12_over_r_alpha : cot_rot.bar_raw_f12_over_r_beta;
        auto& brcm_all = is_alpha ? cot_rot.bar_raw_comm_alpha : cot_rot.bar_raw_comm_beta;
        auto& bfit_obs = is_alpha ? cot_rot.bar_fit_coul_obs_alpha : cot_rot.bar_fit_coul_obs_beta;
        auto& braw_obs = is_alpha ? cot_rot.bar_raw_coul_obs_alpha : cot_rot.bar_raw_coul_obs_beta;

        std::vector<double> ss_arena;
        if (f12_active) {
          ss_arena.assign(same_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux),
                          0.0);
        }
        std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
        for (std::size_t i = 0; i < o; ++i) {
          const std::size_t ifull = act_occ[i];
          for (std::size_t j = i + 1; j < o; ++j) {
            const std::size_t jfull = act_occ[j];
            const std::size_t pid = i * o + j;
            const std::size_t pid_ji = j * o + i;
            const double wp = w_pair[pid];
            const double w_u_raw = 0.5 * (w_unc_occ[i] + w_unc_occ[j]);
            const double w_u = f12_active ? (wp * w_u_raw) : 0.0;
            if (f12_active && w_u_raw != 0.0) {
              bar_wp[pid] += w_u_raw * e_unc[pid];
            }

            // Pull back -w_u * e_c_diag into bar_g_loc, bar_c_ss, bfoo, bev.
            if (w_u != 0.0) {
              for (std::size_t a = 0; a < v; ++a) {
                for (std::size_t b = 0; b < v; ++b) {
                  const std::size_t idx = (pid * v + a) * v + b;
                  const double gv = g_loc[idx];
                  const double cv = c_ss[idx];
                  const double gap = eps_v[a] + eps_v[b] - eps_o[i] - eps_o[j];
                  const double inv_g = 1.0 / gap;
                  bar_g_loc[idx] += w_u * cv * inv_g;
                  bar_c_ss[idx] += w_u * (gv + cv) * inv_g;
                  const double bgap =
                      -0.5 * w_u * ((gv + cv) * (gv + cv) - gv * gv) * inv_g * inv_g;
                  bev[a] += bgap;
                  bev[b] += bgap;
                  bfoo[i * o + i] -= bgap;
                  bfoo[j * o + j] -= bgap;
                }
              }
            }

            UhfPairLocalCotangents bc(n_aux * n_ri);
            const auto& fit_i = slices[pid].fit_i.empty() ? fit_glob[ifull] : slices[pid].fit_i;
            const auto& fit_j = slices[pid].fit_j.empty() ? fit_glob[jfull] : slices[pid].fit_j;
            const auto& rc_j = slices[pid].rc_j.empty() ? rc_glob[jfull] : slices[pid].rc_j;
            if (options.enable_local_fitting) {
              std::vector<double> bg_raw(v * v, 0.0);
              for (std::size_t a = 0; a < v; ++a) {
                for (std::size_t b = 0; b < v; ++b) {
                  const double bas =
                      bar_g_loc[(pid * v + a) * v + b] - bar_g_loc[(pid_ji * v + a) * v + b];
                  bg_raw[a * v + b] += bas;
                  bg_raw[b * v + a] -= bas;
                }
              }
              if (any_nz(bg_raw)) {
                pullback_pair_g_loc_raw(n_aux, n_ri, v, o_full, v, o_full, fit_i, rc_j, bg_raw,
                                        bc.bar_fit_i, bc.bar_rc_j, plan);
              }
            } else {
              auto& bgoovv = is_alpha ? rev.bg.bar_goovv_aa : rev.bg.bar_goovv_bb;
              for (std::size_t ab = 0; ab < v * v; ++ab) {
                bgoovv[pid * v * v + ab] += bar_g_loc[pid * v * v + ab];
                bgoovv[pid_ji * v * v + ab] += bar_g_loc[pid_ji * v * v + ab];
              }
            }

            if (f12_active) {
              const auto& rf_i = slices[pid].rf_i.empty() ? rf_glob[ifull] : slices[pid].rf_i;
              const auto& rf_j = slices[pid].rf_j.empty() ? rf_glob[jfull] : slices[pid].rf_j;
              const auto& rfs_i = slices[pid].rfs_i.empty() ? rfs_glob[ifull] : slices[pid].rfs_i;
              const auto& rfs_j = slices[pid].rfs_j.empty() ? rfs_glob[jfull] : slices[pid].rfs_j;
              const auto& rfg_i = slices[pid].rfg_i.empty() ? rfg_glob[ifull] : slices[pid].rfg_i;
              const auto& rfg_j = slices[pid].rfg_j.empty() ? rfg_glob[jfull] : slices[pid].rfg_j;
              const auto& rcm_i = slices[pid].rcm_i.empty() ? rcm_glob[ifull] : slices[pid].rcm_i;
              const auto& rcm_j = slices[pid].rcm_j.empty() ? rcm_glob[jfull] : slices[pid].rcm_j;

              // 1) Uncoupled 3C(FIX) VJP.
              if (w_u != 0.0) {
                std::fill(sel_i.begin(), sel_i.end(), 0.0);
                std::fill(sel_j.begin(), sel_j.end(), 0.0);
                sel_i[ifull] = 1.0;
                sel_j[jfull] = 1.0;
                const double zero = 0.0;
                same_aot::mp2_f12_same_spin_vjp_Inputs vin{};
                vin.bar_ordinary_pair_energy = &zero;
                vin.bar_pair_energy = &w_u;
                vin.exchange = exch_ri.data();
                vin.fit_i = fit_i.data();
                vin.fit_j = fit_j.data();
                vin.fock = fock_ri.data();
                vin.metric_double_commutator = state.metric_double_commutator.data();
                vin.metric_f12 = state.metric_f12.data();
                vin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
                vin.metric_f12_squared = state.metric_f12_squared.data();
                vin.raw_coulomb_j = rc_j.data();
                vin.raw_double_commutator_i = rcm_i.data();
                vin.raw_double_commutator_j = rcm_j.data();
                vin.raw_f12_i = rf_i.data();
                vin.raw_f12_j = rf_j.data();
                vin.raw_f12_over_coulomb_i = rfg_i.data();
                vin.raw_f12_over_coulomb_j = rfg_j.data();
                vin.raw_f12_squared_i = rfs_i.data();
                vin.raw_f12_squared_j = rfs_j.data();
                vin.select_i = sel_i.data();
                vin.select_j = sel_j.data();
                const auto vout = same_aot::run_mp2_f12_same_spin_vjp_cpu(
                    o_full, v, n_cabs, n_aux, vin, ss_arena.data(), ss_arena.size(),
                    &f12::detail::dispatch_uccsd_pair_gemm);
                corr_work +=
                    same_aot::mp2_f12_same_spin_vjp_contraction_work(o_full, v, n_cabs, n_aux);
                for (std::size_t q = 0; q < n_ri * n_ri; ++q) {
                  bfock_ri[q] += vout.bar_fock[q];
                  bexch_ri[q] += vout.bar_exchange[q];
                }
                for (std::size_t q = 0; q < n_aux * n_ri; ++q) {
                  bc.bar_fit_i[q] += vout.bar_fit_i[q];
                  bc.bar_fit_j[q] += vout.bar_fit_j[q];
                  bc.bar_rc_j[q] += vout.bar_raw_coulomb_j[q];
                  bc.bar_rf_i[q] += vout.bar_raw_f12_i[q];
                  bc.bar_rf_j[q] += vout.bar_raw_f12_j[q];
                  bc.bar_rfs_i[q] += vout.bar_raw_f12_squared_i[q];
                  bc.bar_rfs_j[q] += vout.bar_raw_f12_squared_j[q];
                  bc.bar_rfg_i[q] += vout.bar_raw_f12_over_coulomb_i[q];
                  bc.bar_rfg_j[q] += vout.bar_raw_f12_over_coulomb_j[q];
                  bc.bar_rcm_i[q] += vout.bar_raw_double_commutator_i[q];
                  bc.bar_rcm_j[q] += vout.bar_raw_double_commutator_j[q];
                }
                for (std::size_t q = 0; q < n_aux * n_aux; ++q) {
                  cot_rot.bar_metric_f12[q] += vout.bar_metric_f12[q];
                  cot_rot.bar_metric_f12_sq[q] += vout.bar_metric_f12_squared[q];
                  cot_rot.bar_metric_f12_over_r[q] += vout.bar_metric_f12_over_coulomb[q];
                  cot_rot.bar_metric_comm[q] += vout.bar_metric_double_commutator[q];
                }
              }

              // 2) C_vv pullback.
              std::vector<double> bc_raw(v * v, 0.0);
              for (std::size_t a = 0; a < v; ++a) {
                for (std::size_t b = 0; b < v; ++b) {
                  const double bas =
                      bar_c_ss[(pid * v + a) * v + b] - bar_c_ss[(pid_ji * v + a) * v + b];
                  bc_raw[a * v + b] += 0.25 * bas;
                  bc_raw[b * v + a] -= 0.25 * bas;
                }
              }
              if (any_nz(bc_raw)) {
                const auto f_vc_raw = f12::detail::build_robust_df_pair_matrix_uhf(
                    n_aux, n_ri, v, o_full, n_cabs, n_mo, fit_i, fit_j, rf_i, rf_j,
                    state.metric_f12, plan);
                const auto f_cv_raw = f12::detail::build_robust_df_pair_matrix_uhf(
                    n_aux, n_ri, n_cabs, n_mo, v, o_full, fit_i, fit_j, rf_i, rf_j,
                    state.metric_f12, plan);
                std::vector<double> bar_fvc_raw(v * n_cabs, 0.0), bar_fcv_raw(n_cabs * v, 0.0);
                std::vector<double> bar_fvc_fock(v * n_cabs, 0.0);
                tensor::cpu_gemm('N', 'N', v, n_cabs, v, bc_raw.data(), f_vc.data(),
                                 bar_fvc_raw.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('T', 'N', v, n_cabs, v, bc_raw.data(), f_vc_raw.data(),
                                 bar_fvc_fock.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', v, n_cabs, v, bc_raw.data(), f_cv_raw.data(),
                                 bar_fvc_fock.data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('T', 'N', n_cabs, v, v, f_vc.data(), bc_raw.data(),
                                 bar_fcv_raw.data(), 1.0, 0.0, plan);
                for (std::size_t a = 0; a < v; ++a)
                  for (std::size_t x = 0; x < n_cabs; ++x)
                    bfock_ri[(o_full + a) * n_ri + n_mo + x] += bar_fvc_fock[a * n_cabs + x];
                pb_robust_slice(v, o_full, n_cabs, n_mo, bar_fvc_raw, fit_i, fit_j, rf_i, rf_j,
                                state.metric_f12, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rf_i,
                                bc.bar_rf_j, cot_rot.bar_metric_f12);
                pb_robust_slice(n_cabs, n_mo, v, o_full, bar_fcv_raw, fit_i, fit_j, rf_i, rf_j,
                                state.metric_f12, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rf_i,
                                bc.bar_rf_j, cot_rot.bar_metric_f12);
              }

              // 3) V_vv & V_vo pullback.
              std::vector<double> bv_pair(v * v, 0.0), bv_vo_pair(v * o, 0.0);
              for (std::size_t ab = 0; ab < v * v; ++ab)
                bv_pair[ab] = bar_v_ss[pid * v * v + ab] - bar_v_ss[pid_ji * v * v + ab];
              if (!bar_v_vo_ss.empty()) {
                for (std::size_t ak = 0; ak < v * o; ++ak)
                  bv_vo_pair[ak] = bar_v_vo_ss[pid * v * o + ak] - bar_v_vo_ss[pid_ji * v * o + ak];
              }
              std::vector<double> bar_g_obs_raw(n_mo * n_mo, 0.0);
              if (any_nz(bv_pair) || any_nz(bv_vo_pair)) {
                const auto g_obs_raw = f12::detail::build_robust_df_pair_matrix_uhf(
                    n_aux, n_ri, n_mo, 0, n_mo, 0, fit_i, fit_j, rf_i, rf_j, state.metric_f12,
                    plan);
                const auto fg_obs_raw = f12::detail::build_robust_df_pair_matrix_uhf(
                    n_aux, n_ri, n_mo, 0, n_mo, 0, fit_i, fit_j, rfg_i, rfg_j,
                    state.metric_f12_over_coulomb, plan);
                std::vector<double> g_obs_as(n_mo * n_mo, 0.0), bar_g_obs_as(n_mo * n_mo, 0.0);
                for (std::size_t p = 0; p < n_mo; ++p)
                  for (std::size_t q = 0; q < n_mo; ++q)
                    g_obs_as[p * n_mo + q] =
                        0.25 * (g_obs_raw[p * n_mo + q] - g_obs_raw[q * n_mo + p]);
                std::vector<double> bar_fg_obs_raw(n_mo * n_mo, 0.0);
                if (any_nz(bv_pair)) {
                  std::vector<double> fg_vv_as(v * v, 0.0), bfg_vv_as(v * v, 0.0);
                  for (std::size_t a = 0; a < v; ++a)
                    for (std::size_t b = 0; b < v; ++b)
                      fg_vv_as[a * v + b] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + (o_full + b)] -
                                                    fg_obs_raw[(o_full + b) * n_mo + (o_full + a)]);
                  pullback_uhf_v_from_dressed(
                      vir_idx, vir_idx, n_mo, n_aux, tile_v, g_obs_as, fg_vv_as, fit_obs, raw_obs,
                      bv_pair, bar_g_obs_as, bfg_vv_as, bfit_obs, braw_obs, vtile_arena, corr_work);
                  for (std::size_t a = 0; a < v; ++a)
                    for (std::size_t b = 0; b < v; ++b) {
                      bar_fg_obs_raw[(o_full + a) * n_mo + (o_full + b)] +=
                          0.25 * bfg_vv_as[a * v + b];
                      bar_fg_obs_raw[(o_full + b) * n_mo + (o_full + a)] -=
                          0.25 * bfg_vv_as[a * v + b];
                    }
                }
                if (any_nz(bv_vo_pair)) {
                  std::vector<double> fg_vo_as(v * o, 0.0), bfg_vo_as(v * o, 0.0);
                  for (std::size_t a = 0; a < v; ++a)
                    for (std::size_t k = 0; k < o; ++k)
                      fg_vo_as[a * o + k] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + act_occ[k]] -
                                                    fg_obs_raw[act_occ[k] * n_mo + (o_full + a)]);
                  pullback_uhf_v_from_dressed(vir_idx, act_occ, n_mo, n_aux, tile_v, g_obs_as,
                                              fg_vo_as, fit_obs, raw_obs, bv_vo_pair, bar_g_obs_as,
                                              bfg_vo_as, bfit_obs, braw_obs, vtile_arena,
                                              corr_work);
                  for (std::size_t a = 0; a < v; ++a)
                    for (std::size_t k = 0; k < o; ++k) {
                      bar_fg_obs_raw[(o_full + a) * n_mo + act_occ[k]] +=
                          0.25 * bfg_vo_as[a * o + k];
                      bar_fg_obs_raw[act_occ[k] * n_mo + (o_full + a)] -=
                          0.25 * bfg_vo_as[a * o + k];
                    }
                }
                for (std::size_t p = 0; p < n_mo; ++p)
                  for (std::size_t q = 0; q < n_mo; ++q) {
                    bar_g_obs_raw[p * n_mo + q] += 0.25 * bar_g_obs_as[p * n_mo + q];
                    bar_g_obs_raw[q * n_mo + p] -= 0.25 * bar_g_obs_as[p * n_mo + q];
                  }
                pb_robust_slice(n_mo, 0, n_mo, 0, bar_fg_obs_raw, fit_i, fit_j, rfg_i, rfg_j,
                                state.metric_f12_over_coulomb, bc.bar_fit_i, bc.bar_fit_j,
                                bc.bar_rfg_i, bc.bar_rfg_j, cot_rot.bar_metric_f12_over_r);
              }
              if (run_offdiag_fx) {
                const auto& bg_obs = is_alpha ? bar_gem_aa_obs[pid] : bar_gem_bb_obs[pid];
                const auto& bg_oc = is_alpha ? bar_gem_aa_oc[pid] : bar_gem_bb_oc[pid];
                const auto& bg_co = is_alpha ? bar_gem_aa_co[pid] : bar_gem_bb_co[pid];
                const auto& bf2 = is_alpha ? bar_f2_aa_occ[pid] : bar_f2_bb_occ[pid];
                for (std::size_t q = 0; q < n_mo * n_mo; ++q) bar_g_obs_raw[q] += bg_obs[q];
                pb_robust_slice(o_full, 0, n_cabs, n_mo, bg_oc, fit_i, fit_j, rf_i, rf_j,
                                state.metric_f12, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rf_i,
                                bc.bar_rf_j, cot_rot.bar_metric_f12);
                pb_robust_slice(n_cabs, n_mo, o_full, 0, bg_co, fit_i, fit_j, rf_i, rf_j,
                                state.metric_f12, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rf_i,
                                bc.bar_rf_j, cot_rot.bar_metric_f12);
                pb_robust_slice(o_full, 0, o_full, 0, bf2, fit_i, fit_j, rfs_i, rfs_j,
                                state.metric_f12_squared, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rfs_i,
                                bc.bar_rfs_j, cot_rot.bar_metric_f12_sq);
              }
              pb_robust_slice(n_mo, 0, n_mo, 0, bar_g_obs_raw, fit_i, fit_j, rf_i, rf_j,
                              state.metric_f12, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rf_i,
                              bc.bar_rf_j, cot_rot.bar_metric_f12);
            }

            pullback_uhf_pair_local_slices(
                slices[pid], bc, n_aux, n_mo, n_cabs, o_full, o_full, ifull, jfull,
                session.corr_coulomb_metric(), metric_sub, aux_atoms, options.fit_gamma, c_cabs,
                session.s_ri(), n_ri_ao, ri_atoms, rc_glob[ifull], rc_glob[jfull],
                f12_active ? rf_glob[ifull] : rc_glob[ifull],
                f12_active ? rf_glob[jfull] : rc_glob[jfull],
                f12_active ? rfs_glob[ifull] : rc_glob[ifull],
                f12_active ? rfs_glob[jfull] : rc_glob[jfull],
                f12_active ? rfg_glob[ifull] : rc_glob[ifull],
                f12_active ? rfg_glob[jfull] : rc_glob[jfull],
                f12_active ? rcm_glob[ifull] : rc_glob[ifull],
                f12_active ? rcm_glob[jfull] : rc_glob[jfull], bfit_all, bfit_all, brc_all, brc_all,
                brf_all, brf_all, brfs_all, brfs_all, brfg_all, brfg_all, brcm_all, brcm_all,
                bar_j_corr_extra, bar_j_kept_extra, bar_s_kept_extra, bar_c_cabs_extra,
                bar_s_ri_extra, bd_atom.data() + i * n_atoms, bd_atom.data() + j * n_atoms,
                lf12_arena, plan, corr_work);
          }
        }
      };
      pb_same_spin_pairs(true);
      pb_same_spin_pairs(false);

      // Opposite-spin pairs pullback (alpha-beta).
      {
        std::vector<double> opp_arena;
        if (f12_active && oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
          opp_arena.assign(
              opp_aot::mp2_f12_opp_spin_vjp_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux),
              0.0);
        }
        std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
        for (std::size_t i = 0; i < oa; ++i) {
          const std::size_t ifull = active_occ_a[i];
          for (std::size_t j = 0; j < ob; ++j) {
            const std::size_t jfull = active_occ_b[j];
            const std::size_t pid = i * ob + j;
            const double wp = w_pair_ab[pid];
            const double w_u_raw = 0.5 * (rev.w_unc_occ_a[i] + rev.w_unc_occ_b[j]);
            const double w_u = (f12_active && va > 0 && vb > 0) ? (wp * w_u_raw) : 0.0;
            if (f12_active && w_u_raw != 0.0) {
              bar_w_pair_ab[pid] += w_u_raw * e_unc_ab[pid];
            }
            if (w_u != 0.0) {
              for (std::size_t a = 0; a < va; ++a) {
                for (std::size_t b = 0; b < vb; ++b) {
                  const std::size_t idx = (pid * va + a) * vb + b;
                  const double gv = g_loc_ab[idx];
                  const double cv = c_ab[idx];
                  const double gap = eps_va[a] + eps_vb[b] - eps_oa_diag[i] - eps_ob_diag[j];
                  const double inv_g = 1.0 / gap;
                  bar_g_loc_ab[idx] += 2.0 * w_u * cv * inv_g;
                  bar_c_ab[idx] += 2.0 * w_u * (gv + cv) * inv_g;
                  const double bgap = -w_u * ((gv + cv) * (gv + cv) - gv * gv) * inv_g * inv_g;
                  bar_eps_va[a] += bgap;
                  bar_eps_vb[b] += bgap;
                  bar_foo_a[i * oa + i] -= bgap;
                  bar_foo_b[j * ob + j] -= bgap;
                }
              }
            }

            UhfPairLocalCotangents bc(n_aux * n_ri);
            const auto& fit_i =
                slices_ab[pid].fit_i.empty() ? fit_a_rot[ifull] : slices_ab[pid].fit_i;
            const auto& fit_j =
                slices_ab[pid].fit_j.empty() ? fit_b_rot[jfull] : slices_ab[pid].fit_j;
            const auto& rc_j = slices_ab[pid].rc_j.empty() ? rc_b_rot[jfull] : slices_ab[pid].rc_j;
            if (options.enable_local_fitting && va > 0 && vb > 0) {
              std::vector<double> bg_pair(bar_g_loc_ab.begin() + pid * va * vb,
                                          bar_g_loc_ab.begin() + (pid + 1) * va * vb);
              if (any_nz(bg_pair)) {
                pullback_pair_g_loc_raw(n_aux, n_ri, va, oa_full, vb, ob_full, fit_i, rc_j, bg_pair,
                                        bc.bar_fit_i, bc.bar_rc_j, plan);
              }
            } else {
              for (std::size_t ab = 0; ab < va * vb; ++ab)
                rev.bg.bar_goovv_ab[pid * va * vb + ab] += bar_g_loc_ab[pid * va * vb + ab];
            }

            if (f12_active && va > 0 && vb > 0) {
              const auto& rf_i =
                  slices_ab[pid].rf_i.empty() ? rf_a_rot[ifull] : slices_ab[pid].rf_i;
              const auto& rf_j =
                  slices_ab[pid].rf_j.empty() ? rf_b_rot[jfull] : slices_ab[pid].rf_j;
              const auto& rfs_i =
                  slices_ab[pid].rfs_i.empty() ? rfs_a_rot[ifull] : slices_ab[pid].rfs_i;
              const auto& rfs_j =
                  slices_ab[pid].rfs_j.empty() ? rfs_b_rot[jfull] : slices_ab[pid].rfs_j;
              const auto& rfg_i =
                  slices_ab[pid].rfg_i.empty() ? rfg_a_rot[ifull] : slices_ab[pid].rfg_i;
              const auto& rfg_j =
                  slices_ab[pid].rfg_j.empty() ? rfg_b_rot[jfull] : slices_ab[pid].rfg_j;
              const auto& rcm_i =
                  slices_ab[pid].rcm_i.empty() ? rcm_a_rot[ifull] : slices_ab[pid].rcm_i;
              const auto& rcm_j =
                  slices_ab[pid].rcm_j.empty() ? rcm_b_rot[jfull] : slices_ab[pid].rcm_j;

              if (w_u != 0.0) {
                std::fill(sel_i.begin(), sel_i.end(), 0.0);
                std::fill(sel_j.begin(), sel_j.end(), 0.0);
                sel_i[ifull] = 1.0;
                sel_j[jfull] = 1.0;
                const double zero = 0.0;
                opp_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
                vin.bar_ordinary_pair_energy = &zero;
                vin.bar_pair_energy = &w_u;
                vin.cross_overlap = cross_rot.data();
                vin.exchange_alpha = exch_a_rot.data();
                vin.exchange_beta = exch_b_rot.data();
                vin.fit_i_alpha = fit_i.data();
                vin.fit_j_beta = fit_j.data();
                vin.fock_alpha = fock_a_rot.data();
                vin.fock_beta = fock_b_rot.data();
                vin.metric_double_commutator = state.metric_double_commutator.data();
                vin.metric_geminal = state.metric_f12.data();
                vin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
                vin.metric_squared_geminal = state.metric_f12_squared.data();
                vin.raw_coulomb_j_beta = rc_j.data();
                vin.raw_double_commutator_i_alpha = rcm_i.data();
                vin.raw_double_commutator_j_beta = rcm_j.data();
                vin.raw_geminal_coulomb_i_alpha = rfg_i.data();
                vin.raw_geminal_coulomb_j_beta = rfg_j.data();
                vin.raw_geminal_i_alpha = rf_i.data();
                vin.raw_geminal_j_beta = rf_j.data();
                vin.raw_squared_geminal_i_alpha = rfs_i.data();
                vin.raw_squared_geminal_j_beta = rfs_j.data();
                vin.select_i = sel_i.data();
                vin.select_j = sel_j.data();
                const auto vout = opp_aot::run_mp2_f12_opp_spin_vjp_cpu(
                    oa_full, ob_full, n_mo, n_ri, n_aux, vin, opp_arena.data(), opp_arena.size(),
                    &f12::detail::dispatch_uccsd_pair_gemm);
                corr_work += opp_aot::mp2_f12_opp_spin_vjp_contraction_work(oa_full, ob_full, n_mo,
                                                                            n_ri, n_aux);
                for (std::size_t q = 0; q < n_ri * n_ri; ++q) {
                  cot_rot.bar_cross_overlap[q] += vout.bar_cross_overlap[q];
                  cot_rot.bar_fock_alpha[q] += vout.bar_fock_alpha[q];
                  cot_rot.bar_fock_beta[q] += vout.bar_fock_beta[q];
                  cot_rot.bar_exchange_alpha[q] += vout.bar_exchange_alpha[q];
                  cot_rot.bar_exchange_beta[q] += vout.bar_exchange_beta[q];
                }
                for (std::size_t q = 0; q < n_aux * n_ri; ++q) {
                  bc.bar_fit_i[q] += vout.bar_fit_i_alpha[q];
                  bc.bar_fit_j[q] += vout.bar_fit_j_beta[q];
                  bc.bar_rc_j[q] += vout.bar_raw_coulomb_j_beta[q];
                  bc.bar_rf_i[q] += vout.bar_raw_geminal_i_alpha[q];
                  bc.bar_rf_j[q] += vout.bar_raw_geminal_j_beta[q];
                  bc.bar_rfs_i[q] += vout.bar_raw_squared_geminal_i_alpha[q];
                  bc.bar_rfs_j[q] += vout.bar_raw_squared_geminal_j_beta[q];
                  bc.bar_rfg_i[q] += vout.bar_raw_geminal_coulomb_i_alpha[q];
                  bc.bar_rfg_j[q] += vout.bar_raw_geminal_coulomb_j_beta[q];
                  bc.bar_rcm_i[q] += vout.bar_raw_double_commutator_i_alpha[q];
                  bc.bar_rcm_j[q] += vout.bar_raw_double_commutator_j_beta[q];
                }
                for (std::size_t q = 0; q < n_aux * n_aux; ++q) {
                  cot_rot.bar_metric_f12[q] += vout.bar_metric_geminal[q];
                  cot_rot.bar_metric_f12_sq[q] += vout.bar_metric_squared_geminal[q];
                  cot_rot.bar_metric_f12_over_r[q] += vout.bar_metric_geminal_coulomb[q];
                  cot_rot.bar_metric_comm[q] += vout.bar_metric_double_commutator[q];
                }
              }

              // Pull back C_ab, V_ab, V_vo_ab, V_ov_ab, and offdiag_fx geminals.
              std::vector<double> bc_pair(bar_c_ab.begin() + pid * va * vb,
                                          bar_c_ab.begin() + (pid + 1) * va * vb);
              std::vector<double> bv_pair(rev.bar_v_ab_ext.begin() + pid * va * vb,
                                          rev.bar_v_ab_ext.begin() + (pid + 1) * va * vb);
              std::vector<double> bv_vo_pair(va * ob, 0.0), bv_ov_pair(oa * vb, 0.0);
              if (!rev.bar_v_vo_ab_ext.empty()) {
                std::copy_n(rev.bar_v_vo_ab_ext.data() + pid * va * ob, va * ob, bv_vo_pair.data());
              }
              if (!rev.bar_v_ov_ab_ext.empty()) {
                std::copy_n(rev.bar_v_ov_ab_ext.data() + pid * oa * vb, oa * vb, bv_ov_pair.data());
              }
              const bool need_f_dr =
                  any_nz(bc_pair) || any_nz(bv_pair) || any_nz(bv_vo_pair) || any_nz(bv_ov_pair) ||
                  (run_offdiag_fx && (any_nz(bar_gem_ab_obs[pid]) || any_nz(bar_gem_ab_oc[pid]) ||
                                      any_nz(bar_gem_ab_co[pid])));
              if (need_f_dr) {
                const auto f_raw_ri = f12::detail::build_robust_df_pair_matrix_uhf(
                    n_aux, n_ri, n_ri, 0, n_ri, 0, fit_i, fit_j, rf_i, rf_j, state.metric_f12,
                    plan);
                const auto f_dr = f12::detail::dress_opp_spin_ri(n_ri, f_raw_ri, cross_rot, plan);
                std::vector<double> bar_f_dr(n_ri * n_ri, 0.0);
                if (any_nz(bc_pair)) {
                  std::vector<double> f_vc(va * n_cabs, 0.0), f_cv(n_cabs * vb, 0.0);
                  for (std::size_t a = 0; a < va; ++a)
                    for (std::size_t x = 0; x < n_cabs; ++x)
                      f_vc[a * n_cabs + x] = f_dr[(oa_full + a) * n_ri + (n_mo + x)];
                  for (std::size_t x = 0; x < n_cabs; ++x)
                    for (std::size_t b = 0; b < vb; ++b)
                      f_cv[x * vb + b] = f_dr[(n_mo + x) * n_ri + (ob_full + b)];
                  std::vector<double> bar_fvc(va * n_cabs, 0.0), bar_fcv(n_cabs * vb, 0.0);
                  std::vector<double> bar_fbvc(vb * n_cabs, 0.0), bar_favc(va * n_cabs, 0.0);
                  tensor::cpu_gemm('N', 'N', va, n_cabs, vb, bc_pair.data(), fb_vc.data(),
                                   bar_fvc.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('T', 'N', vb, n_cabs, va, bc_pair.data(), f_vc.data(),
                                   bar_fbvc.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'T', va, n_cabs, vb, bc_pair.data(), f_cv.data(),
                                   bar_favc.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('T', 'N', n_cabs, vb, va, fa_vc.data(), bc_pair.data(),
                                   bar_fcv.data(), 1.0, 0.0, plan);
                  for (std::size_t a = 0; a < va; ++a)
                    for (std::size_t x = 0; x < n_cabs; ++x) {
                      bar_f_dr[(oa_full + a) * n_ri + n_mo + x] += bar_fvc[a * n_cabs + x];
                      cot_rot.bar_fock_alpha[(oa_full + a) * n_ri + n_mo + x] +=
                          bar_favc[a * n_cabs + x];
                    }
                  for (std::size_t x = 0; x < n_cabs; ++x)
                    for (std::size_t b = 0; b < vb; ++b) {
                      bar_f_dr[(n_mo + x) * n_ri + (ob_full + b)] += bar_fcv[x * vb + b];
                      cot_rot.bar_fock_beta[(ob_full + b) * n_ri + n_mo + x] +=
                          bar_fbvc[b * n_cabs + x];
                    }
                }
                if (any_nz(bv_pair) || any_nz(bv_vo_pair) || any_nz(bv_ov_pair)) {
                  const auto fg_raw_ri = f12::detail::build_robust_df_pair_matrix_uhf(
                      n_aux, n_ri, n_ri, 0, n_ri, 0, fit_i, fit_j, rfg_i, rfg_j,
                      state.metric_f12_over_coulomb, plan);
                  const auto fg_dr =
                      f12::detail::dress_opp_spin_ri(n_ri, fg_raw_ri, cross_rot, plan);
                  std::vector<double> gem_obs(n_mo * n_mo, 0.0), bar_gem_obs(n_mo * n_mo, 0.0);
                  for (std::size_t p = 0; p < n_mo; ++p)
                    for (std::size_t q = 0; q < n_mo; ++q)
                      gem_obs[p * n_mo + q] = f_dr[p * n_ri + q];
                  std::vector<double> bar_fg_dr(n_ri * n_ri, 0.0);
                  if (any_nz(bv_pair)) {
                    std::vector<double> fg_vv(va * vb, 0.0), bfg_vv(va * vb, 0.0);
                    for (std::size_t a = 0; a < va; ++a)
                      for (std::size_t b = 0; b < vb; ++b)
                        fg_vv[a * vb + b] = fg_dr[(oa_full + a) * n_ri + (ob_full + b)];
                    pullback_uhf_v_from_dressed(
                        vir_a_full, vir_b_full, n_mo, n_aux, tile_v, gem_obs, fg_vv, fit_obs_a_rot,
                        raw_obs_b_rot, bv_pair, bar_gem_obs, bfg_vv, cot_rot.bar_fit_coul_obs_alpha,
                        cot_rot.bar_raw_coul_obs_beta, vtile_arena, corr_work);
                    for (std::size_t a = 0; a < va; ++a)
                      for (std::size_t b = 0; b < vb; ++b)
                        bar_fg_dr[(oa_full + a) * n_ri + (ob_full + b)] += bfg_vv[a * vb + b];
                  }
                  if (any_nz(bv_vo_pair)) {
                    std::vector<double> fg_vo(va * ob, 0.0), bfg_vo(va * ob, 0.0);
                    for (std::size_t a = 0; a < va; ++a)
                      for (std::size_t l = 0; l < ob; ++l)
                        fg_vo[a * ob + l] = fg_dr[(oa_full + a) * n_ri + active_occ_b[l]];
                    pullback_uhf_v_from_dressed(
                        vir_a_full, active_occ_b, n_mo, n_aux, tile_v, gem_obs, fg_vo,
                        fit_obs_a_rot, raw_obs_b_rot, bv_vo_pair, bar_gem_obs, bfg_vo,
                        cot_rot.bar_fit_coul_obs_alpha, cot_rot.bar_raw_coul_obs_beta, vtile_arena,
                        corr_work);
                    for (std::size_t a = 0; a < va; ++a)
                      for (std::size_t l = 0; l < ob; ++l)
                        bar_fg_dr[(oa_full + a) * n_ri + active_occ_b[l]] += bfg_vo[a * ob + l];
                  }
                  if (any_nz(bv_ov_pair)) {
                    std::vector<double> fg_ov(oa * vb, 0.0), bfg_ov(oa * vb, 0.0);
                    for (std::size_t k = 0; k < oa; ++k)
                      for (std::size_t b = 0; b < vb; ++b)
                        fg_ov[k * vb + b] = fg_dr[active_occ_a[k] * n_ri + (ob_full + b)];
                    pullback_uhf_v_from_dressed(
                        active_occ_a, vir_b_full, n_mo, n_aux, tile_v, gem_obs, fg_ov,
                        fit_obs_a_rot, raw_obs_b_rot, bv_ov_pair, bar_gem_obs, bfg_ov,
                        cot_rot.bar_fit_coul_obs_alpha, cot_rot.bar_raw_coul_obs_beta, vtile_arena,
                        corr_work);
                    for (std::size_t k = 0; k < oa; ++k)
                      for (std::size_t b = 0; b < vb; ++b)
                        bar_fg_dr[active_occ_a[k] * n_ri + (ob_full + b)] += bfg_ov[k * vb + b];
                  }
                  for (std::size_t p = 0; p < n_mo; ++p)
                    for (std::size_t q = 0; q < n_mo; ++q)
                      bar_f_dr[p * n_ri + q] += bar_gem_obs[p * n_mo + q];
                  const auto bar_fg_raw = f12::detail::pullback_dress_opp_spin_ri(
                      n_ri, bar_fg_dr, fg_raw_ri, cross_rot, cot_rot.bar_cross_overlap, plan);
                  pb_robust_slice(n_ri, 0, n_ri, 0, bar_fg_raw, fit_i, fit_j, rfg_i, rfg_j,
                                  state.metric_f12_over_coulomb, bc.bar_fit_i, bc.bar_fit_j,
                                  bc.bar_rfg_i, bc.bar_rfg_j, cot_rot.bar_metric_f12_over_r);
                }
                if (run_offdiag_fx) {
                  for (std::size_t p = 0; p < n_mo; ++p)
                    for (std::size_t q = 0; q < n_mo; ++q)
                      bar_f_dr[p * n_ri + q] += bar_gem_ab_obs[pid][p * n_mo + q];
                  for (std::size_t m = 0; m < oa_full; ++m)
                    for (std::size_t x = 0; x < n_cabs; ++x)
                      bar_f_dr[m * n_ri + n_mo + x] += bar_gem_ab_oc[pid][m * n_cabs + x];
                  for (std::size_t x = 0; x < n_cabs; ++x)
                    for (std::size_t m = 0; m < ob_full; ++m)
                      bar_f_dr[(n_mo + x) * n_ri + m] += bar_gem_ab_co[pid][x * ob_full + m];
                }
                const auto bar_f_raw = f12::detail::pullback_dress_opp_spin_ri(
                    n_ri, bar_f_dr, f_raw_ri, cross_rot, cot_rot.bar_cross_overlap, plan);
                pb_robust_slice(n_ri, 0, n_ri, 0, bar_f_raw, fit_i, fit_j, rf_i, rf_j,
                                state.metric_f12, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rf_i,
                                bc.bar_rf_j, cot_rot.bar_metric_f12);
              }
              if (run_offdiag_fx && any_nz(bar_ff_ab_dr[pid])) {
                const auto ff_raw_ri = f12::detail::build_robust_df_pair_matrix_uhf(
                    n_aux, n_ri, n_ri, 0, n_ri, 0, fit_i, fit_j, rfs_i, rfs_j,
                    state.metric_f12_squared, plan);
                const auto bar_ff_raw = f12::detail::pullback_dress_opp_spin_ri(
                    n_ri, bar_ff_ab_dr[pid], ff_raw_ri, cross_rot, cot_rot.bar_cross_overlap, plan);
                pb_robust_slice(n_ri, 0, n_ri, 0, bar_ff_raw, fit_i, fit_j, rfs_i, rfs_j,
                                state.metric_f12_squared, bc.bar_fit_i, bc.bar_fit_j, bc.bar_rfs_i,
                                bc.bar_rfs_j, cot_rot.bar_metric_f12_sq);
              }
            }

            pullback_uhf_pair_local_slices(
                slices_ab[pid], bc, n_aux, n_mo, n_cabs, oa_full, ob_full, ifull, jfull,
                session.corr_coulomb_metric(), metric_sub, aux_atoms, options.fit_gamma, c_cabs,
                session.s_ri(), n_ri_ao, ri_atoms, rc_a_rot[ifull], rc_b_rot[jfull],
                f12_active ? rf_a_rot[ifull] : rc_a_rot[ifull],
                f12_active ? rf_b_rot[jfull] : rc_b_rot[jfull],
                f12_active ? rfs_a_rot[ifull] : rc_a_rot[ifull],
                f12_active ? rfs_b_rot[jfull] : rc_b_rot[jfull],
                f12_active ? rfg_a_rot[ifull] : rc_a_rot[ifull],
                f12_active ? rfg_b_rot[jfull] : rc_b_rot[jfull],
                f12_active ? rcm_a_rot[ifull] : rc_a_rot[ifull],
                f12_active ? rcm_b_rot[jfull] : rc_b_rot[jfull], cot_rot.bar_fit_corr_alpha,
                cot_rot.bar_fit_corr_beta, cot_rot.bar_raw_coul_corr_alpha,
                cot_rot.bar_raw_coul_corr_beta, cot_rot.bar_raw_f12_alpha, cot_rot.bar_raw_f12_beta,
                cot_rot.bar_raw_f12_sq_alpha, cot_rot.bar_raw_f12_sq_beta,
                cot_rot.bar_raw_f12_over_r_alpha, cot_rot.bar_raw_f12_over_r_beta,
                cot_rot.bar_raw_comm_alpha, cot_rot.bar_raw_comm_beta, bar_j_corr_extra,
                bar_j_kept_extra, bar_s_kept_extra, bar_c_cabs_extra, bar_s_ri_extra,
                bar_d_atom_a.data() + i * n_atoms, bar_d_atom_b.data() + j * n_atoms, lf12_arena,
                plan, corr_work);
          }
        }
      }
      if (metric_sub.truncated) {
        pullback_global_metric_subspace(metric_sub, bar_j_kept_extra, bar_s_kept_extra,
                                        bar_j_corr_extra, plan);
      }

      // 10g. Pull back bar_foo_a/b, bar_eps_va/b, and rev.bg into cot_rot.
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j) rev.bg.bar_foo_a[i * oa + j] += bar_foo_a[i * oa + j];
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j) rev.bg.bar_foo_b[i * ob + j] += bar_foo_b[i * ob + j];
      for (std::size_t a = 0; a < va; ++a) rev.bg.bar_fvv_a[a * va + a] += bar_eps_va[a];
      for (std::size_t b = 0; b < vb; ++b) rev.bg.bar_fvv_b[b * vb + b] += bar_eps_vb[b];
      f12::detail::pullback_uccsd_integrals(g, rev.bg, n_ri, cot_rot, plan);

      // 10h. Pull back pair weights -> bar_d_atom -> bar_c_loc_a/b, bar_s_obs_extra.
      if (options.enable_pair_screening) {
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = i + 1; j < oa; ++j) {
            const double bw = bar_w_pair_aa[i * oa + j] + bar_w_pair_aa[j * oa + i];
            const double bs = bw * dw_pair_aa[i * oa + j];
            if (bs == 0.0) continue;
            for (std::size_t a = 0; a < n_atoms; ++a) {
              bar_d_atom_a[i * n_atoms + a] += bs * d_atom_a[j * n_atoms + a];
              bar_d_atom_a[j * n_atoms + a] += bs * d_atom_a[i * n_atoms + a];
            }
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = i + 1; j < ob; ++j) {
            const double bw = bar_w_pair_bb[i * ob + j] + bar_w_pair_bb[j * ob + i];
            const double bs = bw * dw_pair_bb[i * ob + j];
            if (bs == 0.0) continue;
            for (std::size_t a = 0; a < n_atoms; ++a) {
              bar_d_atom_b[i * n_atoms + a] += bs * d_atom_b[j * n_atoms + a];
              bar_d_atom_b[j * n_atoms + a] += bs * d_atom_b[i * n_atoms + a];
            }
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            const double bs = bar_w_pair_ab[i * ob + j] * dw_pair_ab[i * ob + j];
            if (bs == 0.0) continue;
            for (std::size_t a = 0; a < n_atoms; ++a) {
              bar_d_atom_a[i * n_atoms + a] += bs * d_atom_b[j * n_atoms + a];
              bar_d_atom_b[j * n_atoms + a] += bs * d_atom_a[i * n_atoms + a];
            }
          }
      }

      std::vector<double> bar_u_a(loc_a ? oa * oa : 0, 0.0);
      std::vector<double> bar_u_b(loc_b ? ob * ob : 0, 0.0);
      auto pb_d_atom = [&](std::size_t o, const std::vector<std::size_t>& act_occ,
                           const std::vector<double>& c_act, const std::vector<double>& c_loc,
                           const std::vector<double>& sc_loc, const std::vector<double>& u_mat,
                           const std::vector<double>& bd_atom, std::vector<double>& bc_obs_ex,
                           std::vector<double>& bu) {
        if (o == 0 || !any_nz(bd_atom)) return;
        std::vector<double> bc_loc(n_obs_ao * o, 0.0), w_c(n_obs_ao * o, 0.0);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          const int atom = obs_atoms[mu];
          for (std::size_t i = 0; i < o; ++i) {
            const double bd = bd_atom[i * n_atoms + atom];
            bc_loc[mu * o + i] = bd * sc_loc[mu * o + i];
            w_c[mu * o + i] = bd * c_loc[mu * o + i];
          }
        }
        tensor::cpu_gemm('N', 'N', n_obs_ao, o, n_obs_ao, state.obs_overlap.data(), w_c.data(),
                         bc_loc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, o, w_c.data(), c_loc.data(),
                         bar_s_obs_extra.data(), 1.0, 1.0, plan);
        if (!bu.empty()) {
          tensor::cpu_gemm('T', 'N', o, o, n_obs_ao, c_act.data(), bc_loc.data(), bu.data(), 1.0,
                           1.0, plan);
        }
        std::vector<double> bc_act(n_obs_ao * o, 0.0);
        tensor::cpu_gemm('N', 'T', n_obs_ao, o, o, bc_loc.data(), u_mat.data(), bc_act.data(), 1.0,
                         0.0, plan);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
          for (std::size_t i = 0; i < o; ++i)
            bc_obs_ex[mu * n_mo + act_occ[i]] += bc_act[mu * o + i];
      };
      pb_d_atom(oa, active_occ_a, c_act_a, c_loc_a, s_c_loc_a, u_a, bar_d_atom_a, bar_c_obs_a_extra,
                bar_u_a);
      pb_d_atom(ob, active_occ_b, c_act_b, c_loc_b, s_c_loc_b, u_b, bar_d_atom_b, bar_c_obs_b_extra,
                bar_u_b);

      // 10i. Pull back active occupied localization rotations U_a, U_b -> canonical cotangents +
      //      Pipek-Mezey CPL.
      f12::MolecularF12UhfRiCotangents cot_can(oa_full, ob_full, n_ri, n_aux);
      cot_can.bar_metric_f12 = cot_rot.bar_metric_f12;
      cot_can.bar_metric_f12_sq = cot_rot.bar_metric_f12_sq;
      cot_can.bar_metric_f12_over_r = cot_rot.bar_metric_f12_over_r;
      cot_can.bar_metric_comm = cot_rot.bar_metric_comm;
      if (any_nz(bar_j_corr_extra)) cot_can.bar_metric_corr_extra = std::move(bar_j_corr_extra);
      if (any_nz(bar_c_cabs_extra)) {
        cot_can.bar_c_ri_alpha_extra.assign(n_ri_ao * n_ri, 0.0);
        for (std::size_t mu = 0; mu < n_ri_ao; ++mu)
          for (std::size_t x = 0; x < n_cabs; ++x)
            cot_can.bar_c_ri_alpha_extra[mu * n_ri + n_mo + x] = bar_c_cabs_extra[mu * n_cabs + x];
      }
      if (any_nz(bar_s_ri_extra)) cot_can.bar_s_ri_ao_extra = std::move(bar_s_ri_extra);

      if (!localized_any) {
        cot_can.bar_fock_alpha = std::move(cot_rot.bar_fock_alpha);
        cot_can.bar_fock_beta = std::move(cot_rot.bar_fock_beta);
        cot_can.bar_exchange_alpha = std::move(cot_rot.bar_exchange_alpha);
        cot_can.bar_exchange_beta = std::move(cot_rot.bar_exchange_beta);
        cot_can.bar_cross_overlap = std::move(cot_rot.bar_cross_overlap);
        cot_can.bar_fit_corr_alpha = std::move(cot_rot.bar_fit_corr_alpha);
        cot_can.bar_fit_corr_beta = std::move(cot_rot.bar_fit_corr_beta);
        cot_can.bar_raw_coul_corr_alpha = std::move(cot_rot.bar_raw_coul_corr_alpha);
        cot_can.bar_raw_coul_corr_beta = std::move(cot_rot.bar_raw_coul_corr_beta);
        cot_can.bar_raw_f12_alpha = std::move(cot_rot.bar_raw_f12_alpha);
        cot_can.bar_raw_f12_beta = std::move(cot_rot.bar_raw_f12_beta);
        cot_can.bar_raw_f12_sq_alpha = std::move(cot_rot.bar_raw_f12_sq_alpha);
        cot_can.bar_raw_f12_sq_beta = std::move(cot_rot.bar_raw_f12_sq_beta);
        cot_can.bar_raw_f12_over_r_alpha = std::move(cot_rot.bar_raw_f12_over_r_alpha);
        cot_can.bar_raw_f12_over_r_beta = std::move(cot_rot.bar_raw_f12_over_r_beta);
        cot_can.bar_raw_comm_alpha = std::move(cot_rot.bar_raw_comm_alpha);
        cot_can.bar_raw_comm_beta = std::move(cot_rot.bar_raw_comm_beta);
        cot_can.bar_b_mo_corr_alpha = std::move(cot_rot.bar_b_mo_corr_alpha);
        cot_can.bar_b_mo_corr_beta = std::move(cot_rot.bar_b_mo_corr_beta);
        cot_can.bar_fit_coul_obs_alpha = std::move(cot_rot.bar_fit_coul_obs_alpha);
        cot_can.bar_fit_coul_obs_beta = std::move(cot_rot.bar_fit_coul_obs_beta);
        cot_can.bar_raw_coul_obs_alpha = std::move(cot_rot.bar_raw_coul_obs_alpha);
        cot_can.bar_raw_coul_obs_beta = std::move(cot_rot.bar_raw_coul_obs_beta);
      } else {
        std::vector<double> empty_bu;
        if (loc_a) {
          pullback_rotate_matrix_lr(n_ri, n_ri, active_occ_a, active_occ_a, r_ri_a, r_ri_a,
                                    state.fock_ri_alpha, cot_rot.bar_fock_alpha,
                                    cot_can.bar_fock_alpha, bar_u_a, bar_u_a, plan);
          pullback_rotate_matrix_lr(n_ri, n_ri, active_occ_a, active_occ_a, r_ri_a, r_ri_a,
                                    state.exchange_ri_alpha, cot_rot.bar_exchange_alpha,
                                    cot_can.bar_exchange_alpha, bar_u_a, bar_u_a, plan);
        } else {
          cot_can.bar_fock_alpha = std::move(cot_rot.bar_fock_alpha);
          cot_can.bar_exchange_alpha = std::move(cot_rot.bar_exchange_alpha);
        }
        if (loc_b) {
          pullback_rotate_matrix_lr(n_ri, n_ri, active_occ_b, active_occ_b, r_ri_b, r_ri_b,
                                    state.fock_ri_beta, cot_rot.bar_fock_beta,
                                    cot_can.bar_fock_beta, bar_u_b, bar_u_b, plan);
          pullback_rotate_matrix_lr(n_ri, n_ri, active_occ_b, active_occ_b, r_ri_b, r_ri_b,
                                    state.exchange_ri_beta, cot_rot.bar_exchange_beta,
                                    cot_can.bar_exchange_beta, bar_u_b, bar_u_b, plan);
        } else {
          cot_can.bar_fock_beta = std::move(cot_rot.bar_fock_beta);
          cot_can.bar_exchange_beta = std::move(cot_rot.bar_exchange_beta);
        }
        pullback_rotate_matrix_lr(n_ri, n_ri, active_occ_a, active_occ_b, r_ri_a, r_ri_b,
                                  state.cross_overlap_ri, cot_rot.bar_cross_overlap,
                                  cot_can.bar_cross_overlap, loc_a ? bar_u_a : empty_bu,
                                  loc_b ? bar_u_b : empty_bu, plan);

        auto pb_slices_spin = [&](bool is_a) {
          const bool do_loc = is_a ? loc_a : loc_b;
          const std::size_t o_f = is_a ? oa_full : ob_full;
          const auto& act = is_a ? active_occ_a : active_occ_b;
          const auto& u = is_a ? u_a : u_b;
          auto& bu = is_a ? bar_u_a : bar_u_b;
          if (!do_loc) {
            if (is_a) {
              cot_can.bar_fit_corr_alpha = std::move(cot_rot.bar_fit_corr_alpha);
              cot_can.bar_raw_coul_corr_alpha = std::move(cot_rot.bar_raw_coul_corr_alpha);
              cot_can.bar_raw_f12_alpha = std::move(cot_rot.bar_raw_f12_alpha);
              cot_can.bar_raw_f12_sq_alpha = std::move(cot_rot.bar_raw_f12_sq_alpha);
              cot_can.bar_raw_f12_over_r_alpha = std::move(cot_rot.bar_raw_f12_over_r_alpha);
              cot_can.bar_raw_comm_alpha = std::move(cot_rot.bar_raw_comm_alpha);
            } else {
              cot_can.bar_fit_corr_beta = std::move(cot_rot.bar_fit_corr_beta);
              cot_can.bar_raw_coul_corr_beta = std::move(cot_rot.bar_raw_coul_corr_beta);
              cot_can.bar_raw_f12_beta = std::move(cot_rot.bar_raw_f12_beta);
              cot_can.bar_raw_f12_sq_beta = std::move(cot_rot.bar_raw_f12_sq_beta);
              cot_can.bar_raw_f12_over_r_beta = std::move(cot_rot.bar_raw_f12_over_r_beta);
              cot_can.bar_raw_comm_beta = std::move(cot_rot.bar_raw_comm_beta);
            }
            return;
          }
          pullback_rotate_occ_slices(
              is_a ? state.fit_by_occ_alpha : state.fit_by_occ_beta,
              is_a ? cot_rot.bar_fit_corr_alpha : cot_rot.bar_fit_corr_beta, o_f, n_aux, n_ri, act,
              u, is_a ? cot_can.bar_fit_corr_alpha : cot_can.bar_fit_corr_beta, bu);
          pullback_rotate_occ_slices(
              is_a ? state.raw_coulomb_by_occ_alpha : state.raw_coulomb_by_occ_beta,
              is_a ? cot_rot.bar_raw_coul_corr_alpha : cot_rot.bar_raw_coul_corr_beta, o_f, n_aux,
              n_ri, act, u, is_a ? cot_can.bar_raw_coul_corr_alpha : cot_can.bar_raw_coul_corr_beta,
              bu);
          if (f12_active) {
            pullback_rotate_occ_slices(
                is_a ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta,
                is_a ? cot_rot.bar_raw_f12_alpha : cot_rot.bar_raw_f12_beta, o_f, n_aux, n_ri, act,
                u, is_a ? cot_can.bar_raw_f12_alpha : cot_can.bar_raw_f12_beta, bu);
            pullback_rotate_occ_slices(
                is_a ? state.raw_f12_squared_by_occ_alpha : state.raw_f12_squared_by_occ_beta,
                is_a ? cot_rot.bar_raw_f12_sq_alpha : cot_rot.bar_raw_f12_sq_beta, o_f, n_aux, n_ri,
                act, u, is_a ? cot_can.bar_raw_f12_sq_alpha : cot_can.bar_raw_f12_sq_beta, bu);
            pullback_rotate_occ_slices(
                is_a ? state.raw_f12_over_coulomb_by_occ_alpha
                     : state.raw_f12_over_coulomb_by_occ_beta,
                is_a ? cot_rot.bar_raw_f12_over_r_alpha : cot_rot.bar_raw_f12_over_r_beta, o_f,
                n_aux, n_ri, act, u,
                is_a ? cot_can.bar_raw_f12_over_r_alpha : cot_can.bar_raw_f12_over_r_beta, bu);
            pullback_rotate_occ_slices(
                is_a ? state.raw_double_commutator_by_occ_alpha
                     : state.raw_double_commutator_by_occ_beta,
                is_a ? cot_rot.bar_raw_comm_alpha : cot_rot.bar_raw_comm_beta, o_f, n_aux, n_ri,
                act, u, is_a ? cot_can.bar_raw_comm_alpha : cot_can.bar_raw_comm_beta, bu);
          }
        };
        pb_slices_spin(true);
        pb_slices_spin(false);

        cot_can.bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
        cot_can.bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
        if (loc_a) {
          pullback_rotate_obs_3c(session.b_mo_corr_alpha(), cot_rot.bar_b_mo_corr_alpha, n_aux,
                                 n_mo, active_occ_a, r_obs_a, cot_can.bar_b_mo_corr_alpha, bar_u_a,
                                 plan);
        } else {
          cot_can.bar_b_mo_corr_alpha = std::move(cot_rot.bar_b_mo_corr_alpha);
        }
        if (loc_b) {
          pullback_rotate_obs_3c(session.b_mo_corr_beta(), cot_rot.bar_b_mo_corr_beta, n_aux, n_mo,
                                 active_occ_b, r_obs_b, cot_can.bar_b_mo_corr_beta, bar_u_b, plan);
        } else {
          cot_can.bar_b_mo_corr_beta = std::move(cot_rot.bar_b_mo_corr_beta);
        }
        if (f12_active) {
          cot_can.bar_fit_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
          cot_can.bar_fit_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
          cot_can.bar_raw_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
          cot_can.bar_raw_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
          if (loc_a) {
            pullback_rotate_obs_3c(session.fit_coul_obs_alpha(), cot_rot.bar_fit_coul_obs_alpha,
                                   n_aux, n_mo, active_occ_a, r_obs_a,
                                   cot_can.bar_fit_coul_obs_alpha, bar_u_a, plan);
            pullback_rotate_obs_3c(session.raw_coul_obs_alpha(), cot_rot.bar_raw_coul_obs_alpha,
                                   n_aux, n_mo, active_occ_a, r_obs_a,
                                   cot_can.bar_raw_coul_obs_alpha, bar_u_a, plan);
          } else {
            cot_can.bar_fit_coul_obs_alpha = std::move(cot_rot.bar_fit_coul_obs_alpha);
            cot_can.bar_raw_coul_obs_alpha = std::move(cot_rot.bar_raw_coul_obs_alpha);
          }
          if (loc_b) {
            pullback_rotate_obs_3c(session.fit_coul_obs_beta(), cot_rot.bar_fit_coul_obs_beta,
                                   n_aux, n_mo, active_occ_b, r_obs_b,
                                   cot_can.bar_fit_coul_obs_beta, bar_u_b, plan);
            pullback_rotate_obs_3c(session.raw_coul_obs_beta(), cot_rot.bar_raw_coul_obs_beta,
                                   n_aux, n_mo, active_occ_b, r_obs_b,
                                   cot_can.bar_raw_coul_obs_beta, bar_u_b, plan);
          } else {
            cot_can.bar_fit_coul_obs_beta = std::move(cot_rot.bar_fit_coul_obs_beta);
            cot_can.bar_raw_coul_obs_beta = std::move(cot_rot.bar_raw_coul_obs_beta);
          }
        }
        if (loc_a && any_nz(bar_u_a)) {
          std::vector<double> bc_act(n_obs_ao * oa, 0.0);
          cpl_res_a = std::max(
              cpl_res_a, detail::pullback_cpl_pipek_mezey(pm_a, state.obs_overlap, bar_u_a, plan,
                                                          bc_act, oa, bar_s_obs_extra, 0));
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
            for (std::size_t i = 0; i < oa; ++i)
              bar_c_obs_a_extra[mu * n_mo + active_occ_a[i]] += bc_act[mu * oa + i];
        }
        if (loc_b && any_nz(bar_u_b)) {
          std::vector<double> bc_act(n_obs_ao * ob, 0.0);
          cpl_res_b = std::max(
              cpl_res_b, detail::pullback_cpl_pipek_mezey(pm_b, state.obs_overlap, bar_u_b, plan,
                                                          bc_act, ob, bar_s_obs_extra, 0));
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu)
            for (std::size_t j = 0; j < ob; ++j)
              bar_c_obs_b_extra[mu * n_mo + active_occ_b[j]] += bc_act[mu * ob + j];
        }
      }
      if (any_nz(bar_c_obs_a_extra)) cot_can.bar_c_obs_alpha_extra = std::move(bar_c_obs_a_extra);
      if (any_nz(bar_c_obs_b_extra)) cot_can.bar_c_obs_beta_extra = std::move(bar_c_obs_b_extra);
      if (any_nz(bar_s_obs_extra)) cot_can.bar_s_obs_ao_extra = std::move(bar_s_obs_extra);

      const auto t_cphf0 = Clock::now();
      auto f_out = session.pullback_forces(cot_can, total_work);
      t_rev_cphf_sec += elapsed_sec(t_cphf0, Clock::now());
      t_rev_mp2_sec += elapsed_sec(t_pb0, t_cphf0);
      return f_out;
    };

    // HF & CABS singles forces.
    hf_forces = options.skip_hf_forces ? std::vector<double>(ncoord, 0.0) : session.hf_forces();
    if (!options.skip_low_order_forces && f12_active) {
      f12::MolecularF12UhfRiCotangents cabs_cot(oa_full, ob_full, n_ri, n_aux);
      cabs_cot.bar_fock_alpha = bar_fock_cabs_a;
      cabs_cot.bar_fock_beta = bar_fock_cabs_b;
      const auto t_c0 = Clock::now();
      cabs_forces = session.pullback_forces(cabs_cot, total_work);
      t_rev_cphf_sec += elapsed_sec(t_c0, Clock::now());
    } else {
      cabs_forces.assign(ncoord, 0.0);
    }

    // Low-order ordinary UMP2 and pair-local MP2-F12 forces.
    if (!options.skip_low_order_forces) {
      if (!f12_active || !options.skip_separate_mp2_ord_forces) {
        ReverseRequest rev_ord(g);
        std::fill(rev_ord.w_ord_occ_a.begin(), rev_ord.w_ord_occ_a.end(), 1.0);
        std::fill(rev_ord.w_ord_occ_b.begin(), rev_ord.w_ord_occ_b.end(), 1.0);
        mp2_ord_forces = pullback_request_to_forces(rev_ord);
      } else {
        mp2_ord_forces.assign(ncoord, 0.0);
      }
      if (f12_active) {
        ReverseRequest rev_f12(g);
        std::fill(rev_f12.w_f12_occ_a.begin(), rev_f12.w_f12_occ_a.end(), 1.0);
        std::fill(rev_f12.w_f12_occ_b.begin(), rev_f12.w_f12_occ_b.end(), 1.0);
        std::fill(rev_f12.w_unc_occ_a.begin(), rev_f12.w_unc_occ_a.end(), 1.0);
        std::fill(rev_f12.w_unc_occ_b.begin(), rev_f12.w_unc_occ_b.end(), 1.0);
        local_mp2_f12_forces = pullback_request_to_forces(rev_f12);
        mp2_f12_inc_forces.assign(ncoord, 0.0);
        for (std::size_t c = 0; c < ncoord; ++c)
          mp2_f12_inc_forces[c] = local_mp2_f12_forces[c] - mp2_ord_forces[c];
      } else {
        local_mp2_f12_forces = mp2_ord_forces;
        mp2_f12_inc_forces.assign(ncoord, 0.0);
      }
    } else {
      mp2_ord_forces.assign(ncoord, 0.0);
      mp2_f12_inc_forces.assign(ncoord, 0.0);
      local_mp2_f12_forces.assign(ncoord, 0.0);
    }

    // Helper: evaluate local UCCSD-F12b Jacobian-transpose-vector product (and optionally full
    // parameter pullback into ReverseRequest).
    auto eval_local_uccsd_vjp = [&](double bar_e_cc, const std::vector<double>& l1a,
                                    const std::vector<double>& l1b, const std::vector<double>& l2aa,
                                    const std::vector<double>& l2ab,
                                    const std::vector<double>& l2bb, std::vector<double>& bt1a,
                                    std::vector<double>& bt1b, std::vector<double>& bt2aa,
                                    std::vector<double>& bt2ab, std::vector<double>& bt2bb,
                                    ReverseRequest* rev_out) {
      bt1a.assign(s_t1a, 0.0);
      bt1b.assign(s_t1b, 0.0);
      bt2aa.assign(s_t2aa, 0.0);
      bt2ab.assign(s_t2ab, 0.0);
      bt2bb.assign(s_t2bb, 0.0);
      const bool do_p = (rev_out != nullptr);
      if (do_p && cc_vir_active) {
        rev_out->bar_w_cc_aa.resize(oa * oa);
        for (auto& v : rev_out->bar_w_cc_aa) v.assign(va * va, 0.0);
        rev_out->bar_w_cc_bb.resize(ob * ob);
        for (auto& v : rev_out->bar_w_cc_bb) v.assign(vb * vb, 0.0);
        rev_out->bar_w_cc_ab_a.resize(oa * ob);
        rev_out->bar_w_cc_ab_b.resize(oa * ob);
        for (std::size_t k = 0; k < oa * ob; ++k) {
          rev_out->bar_w_cc_ab_a[k].assign(va * va, 0.0);
          rev_out->bar_w_cc_ab_b[k].assign(vb * vb, 0.0);
        }
      }

      // 1) Pull back anchored singles R1_loc -> bar_r1_tot, bar_t1, bar_w_sing.
      std::vector<double> bar_r1a_tot(s_t1a, 0.0), bar_r1b_tot(s_t1b, 0.0);
      if (!use_singles_anchor) {
        bar_r1a_tot = l1a;
        bar_r1b_tot = l1b;
      } else {
        const std::size_t cnt_a = (oa > 1 ? (oa - 1) : 0) + ob;
        const std::size_t cnt_b = (ob > 1 ? (ob - 1) : 0) + oa;
        for (std::size_t i = 0; i < oa && va > 0; ++i) {
          lf12_aot::pair_local_f12_anchored_singles_vjp_Inputs svin{};
          svin.bar_r1_loc = l1a.data() + i * va;
          svin.kappa = &options.kappa;
          svin.p_vir = w_sing_a[i].data();
          svin.r1_tot_i = r1a_tot_conv.data() + i * va;
          svin.t1_i = t1a.data() + i * va;
          const auto svout = lf12_aot::run_pair_local_f12_anchored_singles_vjp_cpu(
              n_aux, n_ri, n_mo, c_dim, 1, va, svin, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          corr_work += lf12_aot::pair_local_f12_anchored_singles_vjp_contraction_work(
              n_aux, n_ri, n_mo, c_dim, 1, va);
          for (std::size_t a = 0; a < va; ++a) {
            bar_r1a_tot[i * va + a] += svout.bar_r1_tot_i[a];
            bt1a[i * va + a] += svout.bar_t1_i[a];
          }
          if (do_p && cnt_a > 0) {
            const double inv_cnt = 1.0 / static_cast<double>(cnt_a);
            for (std::size_t k = 0; k < oa; ++k) {
              if (k == i) continue;
              const std::size_t pid = i * oa + k;
              const double wp = w_pair_aa[pid];
              const auto& pm = cc_vir_active ? w_cc_aa[pid] : ident_va;
              double bwp = 0.0;
              for (std::size_t q = 0; q < va * va; ++q) {
                bwp += inv_cnt * svout.bar_p_vir[q] * pm[q];
                if (cc_vir_active)
                  rev_out->bar_w_cc_aa[pid][q] += inv_cnt * wp * svout.bar_p_vir[q];
              }
              rev_out->bar_w_pair_aa[pid] += bwp;
            }
            for (std::size_t j = 0; j < ob; ++j) {
              const std::size_t pid = i * ob + j;
              const double wp = w_pair_ab[pid];
              const auto& pm = cc_vir_active ? w_cc_ab_a[pid] : ident_va;
              double bwp = 0.0;
              for (std::size_t q = 0; q < va * va; ++q) {
                bwp += inv_cnt * svout.bar_p_vir[q] * pm[q];
                if (cc_vir_active)
                  rev_out->bar_w_cc_ab_a[pid][q] += inv_cnt * wp * svout.bar_p_vir[q];
              }
              rev_out->bar_w_pair_ab[pid] += bwp;
            }
          }
        }
        for (std::size_t j = 0; j < ob && vb > 0; ++j) {
          lf12_aot::pair_local_f12_anchored_singles_vjp_Inputs svin{};
          svin.bar_r1_loc = l1b.data() + j * vb;
          svin.kappa = &options.kappa;
          svin.p_vir = w_sing_b[j].data();
          svin.r1_tot_i = r1b_tot_conv.data() + j * vb;
          svin.t1_i = t1b.data() + j * vb;
          const auto svout = lf12_aot::run_pair_local_f12_anchored_singles_vjp_cpu(
              n_aux, n_ri, n_mo, c_dim, 1, vb, svin, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          corr_work += lf12_aot::pair_local_f12_anchored_singles_vjp_contraction_work(
              n_aux, n_ri, n_mo, c_dim, 1, vb);
          for (std::size_t b = 0; b < vb; ++b) {
            bar_r1b_tot[j * vb + b] += svout.bar_r1_tot_i[b];
            bt1b[j * vb + b] += svout.bar_t1_i[b];
          }
          if (do_p && cnt_b > 0) {
            const double inv_cnt = 1.0 / static_cast<double>(cnt_b);
            for (std::size_t l = 0; l < ob; ++l) {
              if (l == j) continue;
              const std::size_t pid = j * ob + l;
              const double wp = w_pair_bb[pid];
              const auto& pm = cc_vir_active ? w_cc_bb[pid] : ident_vb;
              double bwp = 0.0;
              for (std::size_t q = 0; q < vb * vb; ++q) {
                bwp += inv_cnt * svout.bar_p_vir[q] * pm[q];
                if (cc_vir_active)
                  rev_out->bar_w_cc_bb[pid][q] += inv_cnt * wp * svout.bar_p_vir[q];
              }
              rev_out->bar_w_pair_bb[pid] += bwp;
            }
            for (std::size_t i = 0; i < oa; ++i) {
              const std::size_t pid = i * ob + j;
              const double wp = w_pair_ab[pid];
              const auto& pm = cc_vir_active ? w_cc_ab_b[pid] : ident_vb;
              double bwp = 0.0;
              for (std::size_t q = 0; q < vb * vb; ++q) {
                bwp += inv_cnt * svout.bar_p_vir[q] * pm[q];
                if (cc_vir_active)
                  rev_out->bar_w_cc_ab_b[pid][q] += inv_cnt * wp * svout.bar_p_vir[q];
              }
              rev_out->bar_w_pair_ab[pid] += bwp;
            }
          }
        }
      }

      // 2) Pull back MP2-anchored doubles R2_loc = R2_lin + P(R2_tot - R2_lin).
      std::vector<double> bar_r2aa_tot(s_t2aa, 0.0), bar_r2bb_tot(s_t2bb, 0.0),
          bar_r2ab_tot(s_t2ab, 0.0);
      if (!need_doubles_anchor) {
        bar_r2aa_tot = l2aa;
        bar_r2bb_tot = l2bb;
        bar_r2ab_tot = l2ab;
      } else {
        std::vector<double> tmp_p;
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < oa; ++j) {
            if (i == j) continue;
            const std::size_t pid = i * oa + j;
            const double* pm = cc_vir_active ? w_cc_aa[pid].data() : nullptr;
            double* bpm = (do_p && cc_vir_active) ? rev_out->bar_w_cc_aa[pid].data() : nullptr;
            double* bwp = do_p ? &rev_out->bar_w_pair_aa[pid] : nullptr;
            pullback_pair_proj_vv(va, va, pm, pm, inc_aa_conv.data() + pid * va * va,
                                  l2aa.data() + pid * va * va, w_pair_aa[pid], bpm, bpm,
                                  bar_r2aa_tot.data() + pid * va * va, bwp, tmp_p, plan);
          }
        for (std::size_t i = 0; i < ob; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            if (i == j) continue;
            const std::size_t pid = i * ob + j;
            const double* pm = cc_vir_active ? w_cc_bb[pid].data() : nullptr;
            double* bpm = (do_p && cc_vir_active) ? rev_out->bar_w_cc_bb[pid].data() : nullptr;
            double* bwp = do_p ? &rev_out->bar_w_pair_bb[pid] : nullptr;
            pullback_pair_proj_vv(vb, vb, pm, pm, inc_bb_conv.data() + pid * vb * vb,
                                  l2bb.data() + pid * vb * vb, w_pair_bb[pid], bpm, bpm,
                                  bar_r2bb_tot.data() + pid * vb * vb, bwp, tmp_p, plan);
          }
        for (std::size_t i = 0; i < oa; ++i)
          for (std::size_t j = 0; j < ob; ++j) {
            const std::size_t pid = i * ob + j;
            const double* pma = cc_vir_active ? w_cc_ab_a[pid].data() : nullptr;
            const double* pmb = cc_vir_active ? w_cc_ab_b[pid].data() : nullptr;
            double* bpma = (do_p && cc_vir_active) ? rev_out->bar_w_cc_ab_a[pid].data() : nullptr;
            double* bpmb = (do_p && cc_vir_active) ? rev_out->bar_w_cc_ab_b[pid].data() : nullptr;
            double* bwp = do_p ? &rev_out->bar_w_pair_ab[pid] : nullptr;
            pullback_pair_proj_vv(va, vb, pma, pmb, inc_ab_conv.data() + pid * va * vb,
                                  l2ab.data() + pid * va * vb, w_pair_ab[pid], bpma, bpmb,
                                  bar_r2ab_tot.data() + pid * va * vb, bwp, tmp_p, plan);
          }
        // bar_r2_lin = l2 - bar_r2_tot (zeroed on i==j for same-spin).
        std::vector<double> blin_aa(s_t2aa, 0.0), blin_bb(s_t2bb, 0.0), blin_ab(s_t2ab, 0.0);
        for (std::size_t k = 0; k < s_t2aa; ++k) blin_aa[k] = l2aa[k] - bar_r2aa_tot[k];
        for (std::size_t k = 0; k < s_t2bb; ++k) blin_bb[k] = l2bb[k] - bar_r2bb_tot[k];
        for (std::size_t k = 0; k < s_t2ab; ++k) blin_ab[k] = l2ab[k] - bar_r2ab_tot[k];
        for (std::size_t i = 0; i < oa; ++i)
          std::fill_n(blin_aa.data() + (i * oa + i) * va * va, va * va, 0.0);
        for (std::size_t i = 0; i < ob; ++i)
          std::fill_n(blin_bb.data() + (i * ob + i) * vb * vb, vb * vb, 0.0);
        // Pull back R2_lin = L(T2) + s_cc_base: L^T(blin) = L(blin) since L is symmetric!
        std::vector<double> l_blin_aa, l_blin_bb, l_blin_ab;
        apply_ump2_linear_op(oa, oa, va, va, g.foo_a, g.foo_a, eps_va, eps_va, blin_aa, l_blin_aa);
        apply_ump2_linear_op(ob, ob, vb, vb, g.foo_b, g.foo_b, eps_vb, eps_vb, blin_bb, l_blin_bb);
        apply_ump2_linear_op(oa, ob, va, vb, g.foo_a, g.foo_b, eps_va, eps_vb, blin_ab, l_blin_ab);
        for (std::size_t k = 0; k < s_t2aa; ++k) bt2aa[k] += l_blin_aa[k];
        for (std::size_t k = 0; k < s_t2bb; ++k) bt2bb[k] += l_blin_bb[k];
        for (std::size_t k = 0; k < s_t2ab; ++k) bt2ab[k] += l_blin_ab[k];
        if (do_p) {
          pullback_ump2_linear_op_fock(oa, oa, va, va, t2aa, blin_aa, rev_out->bar_foo_a_ext,
                                       rev_out->bar_foo_a_ext, rev_out->bar_eps_va_ext,
                                       rev_out->bar_eps_va_ext);
          pullback_ump2_linear_op_fock(ob, ob, vb, vb, t2bb, blin_bb, rev_out->bar_foo_b_ext,
                                       rev_out->bar_foo_b_ext, rev_out->bar_eps_vb_ext,
                                       rev_out->bar_eps_vb_ext);
          pullback_ump2_linear_op_fock(oa, ob, va, vb, t2ab, blin_ab, rev_out->bar_foo_a_ext,
                                       rev_out->bar_foo_b_ext, rev_out->bar_eps_va_ext,
                                       rev_out->bar_eps_vb_ext);
          for (std::size_t k = 0; k < s_t2aa; ++k) {
            rev_out->bar_s_ord_aa[k] += blin_aa[k];
            if (ccsd_f12_coupling) rev_out->bar_c_mp2_eff_aa[k] += blin_aa[k];
          }
          for (std::size_t k = 0; k < s_t2bb; ++k) {
            rev_out->bar_s_ord_bb[k] += blin_bb[k];
            if (ccsd_f12_coupling) rev_out->bar_c_mp2_eff_bb[k] += blin_bb[k];
          }
          for (std::size_t k = 0; k < s_t2ab; ++k) {
            rev_out->bar_s_ord_ab[k] += blin_ab[k];
            if (ccsd_f12_coupling) rev_out->bar_c_mp2_eff_ab[k] += blin_ab[k];
          }
        }
      }

      // 3) Core + DF ladder VJP (CPU AOT or CUDA UhfCcsdCudaEngine).
      std::vector<double> c_bt1a, c_bt1b, c_bt2aa, c_bt2ab, c_bt2bb;
#if GENERATIVEQC_HAS_CUDA
      if (cuda_engine) {
        std::optional<f12::detail::UccsdIntegralCotangentsView> bgv;
        if (do_p) {
          f12::detail::UccsdIntegralCotangentsView v{};
          v.bar_foo_a = rev_out->bg.bar_foo_a;
          v.bar_fov_a = rev_out->bg.bar_fov_a;
          v.bar_fvv_a = rev_out->bg.bar_fvv_a;
          v.bar_foo_b = rev_out->bg.bar_foo_b;
          v.bar_fov_b = rev_out->bg.bar_fov_b;
          v.bar_fvv_b = rev_out->bg.bar_fvv_b;
          v.bar_goooo_aa = rev_out->bg.bar_goooo_aa;
          v.bar_goooo_bb = rev_out->bg.bar_goooo_bb;
          v.bar_goooo_ab = rev_out->bg.bar_goooo_ab;
          v.bar_gooov_aa = rev_out->bg.bar_gooov_aa;
          v.bar_gooov_bb = rev_out->bg.bar_gooov_bb;
          v.bar_gooov_ab = rev_out->bg.bar_gooov_ab;
          v.bar_gooov_ba = rev_out->bg.bar_gooov_ba;
          v.bar_goovv_aa = rev_out->bg.bar_goovv_aa;
          v.bar_goovv_bb = rev_out->bg.bar_goovv_bb;
          v.bar_goovv_ab = rev_out->bg.bar_goovv_ab;
          v.bar_govov_aa = rev_out->bg.bar_govov_aa;
          v.bar_govov_bb = rev_out->bg.bar_govov_bb;
          v.bar_govov_ab = rev_out->bg.bar_govov_ab;
          v.bar_govov_ba = rev_out->bg.bar_govov_ba;
          v.bar_ba_ov = rev_out->bg.bar_ba_ov;
          v.bar_ba_vv = rev_out->bg.bar_ba_vv;
          v.bar_bb_ov = rev_out->bg.bar_bb_ov;
          v.bar_bb_vv = rev_out->bg.bar_bb_vv;
          bgv.emplace(v);
        }
        cuda_engine->eval_residual_vjp(t1a, t1b, t2aa, t2ab, t2bb, bar_e_cc, bar_r1a_tot,
                                       bar_r1b_tot, bar_r2aa_tot, bar_r2ab_tot, bar_r2bb_tot,
                                       aux_tile, c_bt1a, c_bt1b, c_bt2aa, c_bt2ab, c_bt2bb,
                                       bgv ? &(*bgv) : nullptr, corr_work);
        ++cuda_rev_batches;
        cuda_rev_kernels += 2;
      } else
#endif
      {
        f12::detail::uccsd_residual_vjp_aot(g, t1a, t1b, t2aa, t2ab, t2bb, bar_e_cc, bar_r1a_tot,
                                            bar_r1b_tot, bar_r2aa_tot, bar_r2ab_tot, bar_r2bb_tot,
                                            aux_tile, c_bt1a, c_bt1b, c_bt2aa, c_bt2ab, c_bt2bb,
                                            do_p ? &rev_out->bg : nullptr, corr_work);
      }
      for (std::size_t k = 0; k < s_t1a; ++k) bt1a[k] += c_bt1a[k];
      for (std::size_t k = 0; k < s_t1b; ++k) bt1b[k] += c_bt1b[k];
      for (std::size_t k = 0; k < s_t2aa; ++k) bt2aa[k] += c_bt2aa[k];
      for (std::size_t k = 0; k < s_t2ab; ++k) bt2ab[k] += c_bt2ab[k];
      for (std::size_t k = 0; k < s_t2bb; ++k) bt2bb[k] += c_bt2bb[k];

      // Pull back (s_ord - g.goovv) adjustment in r2_tot and e_conv_adj.
      if (bar_e_cc != 0.0) {
        for (std::size_t k = 0; k < s_t2aa; ++k)
          bt2aa[k] += 0.25 * bar_e_cc * (s_ord_aa[k] - g.goovv_aa[k]);
        for (std::size_t k = 0; k < s_t2bb; ++k)
          bt2bb[k] += 0.25 * bar_e_cc * (s_ord_bb[k] - g.goovv_bb[k]);
        for (std::size_t k = 0; k < s_t2ab; ++k)
          bt2ab[k] += bar_e_cc * (s_ord_ab[k] - g.goovv_ab[k]);
      }
      if (do_p) {
        for (std::size_t k = 0; k < s_t2aa; ++k) {
          const double d = bar_r2aa_tot[k] + 0.25 * bar_e_cc * t2aa[k];
          rev_out->bar_s_ord_aa[k] += d;
          rev_out->bg.bar_goovv_aa[k] -= d;
        }
        for (std::size_t k = 0; k < s_t2bb; ++k) {
          const double d = bar_r2bb_tot[k] + 0.25 * bar_e_cc * t2bb[k];
          rev_out->bar_s_ord_bb[k] += d;
          rev_out->bg.bar_goovv_bb[k] -= d;
        }
        for (std::size_t k = 0; k < s_t2ab; ++k) {
          const double d = bar_r2ab_tot[k] + bar_e_cc * t2ab[k];
          rev_out->bar_s_ord_ab[k] += d;
          rev_out->bg.bar_goovv_ab[k] -= d;
        }
      }

      // 4) UCCSD-F12b residual + energy VJPs + pair_project_{ss,ab}_vjp.
      if (ccsd_f12_coupling) {
        std::vector<double> bv_aa_eff(do_p ? s_t2aa : 0, 0.0), bv_bb_eff(do_p ? s_t2bb : 0, 0.0),
            bv_ab_eff(do_p ? s_t2ab : 0, 0.0);
        std::vector<double> bv_vo_aa_eff(do_p ? oa * oa * va * oa : 0, 0.0),
            bv_vo_bb_eff(do_p ? ob * ob * vb * ob : 0, 0.0),
            bv_vo_ab_eff(do_p ? oa * ob * va * ob : 0, 0.0),
            bv_ov_ab_eff(do_p ? oa * ob * oa * vb : 0, 0.0);
        if (oa > 0 && va > 0) {
          f12_ss_aot::ucc_f12_ss_res_vjp_Inputs rvin{};
          rvin.bar_r1_f12 = bar_r1a_tot.data();
          rvin.bar_r2_f12 = bar_r2aa_tot.data();
          rvin.t1 = t1a.data();
          rvin.v_vo_ss = v_vo_aa_eff.data();
          const auto rvout = f12_ss_aot::run_ucc_f12_ss_res_vjp_cpu(
              oa, va, rvin, f12_ss_a_arena.data(), f12_ss_a_arena.size(),
              &f12::detail::dispatch_uccsd_gemm);
          corr_work += f12_ss_aot::ucc_f12_ss_res_vjp_contraction_work(oa, va);
          for (std::size_t k = 0; k < s_t1a; ++k) bt1a[k] += rvout.bar_t1[k];
          if (do_p) {
            for (std::size_t k = 0; k < s_t2aa; ++k) {
              rev_out->bar_c_mp2_eff_aa[k] += rvout.bar_c_ss[k];
              bv_aa_eff[k] += rvout.bar_v_ss[k];
            }
            for (std::size_t k = 0; k < bv_vo_aa_eff.size(); ++k)
              bv_vo_aa_eff[k] += rvout.bar_v_vo_ss[k];
          }
          if (bar_e_cc != 0.0) {
            f12_ss_aot::ucc_f12_ss_ene_vjp_Inputs evin{};
            evin.bar_e_c = &bar_e_cc;
            evin.bar_e_s = &bar_e_cc;
            evin.bar_e_v = &bar_e_cc;
            evin.c_ss = c_mp2_eff_aa.data();
            evin.t1 = t1a.data();
            evin.t2 = t2aa.data();
            evin.v_ss = v_aa_eff.data();
            evin.v_vo_ss = v_vo_aa_eff.data();
            const auto evout = f12_ss_aot::run_ucc_f12_ss_ene_vjp_cpu(
                oa, va, evin, f12_ss_a_arena.data(), f12_ss_a_arena.size(),
                &f12::detail::dispatch_uccsd_gemm);
            corr_work += f12_ss_aot::ucc_f12_ss_ene_vjp_contraction_work(oa, va);
            for (std::size_t k = 0; k < s_t1a; ++k) bt1a[k] += evout.bar_t1[k];
            for (std::size_t k = 0; k < s_t2aa; ++k) bt2aa[k] += evout.bar_t2[k];
            if (do_p) {
              for (std::size_t k = 0; k < s_t2aa; ++k) {
                rev_out->bar_c_mp2_eff_aa[k] += evout.bar_c_ss[k];
                bv_aa_eff[k] += evout.bar_v_ss[k];
              }
              for (std::size_t k = 0; k < bv_vo_aa_eff.size(); ++k)
                bv_vo_aa_eff[k] += evout.bar_v_vo_ss[k];
            }
          }
        }
        if (ob > 0 && vb > 0) {
          f12_ss_aot::ucc_f12_ss_res_vjp_Inputs rvin{};
          rvin.bar_r1_f12 = bar_r1b_tot.data();
          rvin.bar_r2_f12 = bar_r2bb_tot.data();
          rvin.t1 = t1b.data();
          rvin.v_vo_ss = v_vo_bb_eff.data();
          const auto rvout = f12_ss_aot::run_ucc_f12_ss_res_vjp_cpu(
              ob, vb, rvin, f12_ss_b_arena.data(), f12_ss_b_arena.size(),
              &f12::detail::dispatch_uccsd_gemm);
          corr_work += f12_ss_aot::ucc_f12_ss_res_vjp_contraction_work(ob, vb);
          for (std::size_t k = 0; k < s_t1b; ++k) bt1b[k] += rvout.bar_t1[k];
          if (do_p) {
            for (std::size_t k = 0; k < s_t2bb; ++k) {
              rev_out->bar_c_mp2_eff_bb[k] += rvout.bar_c_ss[k];
              bv_bb_eff[k] += rvout.bar_v_ss[k];
            }
            for (std::size_t k = 0; k < bv_vo_bb_eff.size(); ++k)
              bv_vo_bb_eff[k] += rvout.bar_v_vo_ss[k];
          }
          if (bar_e_cc != 0.0) {
            f12_ss_aot::ucc_f12_ss_ene_vjp_Inputs evin{};
            evin.bar_e_c = &bar_e_cc;
            evin.bar_e_s = &bar_e_cc;
            evin.bar_e_v = &bar_e_cc;
            evin.c_ss = c_mp2_eff_bb.data();
            evin.t1 = t1b.data();
            evin.t2 = t2bb.data();
            evin.v_ss = v_bb_eff.data();
            evin.v_vo_ss = v_vo_bb_eff.data();
            const auto evout = f12_ss_aot::run_ucc_f12_ss_ene_vjp_cpu(
                ob, vb, evin, f12_ss_b_arena.data(), f12_ss_b_arena.size(),
                &f12::detail::dispatch_uccsd_gemm);
            corr_work += f12_ss_aot::ucc_f12_ss_ene_vjp_contraction_work(ob, vb);
            for (std::size_t k = 0; k < s_t1b; ++k) bt1b[k] += evout.bar_t1[k];
            for (std::size_t k = 0; k < s_t2bb; ++k) bt2bb[k] += evout.bar_t2[k];
            if (do_p) {
              for (std::size_t k = 0; k < s_t2bb; ++k) {
                rev_out->bar_c_mp2_eff_bb[k] += evout.bar_c_ss[k];
                bv_bb_eff[k] += evout.bar_v_ss[k];
              }
              for (std::size_t k = 0; k < bv_vo_bb_eff.size(); ++k)
                bv_vo_bb_eff[k] += evout.bar_v_vo_ss[k];
            }
          }
        }
        if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
          f12_ab_aot::ucc_f12_ab_res_vjp_Inputs rvin{};
          rvin.bar_r1a_f12 = bar_r1a_tot.data();
          rvin.bar_r1b_f12 = bar_r1b_tot.data();
          rvin.bar_r2ab_f12 = bar_r2ab_tot.data();
          rvin.t1a = t1a.data();
          rvin.t1b = t1b.data();
          rvin.v_ov_ab = v_ov_ab_eff.data();
          rvin.v_vo_ab = v_vo_ab_eff.data();
          const auto rvout = f12_ab_aot::run_ucc_f12_ab_res_vjp_cpu(
              oa, ob, va, vb, rvin, f12_ab_arena.data(), f12_ab_arena.size(),
              &f12::detail::dispatch_uccsd_gemm);
          corr_work += f12_ab_aot::ucc_f12_ab_res_vjp_contraction_work(oa, ob, va, vb);
          for (std::size_t k = 0; k < s_t1a; ++k) bt1a[k] += rvout.bar_t1a[k];
          for (std::size_t k = 0; k < s_t1b; ++k) bt1b[k] += rvout.bar_t1b[k];
          if (do_p) {
            for (std::size_t k = 0; k < s_t2ab; ++k) {
              rev_out->bar_c_mp2_eff_ab[k] += rvout.bar_c_ab[k];
              bv_ab_eff[k] += rvout.bar_v_ab[k];
            }
            for (std::size_t k = 0; k < bv_vo_ab_eff.size(); ++k)
              bv_vo_ab_eff[k] += rvout.bar_v_vo_ab[k];
            for (std::size_t k = 0; k < bv_ov_ab_eff.size(); ++k)
              bv_ov_ab_eff[k] += rvout.bar_v_ov_ab[k];
          }
          if (bar_e_cc != 0.0) {
            f12_ab_aot::ucc_f12_ab_ene_vjp_Inputs evin{};
            evin.bar_e_c = &bar_e_cc;
            evin.bar_e_s = &bar_e_cc;
            evin.bar_e_v = &bar_e_cc;
            evin.c_ab = c_mp2_eff_ab.data();
            evin.t1a = t1a.data();
            evin.t1b = t1b.data();
            evin.t2ab = t2ab.data();
            evin.v_ab = v_ab_eff.data();
            evin.v_ov_ab = v_ov_ab_eff.data();
            evin.v_vo_ab = v_vo_ab_eff.data();
            const auto evout = f12_ab_aot::run_ucc_f12_ab_ene_vjp_cpu(
                oa, ob, va, vb, evin, f12_ab_arena.data(), f12_ab_arena.size(),
                &f12::detail::dispatch_uccsd_gemm);
            corr_work += f12_ab_aot::ucc_f12_ab_ene_vjp_contraction_work(oa, ob, va, vb);
            for (std::size_t k = 0; k < s_t1a; ++k) bt1a[k] += evout.bar_t1a[k];
            for (std::size_t k = 0; k < s_t1b; ++k) bt1b[k] += evout.bar_t1b[k];
            for (std::size_t k = 0; k < s_t2ab; ++k) bt2ab[k] += evout.bar_t2ab[k];
            if (do_p) {
              for (std::size_t k = 0; k < s_t2ab; ++k) {
                rev_out->bar_c_mp2_eff_ab[k] += evout.bar_c_ab[k];
                bv_ab_eff[k] += evout.bar_v_ab[k];
              }
              for (std::size_t k = 0; k < bv_vo_ab_eff.size(); ++k)
                bv_vo_ab_eff[k] += evout.bar_v_vo_ab[k];
              for (std::size_t k = 0; k < bv_ov_ab_eff.size(); ++k)
                bv_ov_ab_eff[k] += evout.bar_v_ov_ab[k];
            }
          }
        }
        if (do_p) {
          if (oa >= 2 && va >= 1) {
            for (std::size_t i = 0; i < oa; ++i)
              for (std::size_t j = 0; j < oa; ++j) {
                if (i == j) continue;
                const std::size_t pid = i * oa + j;
                ulf12_aot::uhf_f12_pair_project_ss_vjp_Inputs pvin{};
                pvin.bar_c_vv_eff = c_zero_va.data();
                pvin.bar_v_vo_eff = bv_vo_aa_eff.data() + pid * va * oa;
                pvin.bar_v_vv_eff = bv_aa_eff.data() + pid * va * va;
                pvin.c_vv = c_zero_va.data();
                pvin.p_vir = cc_vir_active ? w_cc_aa[pid].data() : ident_va.data();
                pvin.v_vo = v_vo_aa.data() + pid * va * oa;
                pvin.v_vv = v_aa.data() + pid * va * va;
                pvin.w_pair = &w_pair_aa[pid];
                const auto pvout = ulf12_aot::run_uhf_f12_pair_project_ss_vjp_cpu(
                    n_mo, oa, 1, c_dim, va, 1, pvin, ulf12_arena.data(), ulf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                corr_work += ulf12_aot::uhf_f12_pair_project_ss_vjp_contraction_work(n_mo, oa, 1,
                                                                                     c_dim, va, 1);
                rev_out->bar_w_pair_aa[pid] += pvout.bar_w_pair[0];
                if (cc_vir_active)
                  for (std::size_t q = 0; q < va * va; ++q)
                    rev_out->bar_w_cc_aa[pid][q] += pvout.bar_p_vir[q];
                for (std::size_t q = 0; q < va * va; ++q)
                  rev_out->bar_v_aa_ext[pid * va * va + q] += pvout.bar_v_vv[q];
                for (std::size_t q = 0; q < va * oa; ++q)
                  rev_out->bar_v_vo_aa_ext[pid * va * oa + q] += pvout.bar_v_vo[q];
              }
          }
          if (ob >= 2 && vb >= 1) {
            for (std::size_t i = 0; i < ob; ++i)
              for (std::size_t j = 0; j < ob; ++j) {
                if (i == j) continue;
                const std::size_t pid = i * ob + j;
                ulf12_aot::uhf_f12_pair_project_ss_vjp_Inputs pvin{};
                pvin.bar_c_vv_eff = c_zero_vb.data();
                pvin.bar_v_vo_eff = bv_vo_bb_eff.data() + pid * vb * ob;
                pvin.bar_v_vv_eff = bv_bb_eff.data() + pid * vb * vb;
                pvin.c_vv = c_zero_vb.data();
                pvin.p_vir = cc_vir_active ? w_cc_bb[pid].data() : ident_vb.data();
                pvin.v_vo = v_vo_bb.data() + pid * vb * ob;
                pvin.v_vv = v_bb.data() + pid * vb * vb;
                pvin.w_pair = &w_pair_bb[pid];
                const auto pvout = ulf12_aot::run_uhf_f12_pair_project_ss_vjp_cpu(
                    n_mo, ob, 1, c_dim, vb, 1, pvin, ulf12_arena.data(), ulf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                corr_work += ulf12_aot::uhf_f12_pair_project_ss_vjp_contraction_work(n_mo, ob, 1,
                                                                                     c_dim, vb, 1);
                rev_out->bar_w_pair_bb[pid] += pvout.bar_w_pair[0];
                if (cc_vir_active)
                  for (std::size_t q = 0; q < vb * vb; ++q)
                    rev_out->bar_w_cc_bb[pid][q] += pvout.bar_p_vir[q];
                for (std::size_t q = 0; q < vb * vb; ++q)
                  rev_out->bar_v_bb_ext[pid * vb * vb + q] += pvout.bar_v_vv[q];
                for (std::size_t q = 0; q < vb * ob; ++q)
                  rev_out->bar_v_vo_bb_ext[pid * vb * ob + q] += pvout.bar_v_vo[q];
              }
          }
          if (oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
            for (std::size_t i = 0; i < oa; ++i)
              for (std::size_t j = 0; j < ob; ++j) {
                const std::size_t pid = i * ob + j;
                ulf12_aot::uhf_f12_pair_project_ab_vjp_Inputs pvin{};
                pvin.bar_c_vv_eff = c_zero_ab.data();
                pvin.bar_v_ov_eff = bv_ov_ab_eff.data() + pid * oa * vb;
                pvin.bar_v_vo_eff = bv_vo_ab_eff.data() + pid * va * ob;
                pvin.bar_v_vv_eff = bv_ab_eff.data() + pid * va * vb;
                pvin.c_vv = c_zero_ab.data();
                pvin.p_vir_a = cc_vir_active ? w_cc_ab_a[pid].data() : ident_va.data();
                pvin.p_vir_b = cc_vir_active ? w_cc_ab_b[pid].data() : ident_vb.data();
                pvin.v_ov = v_ov_ab.data() + pid * oa * vb;
                pvin.v_vo = v_vo_ab.data() + pid * va * ob;
                pvin.v_vv = v_ab.data() + pid * va * vb;
                pvin.w_pair = &w_pair_ab[pid];
                const auto pvout = ulf12_aot::run_uhf_f12_pair_project_ab_vjp_cpu(
                    n_mo, oa, ob, c_dim, va, vb, pvin, ulf12_arena.data(), ulf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                corr_work += ulf12_aot::uhf_f12_pair_project_ab_vjp_contraction_work(n_mo, oa, ob,
                                                                                     c_dim, va, vb);
                rev_out->bar_w_pair_ab[pid] += pvout.bar_w_pair[0];
                if (cc_vir_active) {
                  for (std::size_t q = 0; q < va * va; ++q)
                    rev_out->bar_w_cc_ab_a[pid][q] += pvout.bar_p_vir_a[q];
                  for (std::size_t q = 0; q < vb * vb; ++q)
                    rev_out->bar_w_cc_ab_b[pid][q] += pvout.bar_p_vir_b[q];
                }
                for (std::size_t q = 0; q < va * vb; ++q)
                  rev_out->bar_v_ab_ext[pid * va * vb + q] += pvout.bar_v_vv[q];
                for (std::size_t q = 0; q < va * ob; ++q)
                  rev_out->bar_v_vo_ab_ext[pid * va * ob + q] += pvout.bar_v_vo[q];
                for (std::size_t q = 0; q < oa * vb; ++q)
                  rev_out->bar_v_ov_ab_ext[pid * oa * vb + q] += pvout.bar_v_ov[q];
              }
          }
        }
      }
    };

    // Solve Lambda linear system J^T * lambda = -grad_t via GMRES.
    // Solve local UCCSD-F12b Lambda in packed antisymmetric coordinates (i<j, a<b for same-spin
    // doubles) so the Jacobian is strictly nonsingular (matching canonical f12_ccsd_uhf.cpp).
    const std::size_t np_oa = oa >= 2 ? (oa * (oa - 1) / 2) : 0;
    const std::size_t np_va = va >= 2 ? (va * (va - 1) / 2) : 0;
    const std::size_t np_ob = ob >= 2 ? (ob * (ob - 1) / 2) : 0;
    const std::size_t np_vb = vb >= 2 ? (vb * (vb - 1) / 2) : 0;
    const std::size_t p_aa = np_oa * np_va;
    const std::size_t p_bb = np_ob * np_vb;
    const std::size_t pack_dim = s_t1a + s_t1b + p_aa + s_t2ab + p_bb;

    auto unpack_lambda = [&](std::span<const double> x, std::vector<double>& ul1a,
                             std::vector<double>& ul1b, std::vector<double>& ul2aa,
                             std::vector<double>& ul2ab, std::vector<double>& ul2bb) {
      ul1a.assign(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(s_t1a));
      std::size_t off = s_t1a;
      ul1b.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                  x.begin() + static_cast<std::ptrdiff_t>(off + s_t1b));
      off += s_t1b;
      ul2aa.assign(s_t2aa, 0.0);
      std::size_t k = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b) {
              const double v = 0.25 * x[off + k++];
              ul2aa[((i * oa + j) * va + a) * va + b] = v;
              ul2aa[((j * oa + i) * va + a) * va + b] = -v;
              ul2aa[((i * oa + j) * va + b) * va + a] = -v;
              ul2aa[((j * oa + i) * va + b) * va + a] = v;
            }
      off += p_aa;
      ul2ab.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                   x.begin() + static_cast<std::ptrdiff_t>(off + s_t2ab));
      off += s_t2ab;
      ul2bb.assign(s_t2bb, 0.0);
      k = 0;
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b) {
              const double v = 0.25 * x[off + k++];
              ul2bb[((i * ob + j) * vb + a) * vb + b] = v;
              ul2bb[((j * ob + i) * vb + a) * vb + b] = -v;
              ul2bb[((i * ob + j) * vb + b) * vb + a] = -v;
              ul2bb[((j * ob + i) * vb + b) * vb + a] = v;
            }
    };
    auto pack_grad = [&](const std::vector<double>& pg1a, const std::vector<double>& pg1b,
                         const std::vector<double>& pg2aa, const std::vector<double>& pg2ab,
                         const std::vector<double>& pg2bb, std::span<double> out_v,
                         double scale = 1.0) {
      std::size_t off = 0;
      for (std::size_t k = 0; k < s_t1a; ++k) out_v[off + k] = scale * pg1a[k];
      off += s_t1a;
      for (std::size_t k = 0; k < s_t1b; ++k) out_v[off + k] = scale * pg1b[k];
      off += s_t1b;
      std::size_t idx = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b) {
              out_v[off + idx++] = scale * (pg2aa[((i * oa + j) * va + a) * va + b] -
                                            pg2aa[((j * oa + i) * va + a) * va + b] -
                                            pg2aa[((i * oa + j) * va + b) * va + a] +
                                            pg2aa[((j * oa + i) * va + b) * va + a]);
            }
      off += p_aa;
      for (std::size_t k = 0; k < s_t2ab; ++k) out_v[off + k] = scale * pg2ab[k];
      off += s_t2ab;
      idx = 0;
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b) {
              out_v[off + idx++] = scale * (pg2bb[((i * ob + j) * vb + a) * vb + b] -
                                            pg2bb[((j * ob + i) * vb + a) * vb + b] -
                                            pg2bb[((i * ob + j) * vb + b) * vb + a] +
                                            pg2bb[((j * ob + i) * vb + b) * vb + a]);
            }
    };

    auto solve_lambda_for_grad = [&](const std::vector<double>& g1a, const std::vector<double>& g1b,
                                     const std::vector<double>& g2aa,
                                     const std::vector<double>& g2ab,
                                     const std::vector<double>& g2bb, std::vector<double>& l1a,
                                     std::vector<double>& l1b, std::vector<double>& l2aa,
                                     std::vector<double>& l2ab, std::vector<double>& l2bb) {
      l1a.assign(s_t1a, 0.0);
      l1b.assign(s_t1b, 0.0);
      l2aa.assign(s_t2aa, 0.0);
      l2ab.assign(s_t2ab, 0.0);
      l2bb.assign(s_t2bb, 0.0);
      if (pack_dim == 0) return;

      std::vector<double> rhs(pack_dim, 0.0);
      pack_grad(g1a, g1b, g2aa, g2ab, g2bb, rhs, -1.0);

      double rhs_norm = 0.0;
      for (double v : rhs) rhs_norm += v * v;
      if (rhs_norm == 0.0) return;

      std::vector<double> diag_inv(pack_dim, 1.0);
      std::size_t off = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t a = 0; a < va; ++a) {
          const double wd = use_singles_anchor ? w_sing_a[i][a * va + a] : 1.0;
          const double d = wd * (eps_va[a] - eps_oa_diag[i]) + (1.0 - wd) * options.kappa;
          diag_inv[off++] = (std::abs(d) > 1.0e-8) ? (1.0 / d) : 1.0;
        }
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t b = 0; b < vb; ++b) {
          const double wd = use_singles_anchor ? w_sing_b[j][b * vb + b] : 1.0;
          const double d = wd * (eps_vb[b] - eps_ob_diag[j]) + (1.0 - wd) * options.kappa;
          diag_inv[off++] = (std::abs(d) > 1.0e-8) ? (1.0 / d) : 1.0;
        }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b) {
              const double d = eps_va[a] + eps_va[b] - eps_oa_diag[i] - eps_oa_diag[j];
              diag_inv[off++] = (std::abs(d) > 1.0e-8) ? (1.0 / d) : 1.0;
            }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const double d = eps_va[a] + eps_vb[b] - eps_oa_diag[i] - eps_ob_diag[j];
              diag_inv[off++] = (std::abs(d) > 1.0e-8) ? (1.0 / d) : 1.0;
            }
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b) {
              const double d = eps_vb[a] + eps_vb[b] - eps_ob_diag[i] - eps_ob_diag[j];
              diag_inv[off++] = (std::abs(d) > 1.0e-8) ? (1.0 / d) : 1.0;
            }

      auto matvec = [&](std::span<const double> x, std::span<double> y) {
        std::vector<double> x1a, x1b, x2aa, x2ab, x2bb;
        unpack_lambda(x, x1a, x1b, x2aa, x2ab, x2bb);
        std::vector<double> y1a, y1b, y2aa, y2ab, y2bb;
        eval_local_uccsd_vjp(0.0, x1a, x1b, x2aa, x2ab, x2bb, y1a, y1b, y2aa, y2ab, y2bb, nullptr);
        pack_grad(y1a, y1b, y2aa, y2ab, y2bb, y, 1.0);
      };

      response::GmresOptions gmres_opts{};
      gmres_opts.relative_tolerance = 1.0e-12;
      gmres_opts.absolute_tolerance = 1.0e-13;
      gmres_opts.restart = std::min<std::size_t>(pack_dim, 64);
      gmres_opts.max_iterations = 256;
      if (options.host_memory_budget_bytes > 0) {
        // Bound Lambda GMRES workspace by remaining host headroom, reducing restart before
        // failing closed if even restart=1 exceeds the caller's host budget (#3621 §2c).
        const std::size_t gmres_rem_bytes =
            (options.host_memory_budget_bytes > estimated_live_host_bytes)
                ? (options.host_memory_budget_bytes - estimated_live_host_bytes)
                : 0;
        if (gmres_rem_bytes == 0) {
          throw std::runtime_error(
              "SmoothPairLocalF12Uhf host_memory_budget_bytes exceeded by Lambda GMRES workspace: "
              "remaining=0 bytes, pack_dim=" +
              std::to_string(pack_dim));
        }
        gmres_opts.max_workspace_bytes = gmres_rem_bytes;
        std::size_t best_restart = 0;
        for (std::size_t r_try = gmres_opts.restart; r_try >= 1; --r_try) {
          response::GmresOptions probe = gmres_opts;
          probe.restart = r_try;
          if (response::prepare_gmres(pack_dim, probe).workspace_bytes <= gmres_rem_bytes) {
            best_restart = r_try;
            break;
          }
        }
        if (best_restart == 0) {
          throw std::runtime_error(
              "SmoothPairLocalF12Uhf host_memory_budget_bytes exceeded by Lambda GMRES workspace: "
              "remaining=" +
              std::to_string(gmres_rem_bytes) + " bytes, pack_dim=" + std::to_string(pack_dim));
        }
        gmres_opts.restart = best_restart;
      } else {
        gmres_opts.max_workspace_bytes =
            std::max<std::size_t>(64ULL << 20, pack_dim * 160 * sizeof(double));
      }
      const auto gmres_plan = response::prepare_gmres(pack_dim, gmres_opts);
      const response::LinearOperator right_precond = [&](std::span<const double> in_v,
                                                         std::span<double> out_v) {
        for (std::size_t k = 0; k < pack_dim; ++k) out_v[k] = diag_inv[k] * in_v[k];
      };
      const auto sol = response::solve_gmres(gmres_plan, matvec, rhs, {}, {}, right_precond);
      if (!sol.converged()) {
        throw std::runtime_error("compute_smooth_pair_local_f12_uhf: Lambda GMRES failed (" +
                                 std::string(response::gmres_status_name(sol.status)) + ")");
      }
      lambda_iters += sol.iterations;
      lambda_res_norm = std::max(lambda_res_norm, sol.residual_norm);
      unpack_lambda(sol.solution, l1a, l1b, l2aa, l2ab, l2bb);
    };

    // Delta-CCSD-F12b forces.
    if (options.include_ccsd && !options.skip_delta_ccsd_forces) {
      const auto t_lcc0 = Clock::now();
      std::vector<double> z1a(s_t1a, 0.0), z1b(s_t1b, 0.0), z2aa(s_t2aa, 0.0), z2ab(s_t2ab, 0.0),
          z2bb(s_t2bb, 0.0);
      std::vector<double> g1a, g1b, g2aa, g2ab, g2bb;
      eval_local_uccsd_vjp(1.0, z1a, z1b, z2aa, z2ab, z2bb, g1a, g1b, g2aa, g2ab, g2bb, nullptr);
      std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
      solve_lambda_for_grad(g1a, g1b, g2aa, g2ab, g2bb, l1a, l1b, l2aa, l2ab, l2bb);

      ReverseRequest rev_cc(g);
      // Subtract e_mp2_cc_base = e_mp2_ord + (ccsd_f12_coupling ? e_c_coupled : 0).
      if (ccsd_f12_coupling) {
        std::fill(rev_cc.w_f12_occ_a.begin(), rev_cc.w_f12_occ_a.end(), -1.0);
        std::fill(rev_cc.w_f12_occ_b.begin(), rev_cc.w_f12_occ_b.end(), -1.0);
      } else {
        std::fill(rev_cc.w_ord_occ_a.begin(), rev_cc.w_ord_occ_a.end(), -1.0);
        std::fill(rev_cc.w_ord_occ_b.begin(), rev_cc.w_ord_occ_b.end(), -1.0);
      }
      eval_local_uccsd_vjp(1.0, l1a, l1b, l2aa, l2ab, l2bb, g1a, g1b, g2aa, g2ab, g2bb, &rev_cc);
      t_rev_cc_sec += elapsed_sec(t_lcc0, Clock::now());
      delta_cc_forces = pullback_request_to_forces(rev_cc);
    } else {
      delta_cc_forces.assign(ncoord, 0.0);
    }

    // Triples / (T+) forces.
    if (options.triples_model != SmoothTriplesModel::None) {
      const auto t_lt0 = Clock::now();
      ReverseRequest rev_t(g);
      f12::detail::UhfTriplesAdjoint t_adj{};
      t_adj.bar_t1a.assign(s_t1a, 0.0);
      t_adj.bar_t1b.assign(s_t1b, 0.0);
      t_adj.bar_t2aa.assign(s_t2aa, 0.0);
      t_adj.bar_t2ab.assign(s_t2ab, 0.0);
      t_adj.bar_t2bb.assign(s_t2bb, 0.0);
      t_adj.bg = &rev_t.bg;
      t_adj.w_occ_alpha = w_t_occ_a;
      t_adj.w_occ_beta = w_t_occ_b;
#if GENERATIVEQC_HAS_CUDA
      if (cuda_engine) {
        f12::detail::UccsdIntegralCotangentsView bgv{};
        bgv.bar_foo_a = rev_t.bg.bar_foo_a;
        bgv.bar_fov_a = rev_t.bg.bar_fov_a;
        bgv.bar_fvv_a = rev_t.bg.bar_fvv_a;
        bgv.bar_foo_b = rev_t.bg.bar_foo_b;
        bgv.bar_fov_b = rev_t.bg.bar_fov_b;
        bgv.bar_fvv_b = rev_t.bg.bar_fvv_b;
        bgv.bar_goooo_aa = rev_t.bg.bar_goooo_aa;
        bgv.bar_goooo_bb = rev_t.bg.bar_goooo_bb;
        bgv.bar_goooo_ab = rev_t.bg.bar_goooo_ab;
        bgv.bar_gooov_aa = rev_t.bg.bar_gooov_aa;
        bgv.bar_gooov_bb = rev_t.bg.bar_gooov_bb;
        bgv.bar_gooov_ab = rev_t.bg.bar_gooov_ab;
        bgv.bar_gooov_ba = rev_t.bg.bar_gooov_ba;
        bgv.bar_goovv_aa = rev_t.bg.bar_goovv_aa;
        bgv.bar_goovv_bb = rev_t.bg.bar_goovv_bb;
        bgv.bar_goovv_ab = rev_t.bg.bar_goovv_ab;
        bgv.bar_govov_aa = rev_t.bg.bar_govov_aa;
        bgv.bar_govov_bb = rev_t.bg.bar_govov_bb;
        bgv.bar_govov_ab = rev_t.bg.bar_govov_ab;
        bgv.bar_govov_ba = rev_t.bg.bar_govov_ba;
        bgv.bar_ba_ov = rev_t.bg.bar_ba_ov;
        bgv.bar_ba_vv = rev_t.bg.bar_ba_vv;
        bgv.bar_bb_ov = rev_t.bg.bar_bb_ov;
        bgv.bar_bb_vv = rev_t.bg.bar_bb_vv;
        double e_dummy = 0.0;
        std::array<double, 4> se{}, st{};
        std::vector<double> eoa, eob;
        cuda_engine->eval_triples(eps_oa_diag, eps_va, eps_ob_diag, eps_vb, t1a, t1b, t2aa, t2ab,
                                  t2bb, g.fov_a, g.fov_b, true, w_t_occ_a, w_t_occ_b, e_dummy, se,
                                  st, eoa, eob, &t_adj.bar_t1a, &t_adj.bar_t1b, &t_adj.bar_t2aa,
                                  &t_adj.bar_t2ab, &t_adj.bar_t2bb, &bgv, corr_work);
        ++cuda_rev_batches;
        ++cuda_rev_kernels;
      } else
#endif
      {
        const auto tr = f12::detail::run_uhf_spin_blocked_triples(
            g, eps_oa_diag, eps_va, eps_ob_diag, eps_vb, t1a, t1b, t2aa, t2ab, t2bb, &t_adj, plan);
        corr_work += tr.work;
      }

      // Relax triples amplitude cotangents through UCCSD Lambda.
      std::vector<double> lt1a, lt1b, lt2aa, lt2ab, lt2bb;
      solve_lambda_for_grad(t_adj.bar_t1a, t_adj.bar_t1b, t_adj.bar_t2aa, t_adj.bar_t2ab,
                            t_adj.bar_t2bb, lt1a, lt1b, lt2aa, lt2ab, lt2bb);
      std::vector<double> d1a, d1b, d2aa, d2ab, d2bb;
      eval_local_uccsd_vjp(0.0, lt1a, lt1b, lt2aa, lt2ab, lt2bb, d1a, d1b, d2aa, d2ab, d2bb,
                           &rev_t);

      // Add per-orbital (T+) MP2 and F12 cotangent weights (exact chain rule!).
      if (tplus_res.has_value()) {
        for (std::size_t i = 0; i < oa; ++i) {
          const double cm = tplus_res->mp2_cotangent[i];
          const double cf = tplus_res->f12_cotangent[i];
          rev_t.w_ord_occ_a[i] += cm - cf;
          rev_t.w_f12_occ_a[i] += cf;
          rev_t.w_unc_occ_a[i] += cf;
        }
        for (std::size_t j = 0; j < ob; ++j) {
          const double cm = tplus_res->mp2_cotangent[oa + j];
          const double cf = tplus_res->f12_cotangent[oa + j];
          rev_t.w_ord_occ_b[j] += cm - cf;
          rev_t.w_f12_occ_b[j] += cf;
          rev_t.w_unc_occ_b[j] += cf;
        }
      }
      t_rev_cc_sec += elapsed_sec(t_lt0, Clock::now());
      triples_forces = pullback_request_to_forces(rev_t);
    } else {
      triples_forces.assign(ncoord, 0.0);
    }

    total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      total_forces[c] = hf_forces[c] + cabs_forces[c] + local_mp2_f12_forces[c] +
                        delta_cc_forces[c] + triples_forces[c];
    }
  }
  (void)t_rev0;

  // 11. Populate complete result & provenance.
  SmoothPairLocalF12UhfResult res{};
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = e_cabs_total;
  res.mp2_ordinary_energy = e_mp2_ord;
  res.mp2_f12_correction_energy = e_mp2_f12_inc;
  res.local_mp2_f12_energy = e_mp2_f12_tot;
  res.delta_local_ccsd_f12b_energy = delta_cc_energy;
  res.local_ccsd_f12b_corr_energy = e_mp2_f12_tot + delta_cc_energy;
  res.conventional_triples_energy = e_t_conv;
  res.triples_energy = e_triples;
  res.total_energy = res.hf_energy + res.cabs_singles_energy + res.local_mp2_f12_energy +
                     res.delta_local_ccsd_f12b_energy + res.triples_energy;

  res.spin_squared = state.s_squared;
  res.spin_contamination = state.spin_contamination;
  res.homo_energy = state.homo_energy;
  res.lumo_energy = state.lumo_energy;
  res.homo_energy_alpha = state.homo_energy_alpha;
  res.homo_energy_beta = state.homo_energy_beta;
  res.has_spin_resolved_homo = state.has_spin_resolved_homo;

  res.hf_forces = std::move(hf_forces);
  res.cabs_singles_forces = std::move(cabs_forces);
  res.mp2_ordinary_forces = std::move(mp2_ord_forces);
  res.mp2_f12_correction_forces = std::move(mp2_f12_inc_forces);
  res.local_mp2_f12_forces = std::move(local_mp2_f12_forces);
  res.delta_local_ccsd_f12b_forces = std::move(delta_cc_forces);
  res.triples_forces = std::move(triples_forces);
  res.total_forces = std::move(total_forces);

  res.n_occ_alpha_full = oa_full;
  res.n_occ_beta_full = ob_full;
  res.n_frozen_core = occ_space_a.frozen_indices.size();
  res.frozen_occupied_indices_alpha = occ_space_a.frozen_indices;
  res.frozen_occupied_indices_beta = occ_space_b.frozen_indices;
  res.has_boundary_shell_gap =
      occ_space_a.has_boundary_shell_gap || occ_space_b.has_boundary_shell_gap;
  if (occ_space_a.has_boundary_shell_gap && occ_space_b.has_boundary_shell_gap) {
    res.boundary_shell_gap_eh =
        std::min(occ_space_a.boundary_shell_gap_eh, occ_space_b.boundary_shell_gap_eh);
  } else if (occ_space_a.has_boundary_shell_gap) {
    res.boundary_shell_gap_eh = occ_space_a.boundary_shell_gap_eh;
  } else if (occ_space_b.has_boundary_shell_gap) {
    res.boundary_shell_gap_eh = occ_space_b.boundary_shell_gap_eh;
  }
  res.n_act_alpha = oa;
  res.n_act_beta = ob;
  res.n_vir_alpha = va;
  res.n_vir_beta = vb;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_aux_jk = state.n_aux_jk;
  res.n_obs_ao = n_obs_ao;
  res.separate_jk_fit = (options.df_jk_aux_system != nullptr);
  res.f12_active = f12_active;
  res.f12_ccsd_coupling_active = ccsd_f12_coupling;
  res.ccsd_active = options.include_ccsd;
  res.localized_occupied = localized_any;
  res.pao_domain_active = options.enable_pao_domain;
  res.mp2_pno_active = options.enable_mp2_pno;
  res.cc_pno_active = options.enable_pno_filter;
  res.corr_metric_rank = session.corr_coulomb_metric_rank();
  res.mean_pair_weight =
      n_total_pairs > 0 ? (pair_w_sum / static_cast<double>(n_total_pairs)) : 1.0;
  res.min_pair_weight = min_pair_w;
  res.mean_pao_rank = pao_rank_cnt > 0 ? (pao_rank_sum / static_cast<double>(pao_rank_cnt))
                                       : 0.5 * static_cast<double>(va + vb);
  res.mean_local_fit_rank = fit_rank_cnt > 0 ? (fit_rank_sum / static_cast<double>(fit_rank_cnt))
                                             : static_cast<double>(n_aux);
  res.mean_local_cabs_rank = cabs_rank_cnt > 0
                                 ? (cabs_rank_sum / static_cast<double>(cabs_rank_cnt))
                                 : static_cast<double>(n_cabs);
  res.mean_mp2_pno_rank = mp2_pno_rank_cnt > 0
                              ? (mp2_pno_rank_sum / static_cast<double>(mp2_pno_rank_cnt))
                              : res.mean_pao_rank;
  res.mean_pno_rank = cc_pno_rank_cnt > 0 ? (cc_pno_rank_sum / static_cast<double>(cc_pno_rank_cnt))
                                          : res.mean_pao_rank;

  res.triples_parent_model = options.triples_model;
  res.effective_triples_model = effective_triples_model;
  res.tplus_scale_factor =
      (std::abs(e_t_conv) > 1.0e-18 && options.enable_tplus_scaling) ? (e_triples / e_t_conv) : 1.0;
  res.tplus_mp2_occ_alpha = e_mp2_occ_a;
  res.tplus_mp2_occ_beta = e_mp2_occ_b;
  res.tplus_f12_occ_alpha = e_f12_occ_a;
  res.tplus_f12_occ_beta = e_f12_occ_b;
  res.tplus_triples_occ_alpha = e_t_occ_a;
  res.tplus_triples_occ_beta = e_t_occ_b;
  res.tplus_orbital_scales_alpha = w_t_occ_a;
  res.tplus_orbital_scales_beta = w_t_occ_b;
  if (tplus_res.has_value()) {
    for (double v : tplus_res->mp2_cotangent) res.tplus_cotangent_mp2 += v;
    for (double v : tplus_res->f12_cotangent) res.tplus_cotangent_f12 += v;
    for (double v : tplus_res->triples_cotangent) res.tplus_cotangent_triples += v;
  }

  res.ccsd_iterations = ccsd_iters;
  res.ccsd_residual_norm = ccsd_res_norm;
  res.lambda_iterations = lambda_iters;
  res.lambda_residual_norm = lambda_res_norm;
  res.cpl_residual_alpha = cpl_res_a;
  res.cpl_residual_beta = cpl_res_b;
  res.correlation_work = corr_work;
  res.contraction_work = total_work + corr_work;
  res.low_order_model_identity =
      f12_active ? (options.enable_mp2_pno
                        ? "uhf_pair_local_mp2_f12_3c_fix_mp2pno"
                        : (options.enable_pao_domain ? "uhf_pair_local_mp2_f12_3c_fix_pao"
                                                     : "uhf_pair_local_mp2_f12_3c_fix"))
                 : (options.enable_mp2_pno ? "uhf_local_mp2_mp2pno" : "uhf_local_mp2");
  if (f12_active && options.include_ccsd && ccsd_f12_coupling) {
    res.method_identity = "uhf_pair_local_uccsd_f12b_3c_fix";
  } else if (f12_active && options.include_ccsd) {
    res.method_identity = "uhf_pair_local_mp2_f12_conventional_uccsd";
  } else if (f12_active) {
    res.method_identity = "uhf_pair_local_mp2_f12_3c_fix";
  } else if (options.include_ccsd) {
    res.method_identity = "uhf_pair_local_conventional_uccsd";
  } else {
    res.method_identity = "uhf_pair_local_conventional_mp2";
  }

  const bool ran_gpu = (cuda_fwd_batches > 0 || cuda_rev_batches > 0);
  if (ran_gpu) {
    // Only the dense UCCSD/Lambda core runs on GPU while SCF, pair-local MP2-F12, and CPHF run on
    // CPU, so overall slot execution is faithfully reported as hybrid_cuda with CC on cuda.
    res.backend_name = "hybrid_cuda";
    res.execution_backends =
        f12::F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                                  core::kHybridCudaBackend, core::kCpuReferenceBackend};
    res.cc_backend_name = "cuda";
    res.cc_execution_backends = f12::F12ExecutionBackends{
        core::kCudaBackend, core::kCudaBackend, core::kCudaBackend, core::kCpuReferenceBackend};
  } else {
    res.backend_name = "cpu";
    res.execution_backends =
        f12::F12ExecutionBackends{core::kCpuReferenceBackend, core::kCpuReferenceBackend,
                                  core::kCpuReferenceBackend, core::kCpuReferenceBackend};
    res.cc_backend_name = "cpu";
    res.cc_execution_backends = res.execution_backends;
  }
  res.cuda_forward_batches = cuda_fwd_batches;
  res.cuda_forward_kernels = cuda_fwd_kernels;
  res.cuda_reverse_batches = cuda_rev_batches;
  res.cuda_reverse_kernels = cuda_rev_kernels;
  res.cuda_peak_device_bytes = ran_gpu ? cuda_peak_device_bytes : 0;

  res.timing.df_rhf_session_sec = elapsed_sec(t_start, t_sess);
  res.timing.cabs_singles_sec = elapsed_sec(t_cabs0, t_cabs1);
  res.timing.domain_and_fit_sec = elapsed_sec(t_dom0, t_dom1);
  res.timing.mp2_f12_sec = elapsed_sec(t_mp20, t_mp21);
  res.timing.ccsd_f12_sec = elapsed_sec(t_cc0, t_cc1);
  res.timing.triples_sec = elapsed_sec(t_tri0, t_tri1);
  res.timing.reverse_mp2_f12_sec = t_rev_mp2_sec;
  res.timing.reverse_ccsd_lambda_sec = t_rev_cc_sec;
  res.timing.reverse_cphf_sec = t_rev_cphf_sec;

  res.mo_coefficients_obs_alpha = state.mo_coefficients_obs_alpha;
  res.mo_coefficients_obs_beta = state.mo_coefficients_obs_beta;
  return res;
}

}  // namespace

SmoothPairLocalF12UhfResult compute_smooth_pair_local_f12_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12UhfOptions& options) {
  return compute_smooth_pair_local_f12_uhf_impl(obs_system, cabs_system, df_aux_system, options,
                                                -1);
}

#if GENERATIVEQC_HAS_CUDA
SmoothPairLocalF12UhfResult compute_smooth_pair_local_f12_uhf_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id, const SmoothPairLocalF12UhfOptions& options) {
  return compute_smooth_pair_local_f12_uhf_impl(obs_system, cabs_system, df_aux_system, options,
                                                device_id);
}
#endif

}  // namespace generativeqc::local_cc
