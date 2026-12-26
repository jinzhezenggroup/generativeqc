#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_smooth_local_f12_cpu.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/smooth_dlpno_local_f12_uhf_internal.hpp"

namespace generativeqc::local_cc::local_f12_uhf_ops {

namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
namespace lf12_aot = generativeqc::local_cc::smooth_local_f12_aot;

std::size_t uhf_v_tile_arena_elements(std::size_t n_mo, std::size_t n_aux, std::size_t left,
                                      std::size_t right, bool need_vjp) {
  return std::max(vtile_aot::cc_f12_v_tile_arena_elements(n_mo, n_aux, left, right),
                  need_vjp ? vtile_aot::cc_f12_v_tile_vjp_arena_elements(n_mo, n_aux, left, right)
                           : std::size_t{0});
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
    }
  }
  // -sum_k foo1[i, k] * T[k, j * vv]
  tensor::cpu_gemm('N', 'N', o1, o2 * vv, o1, foo1.data(), t.data(), out.data(), -1.0, 1.0);
  // -sum_l foo2[j, l] * T[i, l, vv]
  for (std::size_t i = 0; i < o1; ++i) {
    const std::size_t off = i * o2 * vv;
    tensor::cpu_gemm('N', 'N', o2, vv, o2, foo2.data(), t.data() + off, out.data() + off, -1.0,
                     1.0);
  }
}

// Solve L(T) = -rhs (for primal MP2: rhs = source) OR L(X) = rhs (exact symmetric SPD operator,
// since F_oo is symmetric and eps_v - eig(F_oo) > 0).
// Uses an exact 0-iteration BLAS3 spectral eigenframe transform whenever F_oo is symmetric and
// the projected operator matches the full operator (opposite-spin or antisymmetric same-spin RHS),
// with a BLAS3 Jacobi-preconditioned CG fallback that fails closed if it does not converge.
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
  double max_b = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    b[k] = negate_rhs ? -rhs[k] : rhs[k];
    max_b = std::max(max_b, std::abs(b[k]));
  }
  zero_diag_occ(b);
  if (max_b == 0.0) return x;

  // Check if F_oo is diagonal (fast 1-step exact solve) and symmetric.
  bool offdiag_nonzero = false;
  bool foo_symmetric = true;
  for (std::size_t i = 0; i < o1; ++i) {
    for (std::size_t k = 0; k < o1; ++k) {
      if (i != k && std::abs(foo1[i * o1 + k]) > 1.0e-15) offdiag_nonzero = true;
      if (std::abs(foo1[i * o1 + k] - foo1[k * o1 + i]) >
          1.0e-12 * std::max(1.0, std::abs(foo1[i * o1 + k]))) {
        foo_symmetric = false;
      }
    }
  }
  for (std::size_t j = 0; j < o2; ++j) {
    for (std::size_t l = 0; l < o2; ++l) {
      if (j != l && std::abs(foo2[j * o2 + l]) > 1.0e-15) offdiag_nonzero = true;
      if (std::abs(foo2[j * o2 + l] - foo2[l * o2 + j]) >
          1.0e-12 * std::max(1.0, std::abs(foo2[j * o2 + l]))) {
        foo_symmetric = false;
      }
    }
  }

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
            if (!std::isfinite(gap) || std::abs(gap) <= 1.0e-15) {
              throw std::runtime_error(
                  "solve_ump2_linear_system: singular or non-finite orbital energy denominator");
            }
            zij[a * v2 + b] = rij[a * v2 + b] / gap;
          }
        }
      }
    }
  };

  if (!offdiag_nonzero) {
    apply_inv_diag(b, x);
    return x;
  }

  // Exact 0-iteration spectral eigenframe solve:
  // Valid when F_oo is symmetric and either opposite-spin or same-spin with an
  // antisymmetric RHS (where orthogonal transforms preserve X[i,i]=0 identically).
  bool spectral_admissible = foo_symmetric;
  if (spectral_admissible && same_spin_antisym) {
    if (o1 != o2 || v1 != v2) {
      spectral_admissible = false;
    } else {
      const double asym_tol = 1.0e-13 * std::max(1.0, max_b);
      for (std::size_t i = 0; i < o1 && spectral_admissible; ++i) {
        for (std::size_t j = i + 1; j < o2 && spectral_admissible; ++j) {
          const double* bij = b.data() + (i * o2 + j) * vv;
          const double* bji = b.data() + (j * o2 + i) * vv;
          for (std::size_t ab = 0; ab < vv; ++ab) {
            if (std::abs(bij[ab] + bji[ab]) > asym_tol) {
              spectral_admissible = false;
              break;
            }
          }
        }
      }
      for (std::size_t k = 0; k < foo1.size() && spectral_admissible; ++k) {
        if (std::abs(foo1[k] - foo2[k]) > 1.0e-12 * std::max(1.0, std::abs(foo1[k]))) {
          spectral_admissible = false;
        }
      }
    }
  }

  if (spectral_admissible) {
    const auto eig1 = tensor::cpu_symmetric_eigen(foo1, o1);
    const auto eig2 = (o1 == o2 && foo1 == foo2) ? eig1 : tensor::cpu_symmetric_eigen(foo2, o2);
    bool gaps_ok = true;
    for (std::size_t m = 0; m < o1 && gaps_ok; ++m) {
      for (std::size_t n_idx = 0; n_idx < o2 && gaps_ok; ++n_idx) {
        if (same_spin_antisym && m == n_idx) continue;
        const double e_mn = eig1.values[m] + eig2.values[n_idx];
        for (std::size_t a = 0; a < v1 && gaps_ok; ++a) {
          for (std::size_t b_idx = 0; b_idx < v2; ++b_idx) {
            const double gap = eps_v1[a] + eps_v2[b_idx] - e_mn;
            if (!std::isfinite(gap) || std::abs(gap) <= 1.0e-14) {
              gaps_ok = false;
              break;
            }
          }
        }
      }
    }
    if (gaps_ok) {
      std::vector<double> tmp1(n, 0.0);
      std::vector<double> b_can(n, 0.0);
      tensor::cpu_gemm('T', 'N', o1, o2 * vv, o1, eig1.vectors.data(), b.data(), tmp1.data(), 1.0,
                       0.0);
      for (std::size_t m = 0; m < o1; ++m) {
        const std::size_t off = m * o2 * vv;
        tensor::cpu_gemm('T', 'N', o2, vv, o2, eig2.vectors.data(), tmp1.data() + off,
                         b_can.data() + off, 1.0, 0.0);
      }
      for (std::size_t m = 0; m < o1; ++m) {
        for (std::size_t n_idx = 0; n_idx < o2; ++n_idx) {
          double* slice = b_can.data() + (m * o2 + n_idx) * vv;
          if (same_spin_antisym && m == n_idx) {
            std::fill_n(slice, vv, 0.0);
            continue;
          }
          const double e_mn = eig1.values[m] + eig2.values[n_idx];
          for (std::size_t a = 0; a < v1; ++a) {
            const double ea = eps_v1[a];
            for (std::size_t b_idx = 0; b_idx < v2; ++b_idx) {
              slice[a * v2 + b_idx] /= (ea + eps_v2[b_idx] - e_mn);
            }
          }
        }
      }
      for (std::size_t m = 0; m < o1; ++m) {
        const std::size_t off = m * o2 * vv;
        tensor::cpu_gemm('N', 'N', o2, vv, o2, eig2.vectors.data(), b_can.data() + off,
                         tmp1.data() + off, 1.0, 0.0);
      }
      tensor::cpu_gemm('N', 'N', o1, o2 * vv, o1, eig1.vectors.data(), tmp1.data(), x.data(), 1.0,
                       0.0);
      zero_diag_occ(x);
      return x;
    }
  }

  // Fallback: Jacobi-preconditioned Conjugate Gradient (operator L is SPD on the active space).
  apply_inv_diag(b, x);
  std::vector<double> ax, r(n, 0.0), z, p, ap;
  apply_ump2_linear_op(o1, o2, v1, v2, foo1, foo2, eps_v1, eps_v2, x, ax);
  zero_diag_occ(ax);
  double b_norm2 = 0.0, r_norm2 = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    r[k] = b[k] - ax[k];
    b_norm2 += b[k] * b[k];
    r_norm2 += r[k] * r[k];
  }
  const double tol2 = 1.0e-26 * std::max(1.0, b_norm2);
  if (r_norm2 <= tol2) return x;
  apply_inv_diag(r, z);
  p = z;
  double rz = 0.0;
  for (std::size_t k = 0; k < n; ++k) rz += r[k] * z[k];
  bool converged = false;
  for (std::size_t iter = 0; iter < 512; ++iter) {
    apply_ump2_linear_op(o1, o2, v1, v2, foo1, foo2, eps_v1, eps_v2, p, ap);
    zero_diag_occ(ap);
    double pap = 0.0;
    for (std::size_t k = 0; k < n; ++k) pap += p[k] * ap[k];
    if (!std::isfinite(pap) || std::abs(pap) <= 1.0e-300) break;
    const double alpha = rz / pap;
    r_norm2 = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      x[k] += alpha * p[k];
      r[k] -= alpha * ap[k];
      r_norm2 += r[k] * r[k];
    }
    if (std::isfinite(r_norm2) && r_norm2 <= tol2) {
      converged = true;
      break;
    }
    apply_inv_diag(r, z);
    double rz_new = 0.0;
    for (std::size_t k = 0; k < n; ++k) rz_new += r[k] * z[k];
    if (!std::isfinite(rz_new) || std::abs(rz) <= 1.0e-300) break;
    const double beta = rz_new / rz;
    for (std::size_t k = 0; k < n; ++k) p[k] = z[k] + beta * p[k];
    rz = rz_new;
  }
  if (!converged || !std::isfinite(r_norm2) || r_norm2 > tol2) {
    throw std::runtime_error(
        "solve_ump2_linear_system: localized UMP2 linear solver failed to converge");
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
    }
  }
  // bar_foo1[i, k] -= sum_{j, ab} bar_y[i, j*vv] * x[k, j*vv]
  tensor::cpu_gemm('N', 'T', o1, o1, o2 * vv, bar_y.data(), x.data(), bar_foo1.data(), -1.0, 1.0);
  // bar_foo2[j, l] -= sum_{i, ab} bar_y[i, j, ab] * x[i, l, ab]
  for (std::size_t i = 0; i < o1; ++i) {
    const std::size_t off = i * o2 * vv;
    tensor::cpu_gemm('N', 'T', o2, o2, vv, bar_y.data() + off, x.data() + off, bar_foo2.data(),
                     -1.0, 1.0);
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

}  // namespace generativeqc::local_cc::local_f12_uhf_ops
