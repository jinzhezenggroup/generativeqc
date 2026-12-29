#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_mp2_opp_spin_cpu.hpp"
#include "f12/generated_f12_mp2_same_spin_cpu.hpp"
#include "f12/generated_f12_robust_df_pair_cpu.hpp"
#include "f12/generated_f12_ucc_f12_ab_cpu.hpp"
#include "f12/generated_f12_ucc_f12_ss_cpu.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/f12_ccsd_uhf_internal.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_pair_parallel.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/f12_trial_amplitudes.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"
#include "runtime/f12_profile.hpp"
#include "tensor/cpu_gemm_compensated.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {
namespace {

thread_local const tensor::CpuLinalgPlan* g_uccsd_linalg_plan = nullptr;
thread_local bool g_uccsd_use_compensated_pair_gemm = false;
#if GENERATIVEQC_HAS_CUDA
thread_local detail::RobustDfPairCudaEvaluator* g_uccsd_cuda_rdf = nullptr;
thread_local int g_uccsd_cuda_device = -1;
#endif

}  // namespace

namespace detail {

ScopedUccsdLinalgPlan::ScopedUccsdLinalgPlan(const tensor::CpuLinalgPlan& plan,
                                             bool use_compensated_pair_gemm) noexcept
    : previous_(g_uccsd_linalg_plan),
      previous_compensated_(g_uccsd_use_compensated_pair_gemm)
#if GENERATIVEQC_HAS_CUDA
      ,
      previous_cuda_rdf_(g_uccsd_cuda_rdf),
      previous_cuda_device_(g_uccsd_cuda_device)
#endif
{
  g_uccsd_linalg_plan = &plan;
  g_uccsd_use_compensated_pair_gemm = use_compensated_pair_gemm;
}

ScopedUccsdLinalgPlan::~ScopedUccsdLinalgPlan() noexcept {
  g_uccsd_linalg_plan = previous_;
  g_uccsd_use_compensated_pair_gemm = previous_compensated_;
#if GENERATIVEQC_HAS_CUDA
  g_uccsd_cuda_rdf = previous_cuda_rdf_;
  g_uccsd_cuda_device = previous_cuda_device_;
#endif
}

void ScopedUccsdLinalgPlan::set_compensated_pair_gemm(bool enable) noexcept {
  g_uccsd_use_compensated_pair_gemm = enable;
}

#if GENERATIVEQC_HAS_CUDA
void ScopedUccsdLinalgPlan::set_cuda_rdf(RobustDfPairCudaEvaluator* eval) noexcept {
  g_uccsd_cuda_rdf = eval;
}

void ScopedUccsdLinalgPlan::set_cuda_device(int dev) noexcept { g_uccsd_cuda_device = dev; }
#endif

void dispatch_uccsd_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                         double alpha, const double* a, std::size_t lda, const double* b,
                         std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_uccsd_linalg_plan != nullptr ? *g_uccsd_linalg_plan : default_plan;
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

void dispatch_uccsd_pair_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                              std::size_t k, double alpha, const double* a, std::size_t lda,
                              const double* b, std::size_t ldb, double beta, double* c,
                              std::size_t ldc) {
  if (!g_uccsd_use_compensated_pair_gemm) {
    dispatch_uccsd_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#if GENERATIVEQC_HAS_CUDA
  if (g_uccsd_cuda_device >= 0 && m * n >= 1024 && m * n * k >= 8192) {
    dd_gemm_cuda(g_uccsd_cuda_device, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c,
                 ldc);
    return;
  }
#endif
  tensor::cpu_gemm_compensated(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

bool solve_linear_system_uhf(std::vector<double> a, std::vector<double>& b, std::size_t n) {
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::abs(a[row * n + col]);
      if (cand > best) {
        best = cand;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1.0e-14) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t j = col; j < n; ++j) std::swap(a[col * n + j], a[pivot * n + j]);
      std::swap(b[col], b[pivot]);
    }
    const double diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a[row * n + col] / diag;
      a[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) a[row * n + j] -= factor * a[col * n + j];
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = b[row];
    for (std::size_t j = row + 1; j < n; ++j) sum -= a[row * n + j] * b[j];
    b[row] = sum / a[row * n + row];
    if (!std::isfinite(b[row])) return false;
  }
  return true;
}

// Evaluate Dunlap robust DF two-electron integral matrix M[p, q] = <p_left q_right | op | i j>
// across arbitrary (possibly opposite-spin) left/right RI slices via compiler-emitted TensorIR AOT.
std::vector<double> build_robust_df_pair_matrix_uhf(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_rows, std::size_t row_off,
    std::size_t n_cols, std::size_t col_off, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_op_i,
    const std::vector<double>& raw_op_j, const std::vector<double>& metric_op,
    const tensor::CpuLinalgPlan& plan) {
  (void)plan;
  std::vector<double> fit_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> raw_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> fit_j_sub(n_aux * n_cols, 0.0);
  std::vector<double> raw_j_sub(n_aux * n_cols, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(fit_i.data() + a * n_ri + row_off, n_rows, fit_i_sub.data() + a * n_rows);
    std::copy_n(raw_op_i.data() + a * n_ri + row_off, n_rows, raw_i_sub.data() + a * n_rows);
    std::copy_n(fit_j.data() + a * n_ri + col_off, n_cols, fit_j_sub.data() + a * n_cols);
    std::copy_n(raw_op_j.data() + a * n_ri + col_off, n_cols, raw_j_sub.data() + a * n_cols);
  }
#if GENERATIVEQC_HAS_CUDA
  if (g_uccsd_cuda_rdf != nullptr) {
    return g_uccsd_cuda_rdf->eval(n_aux, n_rows, n_cols, fit_i_sub, fit_j_sub, raw_i_sub, raw_j_sub,
                                  metric_op);
  }
#endif
  namespace rdf_aot = generativeqc::f12::robust_df_pair_aot;
  rdf_aot::robust_df_pair_primal_Inputs in{};
  in.fit_left = fit_i_sub.data();
  in.raw_left = raw_i_sub.data();
  in.fit_right = fit_j_sub.data();
  in.raw_right = raw_j_sub.data();
  in.metric = metric_op.data();
  std::vector<double> arena(rdf_aot::robust_df_pair_primal_arena_elements(n_aux, n_rows, n_cols),
                            0.0);
  const auto out = rdf_aot::run_robust_df_pair_primal_cpu(n_aux, n_rows, n_cols, in, arena.data(),
                                                          arena.size(), &dispatch_uccsd_pair_gemm);
  return std::vector<double>(out.matrix, out.matrix + n_rows * n_cols);
}

// Exact compiler-derived reverse-mode VJP of build_robust_df_pair_matrix_uhf across possibly
// distinct left/right spin channels (alpha/alpha, beta/beta, or alpha/beta).
void pullback_robust_df_pair_matrix_uhf(
    std::size_t n_aux, std::size_t n_occ_left, std::size_t n_occ_right, std::size_t n_ri,
    std::size_t i_occ, std::size_t j_occ, std::size_t n_rows, std::size_t row_off,
    std::size_t n_cols, std::size_t col_off, const std::vector<double>& bar_m,
    const std::vector<double>& fit_i, const std::vector<double>& fit_j,
    const std::vector<double>& raw_op_i, const std::vector<double>& raw_op_j,
    const std::vector<double>& metric_op, std::vector<double>& bar_fit_left,
    std::vector<double>& bar_fit_right, std::vector<double>& bar_raw_left,
    std::vector<double>& bar_raw_right, std::vector<double>& bar_metric_op,
    const tensor::CpuLinalgPlan& plan) {
  (void)plan;
  std::vector<double> fit_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> raw_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> fit_j_sub(n_aux * n_cols, 0.0);
  std::vector<double> raw_j_sub(n_aux * n_cols, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(fit_i.data() + a * n_ri + row_off, n_rows, fit_i_sub.data() + a * n_rows);
    std::copy_n(raw_op_i.data() + a * n_ri + row_off, n_rows, raw_i_sub.data() + a * n_rows);
    std::copy_n(fit_j.data() + a * n_ri + col_off, n_cols, fit_j_sub.data() + a * n_cols);
    std::copy_n(raw_op_j.data() + a * n_ri + col_off, n_cols, raw_j_sub.data() + a * n_cols);
  }
#if GENERATIVEQC_HAS_CUDA
  if (g_uccsd_cuda_rdf != nullptr) {
    std::vector<double> bfi, bri, bfj, brj, bm;
    g_uccsd_cuda_rdf->pullback(n_aux, n_rows, n_cols, bar_m, fit_i_sub, fit_j_sub, raw_i_sub,
                               raw_j_sub, metric_op, bfi, bri, bfj, brj, bm);
    for (std::size_t k = 0; k < n_aux * n_aux; ++k) bar_metric_op[k] += bm[k];
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst_fi = bar_fit_left.data() + (a * n_occ_left + i_occ) * n_ri + row_off;
      double* dst_ri = bar_raw_left.data() + (a * n_occ_left + i_occ) * n_ri + row_off;
      for (std::size_t r = 0; r < n_rows; ++r) {
        dst_fi[r] += bfi[a * n_rows + r];
        dst_ri[r] += bri[a * n_rows + r];
      }
      double* dst_fj = bar_fit_right.data() + (a * n_occ_right + j_occ) * n_ri + col_off;
      double* dst_rj = bar_raw_right.data() + (a * n_occ_right + j_occ) * n_ri + col_off;
      for (std::size_t c = 0; c < n_cols; ++c) {
        dst_fj[c] += bfj[a * n_cols + c];
        dst_rj[c] += brj[a * n_cols + c];
      }
    }
    return;
  }
#endif
  namespace rdf_aot = generativeqc::f12::robust_df_pair_aot;
  rdf_aot::robust_df_pair_vjp_Inputs in{};
  in.bar_matrix = bar_m.data();
  in.fit_left = fit_i_sub.data();
  in.raw_left = raw_i_sub.data();
  in.fit_right = fit_j_sub.data();
  in.raw_right = raw_j_sub.data();
  in.metric = metric_op.data();
  std::vector<double> arena(rdf_aot::robust_df_pair_vjp_arena_elements(n_aux, n_rows, n_cols), 0.0);
  const auto out = rdf_aot::run_robust_df_pair_vjp_cpu(n_aux, n_rows, n_cols, in, arena.data(),
                                                       arena.size(), &dispatch_uccsd_pair_gemm);
  for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
    bar_metric_op[k] += out.bar_metric[k];
  }
  for (std::size_t a = 0; a < n_aux; ++a) {
    double* dst_fi = bar_fit_left.data() + (a * n_occ_left + i_occ) * n_ri + row_off;
    double* dst_ri = bar_raw_left.data() + (a * n_occ_left + i_occ) * n_ri + row_off;
    for (std::size_t r = 0; r < n_rows; ++r) {
      dst_fi[r] += out.bar_fit_left[a * n_rows + r];
      dst_ri[r] += out.bar_raw_left[a * n_rows + r];
    }
    double* dst_fj = bar_fit_right.data() + (a * n_occ_right + j_occ) * n_ri + col_off;
    double* dst_rj = bar_raw_right.data() + (a * n_occ_right + j_occ) * n_ri + col_off;
    for (std::size_t c = 0; c < n_cols; ++c) {
      dst_fj[c] += out.bar_fit_right[a * n_cols + c];
      dst_rj[c] += out.bar_raw_right[a * n_cols + c];
    }
  }
}

// Apply opposite-spin fixed-cusp dressing: 3/8 * M + 1/8 * S_ab * M^T * S_ab ([n_ri, n_ri]).
std::vector<double> dress_opp_spin_ri(std::size_t n_ri, const std::vector<double>& mat,
                                      const std::vector<double>& s_ab,
                                      const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, s_ab.data(), mat.data(), tmp.data(), 1.0, 0.0, plan);
  std::vector<double> swapped(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, tmp.data(), s_ab.data(), swapped.data(), 1.0, 0.0,
                   plan);
  std::vector<double> out(n_ri * n_ri, 0.0);
  for (std::size_t k = 0; k < n_ri * n_ri; ++k) out[k] = 0.375 * mat[k] + 0.125 * swapped[k];
  return out;
}

// Exact reverse-mode VJP of dress_opp_spin_ri: returns bar_mat and accumulates into bar_s_ab.
std::vector<double> pullback_dress_opp_spin_ri(std::size_t n_ri, const std::vector<double>& bar_out,
                                               const std::vector<double>& mat,
                                               const std::vector<double>& s_ab,
                                               std::vector<double>& bar_s_ab,
                                               const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, s_ab.data(), mat.data(), tmp.data(), 1.0, 0.0, plan);
  std::vector<double> bar_swapped(n_ri * n_ri, 0.0);
  for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_swapped[k] = 0.125 * bar_out[k];
  // swapped = tmp * s_ab -> bar_tmp = bar_swapped * s_ab^T, bar_s_ab += tmp^T * bar_swapped.
  std::vector<double> bar_tmp(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, bar_swapped.data(), s_ab.data(), bar_tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, tmp.data(), bar_swapped.data(), bar_s_ab.data(), 1.0,
                   1.0, plan);
  // tmp = s_ab * mat^T -> bar_s_ab += bar_tmp * mat, bar_mat += bar_tmp^T * s_ab.
  tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, bar_tmp.data(), mat.data(), bar_s_ab.data(), 1.0,
                   1.0, plan);
  std::vector<double> bar_mat(n_ri * n_ri, 0.0);
  for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_mat[k] = 0.375 * bar_out[k];
  tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, bar_tmp.data(), s_ab.data(), bar_mat.data(), 1.0,
                   1.0, plan);
  return bar_mat;
}

// Compute Lee-Taylor UHF T1, Janssen-Nielsen D1, max|t1|, max|t2|.
void compute_uhf_amplitude_diagnostics(std::size_t oa, std::size_t ob, std::size_t va,
                                       std::size_t vb, const std::vector<double>& t1a,
                                       const std::vector<double>& t1b,
                                       const std::vector<double>& t2aa,
                                       const std::vector<double>& t2ab,
                                       const std::vector<double>& t2bb,
                                       const tensor::CpuLinalgPlan& plan, double& t1_diag,
                                       double& d1_diag, double& max_t1, double& max_t2) {
  double frob_sq = 0.0;
  max_t1 = 0.0;
  for (double v : t1a) {
    frob_sq += v * v;
    (void)core::update_finite_max_abs(max_t1, v);
  }
  for (double v : t1b) {
    frob_sq += v * v;
    (void)core::update_finite_max_abs(max_t1, v);
  }
  // Lee-Taylor / Jayatilaka-Lee unrestricted spin-orbital T1 diagnostic:
  //   T1 = sqrt((||t1a||_F^2 + ||t1b||_F^2) / (2 * (oa + ob))),
  // matching closed-shell T1 = ||t1||_F / sqrt(2 * n_occ) when t1a == t1b.
  const std::size_t n_elec = oa + ob;
  t1_diag = n_elec > 0 ? std::sqrt(frob_sq / (2.0 * static_cast<double>(n_elec))) : 0.0;
  max_t2 = 0.0;
  for (double v : t2aa) (void)core::update_finite_max_abs(max_t2, v);
  for (double v : t2ab) (void)core::update_finite_max_abs(max_t2, v);
  for (double v : t2bb) (void)core::update_finite_max_abs(max_t2, v);

  auto spectral_norm = [&](std::size_t o, std::size_t v, const std::vector<double>& t1) -> double {
    if (o == 0 || v == 0) return 0.0;
    std::vector<double> gram(o * o, 0.0);
    tensor::cpu_gemm('N', 'T', o, o, v, t1.data(), t1.data(), gram.data(), 1.0, 0.0, plan);
    for (std::size_t i = 0; i < o; ++i) {
      for (std::size_t j = i + 1; j < o; ++j) {
        const double sym = 0.5 * (gram[i * o + j] + gram[j * o + i]);
        gram[i * o + j] = sym;
        gram[j * o + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), o, plan);
    double max_ev = 0.0;
    for (double ev : eig.values) max_ev = std::max(max_ev, ev);
    return std::sqrt(max_ev);
  };
  d1_diag = std::max(spectral_norm(oa, va, t1a), spectral_norm(ob, vb, t1b));
}

// Canonical antisymmetrized spin-orbital physicists' ERI blocks built from DF factors B_a, B_b
// (ZERO O(V^4) allocation: gvvvv is never formed; the 4-virtual ladder streams via AOT tiles).
UccsdIntegrals build_uccsd_integrals(
    const std::vector<std::size_t>& active_occ_a, const std::vector<std::size_t>& active_occ_b,
    std::size_t oa_full, std::size_t ob_full, std::size_t va, std::size_t vb, std::size_t n_aux,
    std::size_t n_ri, const std::vector<double>& fock_ri_a, const std::vector<double>& fock_ri_b,
    const std::vector<double>& b_mo_a, const std::vector<double>& b_mo_b,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = active_occ_a.size();
  const std::size_t ob = active_occ_b.size();
  const std::size_t n_mo = oa_full + va;
  UccsdIntegrals g;
  g.oa = oa;
  g.ob = ob;
  g.va = va;
  g.vb = vb;
  g.oa_full = oa_full;
  g.ob_full = ob_full;
  g.n_mo = n_mo;
  g.n_aux = n_aux;
  g.active_occ_a = active_occ_a;
  g.active_occ_b = active_occ_b;

  g.foo_a.assign(oa * oa, 0.0);
  g.fov_a.assign(oa * va, 0.0);
  g.fvv_a.assign(va * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i) {
    const std::size_t ifull = active_occ_a[i];
    for (std::size_t j = 0; j < oa; ++j) {
      g.foo_a[i * oa + j] = fock_ri_a[ifull * n_ri + active_occ_a[j]];
    }
    for (std::size_t a = 0; a < va; ++a) {
      g.fov_a[i * va + a] = fock_ri_a[ifull * n_ri + (oa_full + a)];
    }
  }
  for (std::size_t a = 0; a < va; ++a) {
    for (std::size_t b = 0; b < va; ++b) {
      g.fvv_a[a * va + b] = fock_ri_a[(oa_full + a) * n_ri + (oa_full + b)];
    }
  }
  g.foo_b.assign(ob * ob, 0.0);
  g.fov_b.assign(ob * vb, 0.0);
  g.fvv_b.assign(vb * vb, 0.0);
  for (std::size_t i = 0; i < ob; ++i) {
    const std::size_t ifull = active_occ_b[i];
    for (std::size_t j = 0; j < ob; ++j) {
      g.foo_b[i * ob + j] = fock_ri_b[ifull * n_ri + active_occ_b[j]];
    }
    for (std::size_t a = 0; a < vb; ++a) {
      g.fov_b[i * vb + a] = fock_ri_b[ifull * n_ri + (ob_full + a)];
    }
  }
  for (std::size_t a = 0; a < vb; ++a) {
    for (std::size_t b = 0; b < vb; ++b) {
      g.fvv_b[a * vb + b] = fock_ri_b[(ob_full + a) * n_ri + (ob_full + b)];
    }
  }

  g.ba_oo.assign(n_aux * oa * oa, 0.0);
  g.ba_ov.assign(n_aux * oa * va, 0.0);
  g.ba_vv.assign(n_aux * va * va, 0.0);
  g.bb_oo.assign(n_aux * ob * ob, 0.0);
  g.bb_ov.assign(n_aux * ob * vb, 0.0);
  g.bb_vv.assign(n_aux * vb * vb, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* pa = b_mo_a.data() + p * n_mo * n_mo;
    const double* pb = b_mo_b.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < oa; ++j) {
        g.ba_oo[(p * oa + i) * oa + j] = pa[ifull * n_mo + active_occ_a[j]];
      }
      std::copy_n(pa + ifull * n_mo + oa_full, va, g.ba_ov.data() + (p * oa + i) * va);
    }
    for (std::size_t a = 0; a < va; ++a) {
      std::copy_n(pa + (oa_full + a) * n_mo + oa_full, va, g.ba_vv.data() + (p * va + a) * va);
    }
    for (std::size_t i = 0; i < ob; ++i) {
      const std::size_t ifull = active_occ_b[i];
      for (std::size_t j = 0; j < ob; ++j) {
        g.bb_oo[(p * ob + i) * ob + j] = pb[ifull * n_mo + active_occ_b[j]];
      }
      std::copy_n(pb + ifull * n_mo + ob_full, vb, g.bb_ov.data() + (p * ob + i) * vb);
    }
    for (std::size_t a = 0; a < vb; ++a) {
      std::copy_n(pb + (ob_full + a) * n_mo + ob_full, vb, g.bb_vv.data() + (p * vb + a) * vb);
    }
  }

  auto df_chem = [&](const std::vector<double>& lhs, std::size_t n1, const std::vector<double>& rhs,
                     std::size_t n2) {
    std::vector<double> out(n1 * n2, 0.0);
    if (n1 > 0 && n2 > 0) {
      tensor::cpu_gemm('T', 'N', n1, n2, n_aux, lhs.data(), rhs.data(), out.data(), 1.0, 0.0, plan);
    }
    return out;
  };

  // Chemists' integrals: (oo|oo), (oo|ov), (ov|ov), (oo|vv), (ov|vv).
  const auto c_oooo_aa = df_chem(g.ba_oo, oa * oa, g.ba_oo, oa * oa);
  const auto c_oooo_bb = df_chem(g.bb_oo, ob * ob, g.bb_oo, ob * ob);
  const auto c_oooo_ab = df_chem(g.ba_oo, oa * oa, g.bb_oo, ob * ob);

  const auto c_ooov_aa = df_chem(g.ba_oo, oa * oa, g.ba_ov, oa * va);
  const auto c_ooov_bb = df_chem(g.bb_oo, ob * ob, g.bb_ov, ob * vb);
  const auto c_ooov_ab = df_chem(g.ba_oo, oa * oa, g.bb_ov, ob * vb);
  const auto c_ooov_ba = df_chem(g.bb_oo, ob * ob, g.ba_ov, oa * va);

  const auto c_ovov_aa = df_chem(g.ba_ov, oa * va, g.ba_ov, oa * va);
  const auto c_ovov_bb = df_chem(g.bb_ov, ob * vb, g.bb_ov, ob * vb);
  const auto c_ovov_ab = df_chem(g.ba_ov, oa * va, g.bb_ov, ob * vb);

  const auto c_oovv_aa = df_chem(g.ba_oo, oa * oa, g.ba_vv, va * va);
  const auto c_oovv_bb = df_chem(g.bb_oo, ob * ob, g.bb_vv, vb * vb);
  const auto c_oovv_ab = df_chem(g.ba_oo, oa * oa, g.bb_vv, vb * vb);
  const auto c_oovv_ba = df_chem(g.bb_oo, ob * ob, g.ba_vv, va * va);

  // goooo: <mn||ij> = (mi|nj) - (mj|ni) for same spin, (mi|nj) for ab.
  g.goooo_aa.assign(oa * oa * oa * oa, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j)
          g.goooo_aa[((m * oa + n) * oa + i) * oa + j] =
              c_oooo_aa[(m * oa + i) * (oa * oa) + (n * oa + j)] -
              c_oooo_aa[(m * oa + j) * (oa * oa) + (n * oa + i)];

  g.goooo_bb.assign(ob * ob * ob * ob, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          g.goooo_bb[((m * ob + n) * ob + i) * ob + j] =
              c_oooo_bb[(m * ob + i) * (ob * ob) + (n * ob + j)] -
              c_oooo_bb[(m * ob + j) * (ob * ob) + (n * ob + i)];

  g.goooo_ab.assign(oa * ob * oa * ob, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          g.goooo_ab[((m * ob + n) * oa + i) * ob + j] =
              c_oooo_ab[(m * oa + i) * (ob * ob) + (n * ob + j)];

  // gooov: <mn||ie> = (mi|ne) - (me|ni) for same spin, (mi|ne) for ab/ba.
  g.gooov_aa.assign(oa * oa * oa * va, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < va; ++e)
          g.gooov_aa[((m * oa + n) * oa + i) * va + e] =
              c_ooov_aa[(m * oa + i) * (oa * va) + (n * va + e)] -
              c_ooov_aa[(n * oa + i) * (oa * va) + (m * va + e)];

  g.gooov_bb.assign(ob * ob * ob * vb, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < vb; ++e)
          g.gooov_bb[((m * ob + n) * ob + i) * vb + e] =
              c_ooov_bb[(m * ob + i) * (ob * vb) + (n * vb + e)] -
              c_ooov_bb[(n * ob + i) * (ob * vb) + (m * vb + e)];

  g.gooov_ab.assign(oa * ob * oa * vb, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < vb; ++e)
          g.gooov_ab[((m * ob + n) * oa + i) * vb + e] =
              c_ooov_ab[(m * oa + i) * (ob * vb) + (n * vb + e)];

  g.gooov_ba.assign(ob * oa * ob * va, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < va; ++e)
          g.gooov_ba[((m * oa + n) * ob + i) * va + e] =
              c_ooov_ba[(m * ob + i) * (oa * va) + (n * va + e)];

  // goovv: <ij||ab> = (ia|jb) - (ib|ja) for same spin, (ia|jb) for ab.
  g.goovv_aa.assign(oa * oa * va * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          g.goovv_aa[((i * oa + j) * va + a) * va + b] =
              c_ovov_aa[(i * va + a) * (oa * va) + (j * va + b)] -
              c_ovov_aa[(i * va + b) * (oa * va) + (j * va + a)];

  g.goovv_bb.assign(ob * ob * vb * vb, 0.0);
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          g.goovv_bb[((i * ob + j) * vb + a) * vb + b] =
              c_ovov_bb[(i * vb + a) * (ob * vb) + (j * vb + b)] -
              c_ovov_bb[(i * vb + b) * (ob * vb) + (j * vb + a)];

  g.goovv_ab.assign(oa * ob * va * vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          g.goovv_ab[((i * ob + j) * va + a) * vb + b] =
              c_ovov_ab[(i * va + a) * (ob * vb) + (j * vb + b)];

  // govov: <mb||je> = (mj|be) - (me|bj) for same spin, (mj|be) for ab/ba.
  g.govov_aa.assign(oa * va * oa * va, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < va; ++e)
          g.govov_aa[((m * va + b) * oa + j) * va + e] =
              c_oovv_aa[(m * oa + j) * (va * va) + (b * va + e)] -
              c_ovov_aa[(m * va + e) * (oa * va) + (j * va + b)];

  g.govov_bb.assign(ob * vb * ob * vb, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < vb; ++e)
          g.govov_bb[((m * vb + b) * ob + j) * vb + e] =
              c_oovv_bb[(m * ob + j) * (vb * vb) + (b * vb + e)] -
              c_ovov_bb[(m * vb + e) * (ob * vb) + (j * vb + b)];

  g.govov_ab.assign(oa * vb * oa * vb, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < vb; ++e)
          g.govov_ab[((m * vb + b) * oa + j) * vb + e] =
              c_oovv_ab[(m * oa + j) * (vb * vb) + (b * vb + e)];

  g.govov_ba.assign(ob * va * ob * va, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < va; ++e)
          g.govov_ba[((m * va + b) * ob + j) * va + e] =
              c_oovv_ba[(m * ob + j) * (va * va) + (b * va + e)];

  return g;
}

// Pull back UccsdIntegralCotangents into bar_fock_{alpha,beta} and bar_b_mo_corr_{alpha,beta}.
void pullback_uccsd_integrals(const UccsdIntegrals& g, const UccsdIntegralCotangents& bg,
                              std::size_t n_ri, MolecularF12UhfRiCotangents& cot,
                              const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb;
  const std::size_t oa_full = g.oa_full, ob_full = g.ob_full;
  const std::size_t n_mo = g.n_mo, n_aux = g.n_aux;
  for (std::size_t i = 0; i < oa; ++i) {
    const std::size_t ifull = g.active_occ_a[i];
    for (std::size_t j = 0; j < oa; ++j) {
      cot.bar_fock_alpha[ifull * n_ri + g.active_occ_a[j]] += bg.bar_foo_a[i * oa + j];
    }
    for (std::size_t a = 0; a < va; ++a) {
      cot.bar_fock_alpha[ifull * n_ri + (oa_full + a)] += bg.bar_fov_a[i * va + a];
    }
  }
  for (std::size_t a = 0; a < va; ++a) {
    for (std::size_t b = 0; b < va; ++b) {
      cot.bar_fock_alpha[(oa_full + a) * n_ri + (oa_full + b)] += bg.bar_fvv_a[a * va + b];
    }
  }
  for (std::size_t i = 0; i < ob; ++i) {
    const std::size_t ifull = g.active_occ_b[i];
    for (std::size_t j = 0; j < ob; ++j) {
      cot.bar_fock_beta[ifull * n_ri + g.active_occ_b[j]] += bg.bar_foo_b[i * ob + j];
    }
    for (std::size_t a = 0; a < vb; ++a) {
      cot.bar_fock_beta[ifull * n_ri + (ob_full + a)] += bg.bar_fov_b[i * vb + a];
    }
  }
  for (std::size_t a = 0; a < vb; ++a) {
    for (std::size_t b = 0; b < vb; ++b) {
      cot.bar_fock_beta[(ob_full + a) * n_ri + (ob_full + b)] += bg.bar_fvv_b[a * vb + b];
    }
  }

  std::vector<double> bar_c_oooo_aa(oa * oa * oa * oa, 0.0);
  std::vector<double> bar_c_oooo_bb(ob * ob * ob * ob, 0.0);
  std::vector<double> bar_c_oooo_ab(oa * oa * ob * ob, 0.0);
  std::vector<double> bar_c_ooov_aa(oa * oa * oa * va, 0.0);
  std::vector<double> bar_c_ooov_bb(ob * ob * ob * vb, 0.0);
  std::vector<double> bar_c_ooov_ab(oa * oa * ob * vb, 0.0);
  std::vector<double> bar_c_ooov_ba(ob * ob * oa * va, 0.0);
  std::vector<double> bar_c_ovov_aa(oa * va * oa * va, 0.0);
  std::vector<double> bar_c_ovov_bb(ob * vb * ob * vb, 0.0);
  std::vector<double> bar_c_ovov_ab(oa * va * ob * vb, 0.0);
  std::vector<double> bar_c_oovv_aa(oa * oa * va * va, 0.0);
  std::vector<double> bar_c_oovv_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> bar_c_oovv_ab(oa * oa * vb * vb, 0.0);
  std::vector<double> bar_c_oovv_ba(ob * ob * va * va, 0.0);

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j) {
          const double v = bg.bar_goooo_aa[((m * oa + n) * oa + i) * oa + j];
          bar_c_oooo_aa[(m * oa + i) * (oa * oa) + (n * oa + j)] += v;
          bar_c_oooo_aa[(m * oa + j) * (oa * oa) + (n * oa + i)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j) {
          const double v = bg.bar_goooo_bb[((m * ob + n) * ob + i) * ob + j];
          bar_c_oooo_bb[(m * ob + i) * (ob * ob) + (n * ob + j)] += v;
          bar_c_oooo_bb[(m * ob + j) * (ob * ob) + (n * ob + i)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          bar_c_oooo_ab[(m * oa + i) * (ob * ob) + (n * ob + j)] +=
              bg.bar_goooo_ab[((m * ob + n) * oa + i) * ob + j];

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < va; ++e) {
          const double v = bg.bar_gooov_aa[((m * oa + n) * oa + i) * va + e];
          bar_c_ooov_aa[(m * oa + i) * (oa * va) + (n * va + e)] += v;
          bar_c_ooov_aa[(n * oa + i) * (oa * va) + (m * va + e)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < vb; ++e) {
          const double v = bg.bar_gooov_bb[((m * ob + n) * ob + i) * vb + e];
          bar_c_ooov_bb[(m * ob + i) * (ob * vb) + (n * vb + e)] += v;
          bar_c_ooov_bb[(n * ob + i) * (ob * vb) + (m * vb + e)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < vb; ++e)
          bar_c_ooov_ab[(m * oa + i) * (ob * vb) + (n * vb + e)] +=
              bg.bar_gooov_ab[((m * ob + n) * oa + i) * vb + e];
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < va; ++e)
          bar_c_ooov_ba[(m * ob + i) * (oa * va) + (n * va + e)] +=
              bg.bar_gooov_ba[((m * oa + n) * ob + i) * va + e];

  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const double v = bg.bar_goovv_aa[((i * oa + j) * va + a) * va + b];
          bar_c_ovov_aa[(i * va + a) * (oa * va) + (j * va + b)] += v;
          bar_c_ovov_aa[(i * va + b) * (oa * va) + (j * va + a)] -= v;
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const double v = bg.bar_goovv_bb[((i * ob + j) * vb + a) * vb + b];
          bar_c_ovov_bb[(i * vb + a) * (ob * vb) + (j * vb + b)] += v;
          bar_c_ovov_bb[(i * vb + b) * (ob * vb) + (j * vb + a)] -= v;
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          bar_c_ovov_ab[(i * va + a) * (ob * vb) + (j * vb + b)] +=
              bg.bar_goovv_ab[((i * ob + j) * va + a) * vb + b];

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < va; ++e) {
          const double v = bg.bar_govov_aa[((m * va + b) * oa + j) * va + e];
          bar_c_oovv_aa[(m * oa + j) * (va * va) + (b * va + e)] += v;
          bar_c_ovov_aa[(m * va + e) * (oa * va) + (j * va + b)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < vb; ++e) {
          const double v = bg.bar_govov_bb[((m * vb + b) * ob + j) * vb + e];
          bar_c_oovv_bb[(m * ob + j) * (vb * vb) + (b * vb + e)] += v;
          bar_c_ovov_bb[(m * vb + e) * (ob * vb) + (j * vb + b)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < vb; ++e)
          bar_c_oovv_ab[(m * oa + j) * (vb * vb) + (b * vb + e)] +=
              bg.bar_govov_ab[((m * vb + b) * oa + j) * vb + e];
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < va; ++e)
          bar_c_oovv_ba[(m * ob + j) * (va * va) + (b * va + e)] +=
              bg.bar_govov_ba[((m * va + b) * ob + j) * va + e];

  std::vector<double> bar_ba_oo(n_aux * oa * oa, 0.0);
  std::vector<double> bar_ba_ov = bg.bar_ba_ov;
  std::vector<double> bar_ba_vv = bg.bar_ba_vv;
  std::vector<double> bar_bb_oo(n_aux * ob * ob, 0.0);
  std::vector<double> bar_bb_ov = bg.bar_bb_ov;
  std::vector<double> bar_bb_vv = bg.bar_bb_vv;

  auto pb_chem = [&](const std::vector<double>& lhs, std::size_t n1, const std::vector<double>& rhs,
                     std::size_t n2, const std::vector<double>& bar_c, std::vector<double>& bar_lhs,
                     std::vector<double>& bar_rhs) {
    if (n1 == 0 || n2 == 0) return;
    // C = lhs^T * rhs -> bar_lhs += rhs * bar_c^T, bar_rhs += lhs * bar_c.
    tensor::cpu_gemm('N', 'T', n_aux, n1, n2, rhs.data(), bar_c.data(), bar_lhs.data(), 1.0, 1.0,
                     plan);
    tensor::cpu_gemm('N', 'N', n_aux, n2, n1, lhs.data(), bar_c.data(), bar_rhs.data(), 1.0, 1.0,
                     plan);
  };
  pb_chem(g.ba_oo, oa * oa, g.ba_oo, oa * oa, bar_c_oooo_aa, bar_ba_oo, bar_ba_oo);
  pb_chem(g.bb_oo, ob * ob, g.bb_oo, ob * ob, bar_c_oooo_bb, bar_bb_oo, bar_bb_oo);
  pb_chem(g.ba_oo, oa * oa, g.bb_oo, ob * ob, bar_c_oooo_ab, bar_ba_oo, bar_bb_oo);

  pb_chem(g.ba_oo, oa * oa, g.ba_ov, oa * va, bar_c_ooov_aa, bar_ba_oo, bar_ba_ov);
  pb_chem(g.bb_oo, ob * ob, g.bb_ov, ob * vb, bar_c_ooov_bb, bar_bb_oo, bar_bb_ov);
  pb_chem(g.ba_oo, oa * oa, g.bb_ov, ob * vb, bar_c_ooov_ab, bar_ba_oo, bar_bb_ov);
  pb_chem(g.bb_oo, ob * ob, g.ba_ov, oa * va, bar_c_ooov_ba, bar_bb_oo, bar_ba_ov);

  pb_chem(g.ba_ov, oa * va, g.ba_ov, oa * va, bar_c_ovov_aa, bar_ba_ov, bar_ba_ov);
  pb_chem(g.bb_ov, ob * vb, g.bb_ov, ob * vb, bar_c_ovov_bb, bar_bb_ov, bar_bb_ov);
  pb_chem(g.ba_ov, oa * va, g.bb_ov, ob * vb, bar_c_ovov_ab, bar_ba_ov, bar_bb_ov);

  pb_chem(g.ba_oo, oa * oa, g.ba_vv, va * va, bar_c_oovv_aa, bar_ba_oo, bar_ba_vv);
  pb_chem(g.bb_oo, ob * ob, g.bb_vv, vb * vb, bar_c_oovv_bb, bar_bb_oo, bar_bb_vv);
  pb_chem(g.ba_oo, oa * oa, g.bb_vv, vb * vb, bar_c_oovv_ab, bar_ba_oo, bar_bb_vv);
  pb_chem(g.bb_oo, ob * ob, g.ba_vv, va * va, bar_c_oovv_ba, bar_bb_oo, bar_ba_vv);

  if (cot.bar_b_mo_corr_alpha.empty() && n_aux > 0 && n_mo > 0) {
    cot.bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
  }
  if (cot.bar_b_mo_corr_beta.empty() && n_aux > 0 && n_mo > 0) {
    cot.bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
  }
  for (std::size_t p = 0; p < n_aux; ++p) {
    double* dsta = cot.bar_b_mo_corr_alpha.data() + p * n_mo * n_mo;
    double* dstb = cot.bar_b_mo_corr_beta.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = g.active_occ_a[i];
      for (std::size_t j = 0; j < oa; ++j) {
        dsta[ifull * n_mo + g.active_occ_a[j]] += bar_ba_oo[(p * oa + i) * oa + j];
      }
      for (std::size_t a = 0; a < va; ++a) {
        dsta[ifull * n_mo + (oa_full + a)] += bar_ba_ov[(p * oa + i) * va + a];
      }
    }
    for (std::size_t a = 0; a < va; ++a) {
      for (std::size_t b = 0; b < va; ++b) {
        dsta[(oa_full + a) * n_mo + (oa_full + b)] += bar_ba_vv[(p * va + a) * va + b];
      }
    }
    for (std::size_t i = 0; i < ob; ++i) {
      const std::size_t ifull = g.active_occ_b[i];
      for (std::size_t j = 0; j < ob; ++j) {
        dstb[ifull * n_mo + g.active_occ_b[j]] += bar_bb_oo[(p * ob + i) * ob + j];
      }
      for (std::size_t a = 0; a < vb; ++a) {
        dstb[ifull * n_mo + (ob_full + a)] += bar_bb_ov[(p * ob + i) * vb + a];
      }
    }
    for (std::size_t a = 0; a < vb; ++a) {
      for (std::size_t b = 0; b < vb; ++b) {
        dstb[(ob_full + a) * n_mo + (ob_full + b)] += bar_bb_vv[(p * vb + a) * vb + b];
      }
    }
  }
}

MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options,
    int cuda_device_id) {
  if (options.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is defined only for closed-shell RHF singlets (#3202); "
        "use ConventionalT or TPlus for open-shell UHF");
  }
  if (options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
      !options.enable_f12) {
    throw std::invalid_argument(
        "F12TriplesModel::TPlusConventionalAmplitudes requires enable_f12=true for MP2-F12 "
        "scaling weights (#3602)");
  }
  if (options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
      !options.skip_f12_ccsd_amplitudes) {
    MolecularDfCcsdF12Options f12_opts = options;
    f12_opts.triples_model = F12TriplesModel::None;
    if (f12_opts.fused_force_weights.has_value()) {
      f12_opts.fused_force_weights->w_triples = 0.0;
    }
    auto res = compute_molecular_df_ccsd_f12b_uhf_cpu(obs_system, cabs_system, df_aux_system,
                                                      f12_opts, cuda_device_id);

    MolecularDfCcsdF12Options tp_opts = options;
    tp_opts.skip_f12_ccsd_amplitudes = true;
    tp_opts.skip_mp2_cabs_force_pullback = true;
    tp_opts.skip_delta_ccsd_force_pullback = true;
    if (tp_opts.fused_force_weights.has_value()) {
      const double wt = tp_opts.fused_force_weights->w_triples;
      tp_opts.fused_force_weights = MolecularDfCcsdF12Options::FusedForceWeights{0, 0, 0, 0, 0, wt};
    }
    auto tp = compute_molecular_df_ccsd_f12b_uhf_cpu(obs_system, cabs_system, df_aux_system,
                                                     tp_opts, cuda_device_id);

    res.conventional_triples_energy = tp.conventional_triples_energy;
    res.triples_energy = tp.triples_energy;
    res.effective_triples_model = tp.effective_triples_model;
    res.tplus_mp2_occ = std::move(tp.tplus_mp2_occ);
    res.tplus_f12_occ = std::move(tp.tplus_f12_occ);
    res.tplus_triples_occ = std::move(tp.tplus_triples_occ);
    res.tplus_scale_factors = std::move(tp.tplus_scale_factors);
    res.tplus_mp2_occ_alpha = std::move(tp.tplus_mp2_occ_alpha);
    res.tplus_f12_occ_alpha = std::move(tp.tplus_f12_occ_alpha);
    res.tplus_triples_occ_alpha = std::move(tp.tplus_triples_occ_alpha);
    res.tplus_scale_factors_alpha = std::move(tp.tplus_scale_factors_alpha);
    res.tplus_mp2_occ_beta = std::move(tp.tplus_mp2_occ_beta);
    res.tplus_f12_occ_beta = std::move(tp.tplus_f12_occ_beta);
    res.tplus_triples_occ_beta = std::move(tp.tplus_triples_occ_beta);
    res.tplus_scale_factors_beta = std::move(tp.tplus_scale_factors_beta);
    res.triples_telemetry = tp.triples_telemetry;
    res.total_energy += res.triples_energy;
    res.contraction_work += tp.contraction_work;
    if (options.mp2_f12.compute_forces) {
      if (options.fused_force_weights.has_value()) {
        for (std::size_t c = 0; c < res.total_forces.size(); ++c) {
          res.total_forces[c] += tp.total_forces[c];
        }
      } else {
        res.triples_forces = std::move(tp.triples_forces);
        for (std::size_t c = 0; c < res.total_forces.size(); ++c) {
          res.total_forces[c] += res.triples_forces[c];
        }
      }
    }
    return res;
  }

  const bool compute_forces = options.mp2_f12.compute_forces;
  const bool need_mp2_cabs_forces = compute_forces && !options.skip_mp2_cabs_force_pullback;
  const bool ccsd_f12_coupling =
      options.enable_f12 &&
      !(options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
        options.skip_f12_ccsd_amplitudes);
  const auto& plan = options.mp2_f12.linalg_plan;
  ScopedUccsdLinalgPlan scoped_plan(plan);

  namespace same_aot = generativeqc::f12::same_spin_generated;
  namespace opp_aot = generativeqc::f12::opp_spin_generated;
  namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;

  // 1. Prepare shared open-shell DF-UHF + CABS+ + correlation DF session.
  // When enable_f12 is false, ignore any caller-supplied CABS shells.
  MolecularDfMp2F12Options mp2_opts = options.mp2_f12;
  mp2_opts.unrestricted = true;
  core::System empty_cabs_sys;
  const core::System* effective_cabs_ptr = &cabs_system;
  if (!options.enable_f12) {
    mp2_opts.allow_empty_cabs = true;
    mp2_opts.skip_f12_geminals = true;
    empty_cabs_sys = obs_system;
    empty_cabs_sys.shells.clear();
    empty_cabs_sys.ecp_terms.clear();
    effective_cabs_ptr = &empty_cabs_sys;
  }
  const auto session = MolecularUhfF12ForceSession::prepare(
      obs_system, *effective_cabs_ptr, df_aux_system, compute_forces, mp2_opts, cuda_device_id);
  const auto& state = session.state();
  const bool use_comp_pairs =
      state.used_inverse_cholesky_whitening || state.needs_compensated_corr_pairs();
  scoped_plan.set_compensated_pair_gemm(use_comp_pairs);
#if GENERATIVEQC_HAS_CUDA
  scoped_plan.set_cuda_device(cuda_device_id);
  std::unique_ptr<detail::RobustDfPairCudaEvaluator> cuda_rdf_eval;
  if (cuda_device_id >= 0 && options.enable_f12) {
    cuda_rdf_eval =
        std::make_unique<detail::RobustDfPairCudaEvaluator>(cuda_device_id, use_comp_pairs);
    scoped_plan.set_cuda_rdf(cuda_rdf_eval.get());
  }
#endif
  const std::size_t oa_full = state.n_occ_alpha;
  const std::size_t ob_full = state.n_occ_beta;
  const std::size_t va = state.n_vir_alpha;
  const std::size_t vb = state.n_vir_beta;
  const std::size_t n_mo = state.n_mo_obs;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const auto& b_mo_a = session.b_mo_corr_alpha();
  const auto& b_mo_b = session.b_mo_corr_beta();
  const auto& fit_obs_a = session.fit_coul_obs_alpha();
  const auto& fit_obs_b = session.fit_coul_obs_beta();
  const auto& raw_obs_a = session.raw_coul_obs_alpha();
  const auto& raw_obs_b = session.raw_coul_obs_beta();

  // Resolve active occupied indices per spin channel (#3588 Part 1.2 / 2.2a): frozen core orbitals
  // stay in HF, extended Fock, CABS singles, P_OBS, and Q_12; MP2, CC, and triples correlate active
  // occupied orbitals only.
  const auto& frozen_b = options.mp2_f12.frozen_occupied_indices_beta.empty()
                             ? options.mp2_f12.frozen_occupied_indices
                             : options.mp2_f12.frozen_occupied_indices_beta;
  const auto occ_space_a = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs_alpha,
      state.orbital_energies_obs_alpha, oa_full, options.mp2_f12.n_frozen_core,
      options.mp2_f12.frozen_occupied_indices, options.mp2_f12.frozen_core_policy,
      options.mp2_f12.use_shell_character_frozen_core, options.mp2_f12.frozen_core_min_shell_gap_eh,
      plan, "compute_molecular_df_ccsd_f12b_uhf_cpu(alpha)", /*allow_empty=*/true, "alpha");
  const auto occ_space_b = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs_beta,
      state.orbital_energies_obs_beta, ob_full, options.mp2_f12.n_frozen_core, frozen_b,
      options.mp2_f12.frozen_core_policy, options.mp2_f12.use_shell_character_frozen_core,
      options.mp2_f12.frozen_core_min_shell_gap_eh, plan,
      "compute_molecular_df_ccsd_f12b_uhf_cpu(beta)", /*allow_empty=*/true, "beta");
  const auto& active_occ_a = occ_space_a.active_indices;
  const auto& active_occ_b = occ_space_b.active_indices;
  if (active_occ_a.empty() && active_occ_b.empty()) {
    throw std::invalid_argument(
        "compute_molecular_df_ccsd_f12b_uhf_cpu: frozen-core selection leaves zero active occupied "
        "orbitals");
  }
  validate_frozen_core_orbital_gap(oa_full, active_occ_a, state.fock_ri_alpha, n_ri,
                                   "compute_molecular_df_ccsd_f12b_uhf_cpu(alpha)");
  validate_frozen_core_orbital_gap(ob_full, active_occ_b, state.fock_ri_beta, n_ri,
                                   "compute_molecular_df_ccsd_f12b_uhf_cpu(beta)");
  const std::size_t oa = active_occ_a.size();
  const std::size_t ob = active_occ_b.size();
  const std::size_t n_frz = occ_space_a.frozen_indices.size();
  const std::size_t n_frz_b = occ_space_b.frozen_indices.size();
  std::vector<std::size_t> vir_a_full(va, 0), vir_b_full(vb, 0);
  for (std::size_t a = 0; a < va; ++a) vir_a_full[a] = oa_full + a;
  for (std::size_t b = 0; b < vb; ++b) vir_b_full[b] = ob_full + b;

  std::size_t total_work = 0;

  // 2. Spin-resolved CABS singles (0.5 * spatial formula per spin channel, full occupied space).
  double e_cabs_total = 0.0;
  std::vector<double> bar_fock_cabs_a(n_ri * n_ri, 0.0);
  std::vector<double> bar_fock_cabs_b(n_ri * n_ri, 0.0);
  if (options.enable_f12 && n_cabs > 0) {
    if (oa_full > 0) {
      const auto ca =
          solve_cabs_singles_cpu(oa_full, n_ri, state.fock_ri_alpha, compute_forces, plan);
      e_cabs_total += 0.5 * ca.energy;
      total_work += ca.contraction_work;
      if (compute_forces) {
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_fock_cabs_a[k] = 0.5 * ca.bar_fock[k];
      }
    }
    if (ob_full > 0) {
      const auto cb =
          solve_cabs_singles_cpu(ob_full, n_ri, state.fock_ri_beta, compute_forces, plan);
      e_cabs_total += 0.5 * cb.energy;
      total_work += cb.contraction_work;
      if (compute_forces) {
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_fock_cabs_b[k] = 0.5 * cb.bar_fock[k];
      }
    }
  }

  // 3. Build canonical UCCSD integrals and orbital energies on the active occupied space.
  const UccsdIntegrals g =
      build_uccsd_integrals(active_occ_a, active_occ_b, oa_full, ob_full, va, vb, n_aux, n_ri,
                            state.fock_ri_alpha, state.fock_ri_beta, b_mo_a, b_mo_b, plan);
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<detail::UhfCcsdCudaEngine> cuda_engine;
  bool used_cuda_engine = false;
  if (cuda_device_id >= 0) {
    detail::UccsdIntegralsView view{};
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
    cuda_engine = std::make_unique<detail::UhfCcsdCudaEngine>(
        cuda_device_id, view, options.mp2_f12.device_memory_budget_bytes);
    used_cuda_engine = true;
  }
  auto make_bg_view = [](UccsdIntegralCotangents& bg) {
    detail::UccsdIntegralCotangentsView v{};
    v.bar_foo_a = bg.bar_foo_a;
    v.bar_fov_a = bg.bar_fov_a;
    v.bar_fvv_a = bg.bar_fvv_a;
    v.bar_foo_b = bg.bar_foo_b;
    v.bar_fov_b = bg.bar_fov_b;
    v.bar_fvv_b = bg.bar_fvv_b;
    v.bar_goooo_aa = bg.bar_goooo_aa;
    v.bar_goooo_bb = bg.bar_goooo_bb;
    v.bar_goooo_ab = bg.bar_goooo_ab;
    v.bar_gooov_aa = bg.bar_gooov_aa;
    v.bar_gooov_bb = bg.bar_gooov_bb;
    v.bar_gooov_ab = bg.bar_gooov_ab;
    v.bar_gooov_ba = bg.bar_gooov_ba;
    v.bar_goovv_aa = bg.bar_goovv_aa;
    v.bar_goovv_bb = bg.bar_goovv_bb;
    v.bar_goovv_ab = bg.bar_goovv_ab;
    v.bar_govov_aa = bg.bar_govov_aa;
    v.bar_govov_bb = bg.bar_govov_bb;
    v.bar_govov_ab = bg.bar_govov_ab;
    v.bar_govov_ba = bg.bar_govov_ba;
    v.bar_ba_ov = bg.bar_ba_ov;
    v.bar_ba_vv = bg.bar_ba_vv;
    v.bar_bb_ov = bg.bar_bb_ov;
    v.bar_bb_vv = bg.bar_bb_vv;
    return v;
  };
#else
  (void)cuda_device_id;
#endif
  bool used_host_f12_energy_contractions = false;
  auto eval_uccsd_res = [&](const std::vector<double>& t1a_in, const std::vector<double>& t1b_in,
                            const std::vector<double>& t2aa_in, const std::vector<double>& t2ab_in,
                            const std::vector<double>& t2bb_in, std::size_t tile, double& e_out,
                            std::vector<double>& r1a_o, std::vector<double>& r1b_o,
                            std::vector<double>& r2aa_o, std::vector<double>& r2ab_o,
                            std::vector<double>& r2bb_o) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      cuda_engine->eval_residuals(t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in, tile, e_out, r1a_o,
                                  r1b_o, r2aa_o, r2ab_o, r2bb_o, total_work);
      return;
    }
#endif
    eval_uccsd_residuals_aot(g, t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in, tile, e_out, r1a_o,
                             r1b_o, r2aa_o, r2ab_o, r2bb_o, total_work);
  };
  auto eval_uccsd_vjp =
      [&](const std::vector<double>& t1a_in, const std::vector<double>& t1b_in,
          const std::vector<double>& t2aa_in, const std::vector<double>& t2ab_in,
          const std::vector<double>& t2bb_in, double bar_e, const std::vector<double>& br1a,
          const std::vector<double>& br1b, const std::vector<double>& br2aa,
          const std::vector<double>& br2ab, const std::vector<double>& br2bb, std::size_t tile,
          std::vector<double>& bt1a_o, std::vector<double>& bt1b_o, std::vector<double>& bt2aa_o,
          std::vector<double>& bt2ab_o, std::vector<double>& bt2bb_o,
          UccsdIntegralCotangents* bg_ptr, [[maybe_unused]] bool packed_lambda = false,
          [[maybe_unused]] bool parameters_only = false) {
        F12ProfileScope prof_vjp(bg_ptr ? "uhf_ccsd_param_vjp" : "uhf_ccsd_amp_vjp",
                                 cuda_device_id >= 0);
#if GENERATIVEQC_HAS_CUDA
        if (cuda_engine) {
          std::optional<detail::UccsdIntegralCotangentsView> bg_v;
          if (bg_ptr != nullptr) bg_v.emplace(make_bg_view(*bg_ptr));
          cuda_engine->eval_residual_vjp(t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in, bar_e, br1a,
                                         br1b, br2aa, br2ab, br2bb, tile, bt1a_o, bt1b_o, bt2aa_o,
                                         bt2ab_o, bt2bb_o, bg_v ? &(*bg_v) : nullptr, total_work,
                                         packed_lambda, parameters_only);
          return;
        }
#endif
        uccsd_residual_vjp_aot(g, t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in, bar_e, br1a, br1b,
                               br2aa, br2ab, br2bb, tile, bt1a_o, bt1b_o, bt2aa_o, bt2ab_o, bt2bb_o,
                               bg_ptr, total_work);
      };
  auto eval_uhf_triples =
      [&](const std::vector<double>& eps_oa_in, const std::vector<double>& eps_va_in,
          const std::vector<double>& eps_ob_in, const std::vector<double>& eps_vb_in,
          const std::vector<double>& t1a_in, const std::vector<double>& t1b_in,
          const std::vector<double>& t2aa_in, const std::vector<double>& t2ab_in,
          const std::vector<double>& t2bb_in, UhfTriplesAdjoint* adj_ptr,
          bool need_energy_with_adj = false) -> UhfTriplesEvalResult {
    F12ProfileScope prof_tri(adj_ptr
                                 ? (need_energy_with_adj ? "uhf_triples_fused" : "uhf_triples_vjp")
                                 : "uhf_triples_primal",
                             cuda_device_id >= 0);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      UhfTriplesEvalResult res_t{};
      std::optional<detail::UccsdIntegralCotangentsView> bg_v;
      if (adj_ptr != nullptr && adj_ptr->bg != nullptr) bg_v.emplace(make_bg_view(*adj_ptr->bg));
      const detail::UhfTriplesPass pass =
          adj_ptr ? (need_energy_with_adj ? detail::UhfTriplesPass::EnergyAndWeightedAdjoint
                                          : detail::UhfTriplesPass::WeightedAdjoint)
                  : detail::UhfTriplesPass::Energy;
      cuda_engine->eval_triples(
          eps_oa_in, eps_va_in, eps_ob_in, eps_vb_in, t1a_in, t1b_in, t2aa_in, t2ab_in, t2bb_in,
          g.fov_a, g.fov_b, pass, adj_ptr ? adj_ptr->w_occ_alpha : std::span<const double>{},
          adj_ptr ? adj_ptr->w_occ_beta : std::span<const double>{}, res_t.e_total,
          res_t.sector_energies, res_t.sector_triples, res_t.e_occ_alpha, res_t.e_occ_beta,
          adj_ptr ? &adj_ptr->bar_t1a : nullptr, adj_ptr ? &adj_ptr->bar_t1b : nullptr,
          adj_ptr ? &adj_ptr->bar_t2aa : nullptr, adj_ptr ? &adj_ptr->bar_t2ab : nullptr,
          adj_ptr ? &adj_ptr->bar_t2bb : nullptr, bg_v ? &(*bg_v) : nullptr, res_t.work);
      return res_t;
    }
#endif
    return run_uhf_spin_blocked_triples(g, eps_oa_in, eps_va_in, eps_ob_in, eps_vb_in, t1a_in,
                                        t1b_in, t2aa_in, t2ab_in, t2bb_in, adj_ptr, plan);
  };
  std::vector<double> eps_oa(oa, 0.0), eps_va(va, 0.0), eps_ob(ob, 0.0), eps_vb(vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i) {
    eps_oa[i] = state.fock_ri_alpha[active_occ_a[i] * n_ri + active_occ_a[i]];
  }
  for (std::size_t a = 0; a < va; ++a) {
    eps_va[a] = state.fock_ri_alpha[(oa_full + a) * n_ri + (oa_full + a)];
  }
  for (std::size_t i = 0; i < ob; ++i) {
    eps_ob[i] = state.fock_ri_beta[active_occ_b[i] * n_ri + active_occ_b[i]];
  }
  for (std::size_t a = 0; a < vb; ++a) {
    eps_vb[a] = state.fock_ri_beta[(ob_full + a) * n_ri + (ob_full + a)];
  }

  // 4. Spin-resolved UHF MP2-F12/3C(FIX) + C_sp + V_vv + V_vo/V_ov via AOT cc_f12_v_tile (#3588).
  // Methodological disclosure (#4025): CCSD-F12b V-coupling blocks use the OBS-only two-electron
  // projector Q_12^{OBS} = 1 - P_OBS(1) P_OBS(2), omitting the occupied x CABS cross terms
  // (-O(1) P_CABS(2) - P_CABS(1) O(2)) of the full strong-orthogonality projector; MP2-F12/3C(FIX)
  // pair blocks remain on the full OBS+CABS RI projector, and pullback_v_uhf is the exact adjoint.
  std::vector<double> c_aa(oa * oa * va * va, 0.0);
  std::vector<double> c_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> c_ab(oa * ob * va * vb, 0.0);
  std::vector<double> v_aa(oa * oa * va * va, 0.0);
  std::vector<double> v_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> v_ab(oa * ob * va * vb, 0.0);
  std::vector<double> v_vo_aa(options.enable_f12 ? oa * oa * va * oa : 0, 0.0);
  std::vector<double> v_vo_bb(options.enable_f12 ? ob * ob * vb * ob : 0, 0.0);
  std::vector<double> v_vo_ab(options.enable_f12 ? oa * ob * va * ob : 0, 0.0);
  std::vector<double> v_ov_ab(options.enable_f12 ? oa * ob * oa * vb : 0, 0.0);

  const std::size_t tile_v = std::max<std::size_t>(1, options.v_tile_size);
  const std::size_t max_tile_v =
      std::max<std::size_t>(1, std::min(tile_v, std::max({va, vb, oa, ob})));
  std::vector<double> vtile_arena;
  if (options.enable_f12) {
    const std::size_t v_primal_sz =
        vtile_aot::cc_f12_v_tile_arena_elements(n_mo, n_aux, max_tile_v, max_tile_v);
    const std::size_t v_vjp_sz = compute_forces ? vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                                      n_mo, n_aux, max_tile_v, max_tile_v)
                                                : 0;
    vtile_arena.assign(std::max(v_primal_sz, v_vjp_sz), 0.0);
  }

  // Helper: evaluate projected V tile over arbitrary OBS left/right index subsets.
  auto eval_v_from_dressed =
      [&](const std::vector<std::size_t>& left_idx, const std::vector<std::size_t>& right_idx,
          const std::vector<double>& gem_obs, const std::vector<double>& fg_block,
          const std::vector<double>& fit_l_obs,
          const std::vector<double>& raw_r_obs) -> std::vector<double> {
    const std::size_t nl = left_idx.size();
    const std::size_t nr = right_idx.size();
    std::vector<double> v_out(nl * nr, 0.0);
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
                                             vtile_arena.size(), &dispatch_uccsd_gemm);
        total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo, n_aux, left, right);
        for (std::size_t al = 0; al < left; ++al)
          for (std::size_t bl = 0; bl < right; ++bl)
            v_out[(a0 + al) * nr + (b0 + bl)] = vout.v[al * right + bl];
      }
    }
    return v_out;
  };

  // Build C_aa, V_aa, V_vo_aa, C_bb, V_bb, V_vo_bb, C_ab, V_ab, V_vo_ab, V_ov_ab when F12 enabled.
  // Construct each ProjectedVBlockCudaEvaluator on-demand per spin block rather than keeping all
  // three (up to ~12 GiB VRAM) resident across MP2-F12, forward UCCSD, (T), and Lambda.
#if GENERATIVEQC_HAS_CUDA
  const bool can_use_cuda_v = cuda_device_id >= 0 && options.enable_f12 && n_aux > 0 && n_mo > 0 &&
                              b_mo_a.size() == n_aux * n_mo * n_mo &&
                              b_mo_b.size() == n_aux * n_mo * n_mo;
  auto make_scoped_cuda_v =
      [&](const std::vector<double>& bl,
          const std::vector<double>& br) -> std::unique_ptr<detail::ProjectedVBlockCudaEvaluator> {
    if (!can_use_cuda_v) return nullptr;
    auto ev = std::make_unique<detail::ProjectedVBlockCudaEvaluator>(
        cuda_device_id, n_aux, n_mo, n_mo, bl, br, options.mp2_f12.device_memory_budget_bytes);
    if (!ev->usable()) ev.reset();
    return ev;
  };
#endif
  if (options.enable_f12) {
    F12ProfileScope prof_uvb("uhf_v_block_build", cuda_device_id >= 0);
    // Helper for same-spin C, V_vv, and V_vo (alpha or beta).
    auto build_same_spin_cv =
        [&](std::size_t o_full, const std::vector<std::size_t>& act_occ,
            const std::vector<std::size_t>& vir_idx, std::size_t v,
            const std::vector<double>& fock_ri, const std::vector<std::vector<double>>& fit_by_occ,
            const std::vector<std::vector<double>>& raw_f12,
            const std::vector<std::vector<double>>& raw_fg, const std::vector<double>& fit_obs,
            const std::vector<double>& raw_obs,
#if GENERATIVEQC_HAS_CUDA
            detail::ProjectedVBlockCudaEvaluator* cuda_v_ss,
#endif
            std::vector<double>& c_ss, std::vector<double>& v_ss, std::vector<double>& v_vo_ss) {
          const std::size_t o = act_occ.size();
          std::vector<double> f_vc(v * n_cabs, 0.0);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t x = 0; x < n_cabs; ++x)
              f_vc[a * n_cabs + x] = fock_ri[(o_full + a) * n_ri + (n_mo + x)];
          for (std::size_t i = 0; i < o; ++i) {
            const std::size_t ifull = act_occ[i];
            for (std::size_t j = i + 1; j < o; ++j) {
              const std::size_t jfull = act_occ[j];
              // C_ss = 1/4 (C_dir - C_dir^T) from f_vc, f_cv.
              const auto g_vc = build_robust_df_pair_matrix_uhf(
                  n_aux, n_ri, v, o_full, n_cabs, n_mo, fit_by_occ[ifull], fit_by_occ[jfull],
                  raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
              const auto g_cv = build_robust_df_pair_matrix_uhf(
                  n_aux, n_ri, n_cabs, n_mo, v, o_full, fit_by_occ[ifull], fit_by_occ[jfull],
                  raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
              std::vector<double> c_dir(v * v, 0.0);
              if (n_cabs > 0) {
                tensor::cpu_gemm('N', 'T', v, v, n_cabs, g_vc.data(), f_vc.data(), c_dir.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', v, v, n_cabs, f_vc.data(), g_cv.data(), c_dir.data(),
                                 1.0, 1.0, plan);
              }
              for (std::size_t a = 0; a < v; ++a) {
                for (std::size_t b = 0; b < v; ++b) {
                  const double cab = 0.25 * (c_dir[a * v + b] - c_dir[b * v + a]);
                  c_ss[((i * o + j) * v + a) * v + b] = cab;
                  c_ss[((j * o + i) * v + a) * v + b] = -cab;
                }
              }
              // V_ss and V_vo_ss = projected V on antisymmetrized (1/4 (M - M^T)) geminal & fg.
              const auto g_obs_raw = build_robust_df_pair_matrix_uhf(
                  n_aux, n_ri, n_mo, 0, n_mo, 0, fit_by_occ[ifull], fit_by_occ[jfull],
                  raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
              const auto fg_obs_raw = build_robust_df_pair_matrix_uhf(
                  n_aux, n_ri, n_mo, 0, n_mo, 0, fit_by_occ[ifull], fit_by_occ[jfull],
                  raw_fg[ifull], raw_fg[jfull], state.metric_f12_over_coulomb, plan);
              std::vector<double> g_obs_as(n_mo * n_mo, 0.0);
              for (std::size_t p = 0; p < n_mo; ++p)
                for (std::size_t q = 0; q < n_mo; ++q)
                  g_obs_as[p * n_mo + q] =
                      0.25 * (g_obs_raw[p * n_mo + q] - g_obs_raw[q * n_mo + p]);
#if GENERATIVEQC_HAS_CUDA
              if (cuda_v_ss != nullptr) {
                std::vector<double> fg_obs_as(n_mo * n_mo, 0.0);
                for (std::size_t p = 0; p < n_mo; ++p)
                  for (std::size_t q = 0; q < n_mo; ++q)
                    fg_obs_as[p * n_mo + q] =
                        0.25 * (fg_obs_raw[p * n_mo + q] - fg_obs_raw[q * n_mo + p]);
                std::vector<double> v_full;
                cuda_v_ss->eval_full(g_obs_as, fg_obs_as, v_full, total_work);
                for (std::size_t a = 0; a < v; ++a) {
                  for (std::size_t b = 0; b < v; ++b) {
                    const double vab = v_full[vir_idx[a] * n_mo + vir_idx[b]];
                    v_ss[((i * o + j) * v + a) * v + b] = vab;
                    v_ss[((j * o + i) * v + a) * v + b] = -vab;
                  }
                  for (std::size_t k = 0; k < o; ++k) {
                    const double vak = v_full[vir_idx[a] * n_mo + act_occ[k]];
                    v_vo_ss[((i * o + j) * v + a) * o + k] = vak;
                    v_vo_ss[((j * o + i) * v + a) * o + k] = -vak;
                  }
                }
              } else
#endif
              {
                std::vector<double> fg_vv_as(v * v, 0.0);
                for (std::size_t a = 0; a < v; ++a)
                  for (std::size_t b = 0; b < v; ++b)
                    fg_vv_as[a * v + b] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + (o_full + b)] -
                                                  fg_obs_raw[(o_full + b) * n_mo + (o_full + a)]);
                const auto v_pair =
                    eval_v_from_dressed(vir_idx, vir_idx, g_obs_as, fg_vv_as, fit_obs, raw_obs);
                for (std::size_t a = 0; a < v; ++a) {
                  for (std::size_t b = 0; b < v; ++b) {
                    const double vab = v_pair[a * v + b];
                    v_ss[((i * o + j) * v + a) * v + b] = vab;
                    v_ss[((j * o + i) * v + a) * v + b] = -vab;
                  }
                }
                std::vector<double> fg_vo_as(v * o, 0.0);
                for (std::size_t a = 0; a < v; ++a)
                  for (std::size_t k = 0; k < o; ++k)
                    fg_vo_as[a * o + k] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + act_occ[k]] -
                                                  fg_obs_raw[act_occ[k] * n_mo + (o_full + a)]);
                const auto v_vo_pair =
                    eval_v_from_dressed(vir_idx, act_occ, g_obs_as, fg_vo_as, fit_obs, raw_obs);
                for (std::size_t a = 0; a < v; ++a) {
                  for (std::size_t k = 0; k < o; ++k) {
                    const double vak = v_vo_pair[a * o + k];
                    v_vo_ss[((i * o + j) * v + a) * o + k] = vak;
                    v_vo_ss[((j * o + i) * v + a) * o + k] = -vak;
                  }
                }
              }
            }
          }
        };
    {
#if GENERATIVEQC_HAS_CUDA
      auto cuda_v_aa = (oa >= 2) ? make_scoped_cuda_v(b_mo_a, b_mo_a) : nullptr;
#endif
      build_same_spin_cv(oa_full, active_occ_a, vir_a_full, va, state.fock_ri_alpha,
                         state.fit_by_occ_alpha, state.raw_f12_by_occ_alpha,
                         state.raw_f12_over_coulomb_by_occ_alpha, fit_obs_a, raw_obs_a,
#if GENERATIVEQC_HAS_CUDA
                         cuda_v_aa.get(),
#endif
                         c_aa, v_aa, v_vo_aa);
    }
    {
#if GENERATIVEQC_HAS_CUDA
      auto cuda_v_bb = (ob >= 2) ? make_scoped_cuda_v(b_mo_b, b_mo_b) : nullptr;
#endif
      build_same_spin_cv(ob_full, active_occ_b, vir_b_full, vb, state.fock_ri_beta,
                         state.fit_by_occ_beta, state.raw_f12_by_occ_beta,
                         state.raw_f12_over_coulomb_by_occ_beta, fit_obs_b, raw_obs_b,
#if GENERATIVEQC_HAS_CUDA
                         cuda_v_bb.get(),
#endif
                         c_bb, v_bb, v_vo_bb);
    }

    // Opposite-spin C_ab, V_ab, V_vo_ab, and V_ov_ab with explicit S_ab spin-flipped dressing.
#if GENERATIVEQC_HAS_CUDA
    auto cuda_v_ab = (oa >= 1 && ob >= 1) ? make_scoped_cuda_v(b_mo_a, b_mo_b) : nullptr;
#endif
    std::vector<double> fa_vc(va * n_cabs, 0.0);
    for (std::size_t a = 0; a < va; ++a)
      for (std::size_t x = 0; x < n_cabs; ++x)
        fa_vc[a * n_cabs + x] = state.fock_ri_alpha[(oa_full + a) * n_ri + (n_mo + x)];
    std::vector<double> fb_vc(vb * n_cabs, 0.0);
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t x = 0; x < n_cabs; ++x)
        fb_vc[b * n_cabs + x] = state.fock_ri_beta[(ob_full + b) * n_ri + (n_mo + x)];
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < ob; ++j) {
        const std::size_t jfull = active_occ_b[j];
        const auto f_raw_ri = build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
            state.fit_by_occ_beta[jfull], state.raw_f12_by_occ_alpha[ifull],
            state.raw_f12_by_occ_beta[jfull], state.metric_f12, plan);
        const auto f_dr = dress_opp_spin_ri(n_ri, f_raw_ri, state.cross_overlap_ri, plan);
        std::vector<double> f_vc(va * n_cabs, 0.0), f_cv(n_cabs * vb, 0.0);
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            f_vc[a * n_cabs + x] = f_dr[(oa_full + a) * n_ri + (n_mo + x)];
        for (std::size_t x = 0; x < n_cabs; ++x)
          for (std::size_t b = 0; b < vb; ++b)
            f_cv[x * vb + b] = f_dr[(n_mo + x) * n_ri + (ob_full + b)];
        std::vector<double> c_pair(va * vb, 0.0);
        if (n_cabs > 0) {
          tensor::cpu_gemm('N', 'T', va, vb, n_cabs, f_vc.data(), fb_vc.data(), c_pair.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', va, vb, n_cabs, fa_vc.data(), f_cv.data(), c_pair.data(), 1.0,
                           1.0, plan);
        }
        std::copy_n(c_pair.data(), va * vb, c_ab.data() + (i * ob + j) * va * vb);

        const auto fg_raw_ri = build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
            state.fit_by_occ_beta[jfull], state.raw_f12_over_coulomb_by_occ_alpha[ifull],
            state.raw_f12_over_coulomb_by_occ_beta[jfull], state.metric_f12_over_coulomb, plan);
        const auto fg_dr = dress_opp_spin_ri(n_ri, fg_raw_ri, state.cross_overlap_ri, plan);
        std::vector<double> gem_obs(n_mo * n_mo, 0.0);
        for (std::size_t p = 0; p < n_mo; ++p)
          for (std::size_t q = 0; q < n_mo; ++q) gem_obs[p * n_mo + q] = f_dr[p * n_ri + q];
#if GENERATIVEQC_HAS_CUDA
        if (cuda_v_ab) {
          std::vector<double> fg_obs_full(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q) fg_obs_full[p * n_mo + q] = fg_dr[p * n_ri + q];
          std::vector<double> v_full;
          cuda_v_ab->eval_full(gem_obs, fg_obs_full, v_full, total_work);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b)
              v_ab[((i * ob + j) * va + a) * vb + b] = v_full[vir_a_full[a] * n_mo + vir_b_full[b]];
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t k = 0; k < ob; ++k)
              v_vo_ab[((i * ob + j) * va + a) * ob + k] =
                  v_full[vir_a_full[a] * n_mo + active_occ_b[k]];
          for (std::size_t k = 0; k < oa; ++k)
            for (std::size_t b = 0; b < vb; ++b)
              v_ov_ab[((i * ob + j) * oa + k) * vb + b] =
                  v_full[active_occ_a[k] * n_mo + vir_b_full[b]];
        } else
#endif
        {
          std::vector<double> fg_vv(va * vb, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b)
              fg_vv[a * vb + b] = fg_dr[(oa_full + a) * n_ri + (ob_full + b)];
          const auto v_pair =
              eval_v_from_dressed(vir_a_full, vir_b_full, gem_obs, fg_vv, fit_obs_a, raw_obs_b);
          std::copy_n(v_pair.data(), va * vb, v_ab.data() + (i * ob + j) * va * vb);

          std::vector<double> fg_vo(va * ob, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t k = 0; k < ob; ++k)
              fg_vo[a * ob + k] = fg_dr[(oa_full + a) * n_ri + active_occ_b[k]];
          const auto v_vo_pair =
              eval_v_from_dressed(vir_a_full, active_occ_b, gem_obs, fg_vo, fit_obs_a, raw_obs_b);
          std::copy_n(v_vo_pair.data(), va * ob, v_vo_ab.data() + (i * ob + j) * va * ob);

          std::vector<double> fg_ov(oa * vb, 0.0);
          for (std::size_t k = 0; k < oa; ++k)
            for (std::size_t b = 0; b < vb; ++b)
              fg_ov[k * vb + b] = fg_dr[active_occ_a[k] * n_ri + (ob_full + b)];
          const auto v_ov_pair =
              eval_v_from_dressed(active_occ_a, vir_b_full, gem_obs, fg_ov, fit_obs_a, raw_obs_b);
          std::copy_n(v_ov_pair.data(), oa * vb, v_ov_ab.data() + (i * ob + j) * oa * vb);
        }
      }
    }
  }

  // 5. Evaluate UHF MP2-F12/3C(FIX) pair energies, per-occ partitions, and MP2-F12 cotangents.
  double mp2_ord_energy = 0.0;
  double mp2_f12_energy = 0.0;
  double mp2_c_couple_energy = 0.0;
  std::vector<double> e_mp2_occ_a(oa, 0.0), e_mp2_occ_b(ob, 0.0);
  std::vector<double> e_f12_occ_a(oa, 0.0), e_f12_occ_b(ob, 0.0);

  std::optional<MolecularF12UhfRiCotangents> mp2_ord_cot;
  std::optional<MolecularF12UhfRiCotangents> mp2_f12_cot;
  std::optional<MolecularF12UhfRiCotangents> delta_cc_cot;
  if (compute_forces) {
    const std::size_t eff_host_budget = resolve_f12_host_budget_bytes(
        options.mp2_f12.host_budget_mib, options.mp2_f12.host_memory_budget_bytes);
    if (eff_host_budget > 0) {
      const std::size_t host_allowed = (eff_host_budget / 5) * 4;
      const std::size_t n_mo_sq = n_mo * n_mo;
      const std::size_t occ_tot = oa_full + ob_full;
      const std::size_t cot_ri_elems =
          5 * n_ri * n_ri + 6 * n_aux * occ_tot * n_ri + 4 * n_aux * n_aux;
      const bool will_alloc_triples_cot =
          (options.triples_model == F12TriplesModel::ConventionalT ||
           options.triples_model == F12TriplesModel::TPlus ||
           options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes);
      const std::size_t resident_session_elems =
          6 * n_aux * n_mo_sq + 2 * state.n_aux_jk * occ_tot * n_ri +
          (3 + (options.enable_f12 ? 4 : 0)) * n_aux * occ_tot * n_ri;
      const std::size_t n_cot_bundles =
          1 + (need_mp2_cabs_forces ? 2 : 0) + (will_alloc_triples_cot ? 1 : 0);
      const std::size_t cot_obs_df_elems =
          (6 + (will_alloc_triples_cot ? (ccsd_f12_coupling ? 6 : 2) : 0)) * n_aux * n_mo_sq;
      const std::size_t required_bytes =
          sizeof(double) *
          (resident_session_elems + n_cot_bundles * cot_ri_elems + cot_obs_df_elems);
      if (required_bytes > host_allowed) {
        throw HostBudgetCapacityError("f12_uhf_ccsd_force_cotangents", required_bytes,
                                      host_allowed);
      }
    }
    if (need_mp2_cabs_forces) {
      mp2_ord_cot.emplace(oa_full, ob_full, n_ri, n_aux);
      mp2_f12_cot.emplace(oa_full, ob_full, n_ri, n_aux);
    }
    // Defer the 6 n_aux * n_mo^2 OBS-DF cotangent buffers until
    // pullback_uccsd_integrals / pullback_v_uhf actually write them after forward CCSD & Lambda.
    delta_cc_cot.emplace(oa_full, ob_full, n_ri, n_aux);
  }

  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
  };
  auto add_occ_slice = [&](std::vector<double>& dst, std::size_t n_occ_spin, std::size_t occ_idx,
                           const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* out_p = dst.data() + (a * n_occ_spin + occ_idx) * n_ri;
      const double* in_p = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) out_p[p] += in_p[p];
    }
  };

  // Helper: evaluate same-spin MP2-F12 (alpha or beta) via AOT mp2_f12_same_spin (+ VJP).
  const double bar_one = 1.0, bar_zero = 0.0;
  const bool use_compensated_ordinary_pair_vjp =
      cuda_device_id >= 0 && state.needs_compensated_corr_pairs();
  bool cuda_uhf_mp2_pairs_ran = false;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && options.enable_f12 && n_cabs > 0 &&
      !state.needs_compensated_corr_pairs()) {
    F12ProfileScope prof_ump2("uhf_mp2_f12_pairs", true);
    const auto cuda_up = detail::eval_uhf_mp2_f12_pairs_cuda(
        cuda_device_id, state, active_occ_a, active_occ_b, /*run_primal=*/true, {}, {}, {}, {},
        need_mp2_cabs_forces ? &(*mp2_ord_cot) : nullptr,
        need_mp2_cabs_forces ? &(*mp2_f12_cot) : nullptr, nullptr, total_work);
    mp2_f12_energy = cuda_up.f12_energy;
    e_f12_occ_a = cuda_up.e_f12_occ_alpha;
    e_f12_occ_b = cuda_up.e_f12_occ_beta;
    cuda_uhf_mp2_pairs_ran = true;
  } else if (cuda_device_id >= 0 && options.enable_f12 && n_cabs > 0 &&
             state.needs_compensated_corr_pairs()) {
    F12ProfileScope prof_ump2("uhf_mp2_f12_pairs_dd_par", /*gpu_sync=*/false);
    tensor::CpuLinalgPlan w_plan = plan;
    w_plan.thread_ownership = tensor::CpuLinalgThreadOwnership::task_parallel;
    w_plan.provider_threads = 1;

    auto run_ss_dd_par = [&](bool is_alpha, std::size_t o_full,
                             const std::vector<std::size_t>& act_occ, std::size_t v,
                             std::vector<double>& e_f12_occ) {
      const std::size_t o = act_occ.size();
      if (o < 2 || v < 1) return;
      const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
      const auto& exch_ri = is_alpha ? state.exchange_ri_alpha : state.exchange_ri_beta;
      const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
      const auto& rc_occ =
          is_alpha ? state.raw_coulomb_by_occ_alpha : state.raw_coulomb_by_occ_beta;
      const auto& rf_occ = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
      const auto& rfs_occ =
          is_alpha ? state.raw_f12_squared_by_occ_alpha : state.raw_f12_squared_by_occ_beta;
      const auto& rfg_occ = is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha
                                     : state.raw_f12_over_coulomb_by_occ_beta;
      const auto& rcm_occ = is_alpha ? state.raw_double_commutator_by_occ_alpha
                                     : state.raw_double_commutator_by_occ_beta;
      std::vector<std::pair<std::size_t, std::size_t>> pairs;
      pairs.reserve(o * (o - 1) / 2);
      for (std::size_t i = 0; i < o; ++i)
        for (std::size_t j = i + 1; j < o; ++j) pairs.emplace_back(i, j);
      const std::size_t p_sz = same_aot::mp2_f12_same_spin_arena_elements(o_full, v, n_cabs, n_aux);
      const std::size_t v_sz =
          need_mp2_cabs_forces
              ? same_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux)
              : 0;
      const std::size_t ov_sz =
          need_mp2_cabs_forces
              ? same_aot::mp2_f12_same_spin_ordinary_vjp_arena_elements(o_full, v, n_cabs, n_aux)
              : 0;
      const std::size_t nw_max =
          (pairs.size() >= 4) ? std::min<std::size_t>(6, pairs.size()) : std::size_t{1};
      detail::run_ordered_parallel_pairs(
          pairs.size(), nw_max, [&](std::size_t wid, std::size_t nw, auto&& commit_ordered) {
            ScopedUccsdLinalgPlan w_scoped(nw > 1 ? w_plan : plan, /*use_comp=*/true);
            w_scoped.set_cuda_device(cuda_device_id);
            std::vector<double> w_p_arena(p_sz, 0.0);
            std::vector<double> w_ov_arena(need_mp2_cabs_forces ? ov_sz : 0, 0.0);
            std::vector<double> w_fv_arena(need_mp2_cabs_forces ? v_sz : 0, 0.0);
            std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
            for (std::size_t p_idx = wid; p_idx < pairs.size(); p_idx += nw) {
              const std::size_t i = pairs[p_idx].first;
              const std::size_t j = pairs[p_idx].second;
              const std::size_t ifull = act_occ[i];
              const std::size_t jfull = act_occ[j];
              std::fill(sel_i.begin(), sel_i.end(), 0.0);
              std::fill(sel_j.begin(), sel_j.end(), 0.0);
              sel_i[ifull] = 1.0;
              sel_j[jfull] = 1.0;
              same_aot::mp2_f12_same_spin_Inputs sin{};
              sin.exchange = exch_ri.data();
              sin.fit_i = fit_occ[ifull].data();
              sin.fit_j = fit_occ[jfull].data();
              sin.fock = fock_ri.data();
              sin.metric_double_commutator = state.metric_double_commutator.data();
              sin.metric_f12 = state.metric_f12.data();
              sin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
              sin.metric_f12_squared = state.metric_f12_squared.data();
              sin.raw_coulomb_j = rc_occ[jfull].data();
              sin.raw_double_commutator_i = rcm_occ[ifull].data();
              sin.raw_double_commutator_j = rcm_occ[jfull].data();
              sin.raw_f12_i = rf_occ[ifull].data();
              sin.raw_f12_j = rf_occ[jfull].data();
              sin.raw_f12_over_coulomb_i = rfg_occ[ifull].data();
              sin.raw_f12_over_coulomb_j = rfg_occ[jfull].data();
              sin.raw_f12_squared_i = rfs_occ[ifull].data();
              sin.raw_f12_squared_j = rfs_occ[jfull].data();
              sin.select_i = sel_i.data();
              sin.select_j = sel_j.data();
              const auto sout = same_aot::run_mp2_f12_same_spin_cpu(
                  o_full, v, n_cabs, n_aux, sin, w_p_arena.data(), w_p_arena.size(),
                  &dispatch_uccsd_pair_gemm);
              const double ef = sout.pair_energy[0];
              std::size_t pw =
                  same_aot::mp2_f12_same_spin_contraction_work(o_full, v, n_cabs, n_aux);

              std::optional<same_aot::mp2_f12_same_spin_ordinary_vjp_Outputs> ovo;
              std::optional<same_aot::mp2_f12_same_spin_vjp_Outputs> fvo;
              if (need_mp2_cabs_forces) {
                same_aot::mp2_f12_same_spin_ordinary_vjp_Inputs ovin{};
                ovin.bar_ordinary_pair_energy = &bar_one;
                ovin.fit_i = sin.fit_i;
                ovin.fock = sin.fock;
                ovin.raw_coulomb_j = sin.raw_coulomb_j;
                ovin.select_i = sin.select_i;
                ovin.select_j = sin.select_j;
                ovo = same_aot::run_mp2_f12_same_spin_ordinary_vjp_cpu(
                    o_full, v, n_cabs, n_aux, ovin, w_ov_arena.data(), w_ov_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                pw += same_aot::mp2_f12_same_spin_ordinary_vjp_contraction_work(o_full, v, n_cabs,
                                                                                n_aux);

                same_aot::mp2_f12_same_spin_vjp_Inputs fvin{};
                fvin.bar_ordinary_pair_energy = &bar_zero;
                fvin.bar_pair_energy = &bar_one;
                fvin.exchange = sin.exchange;
                fvin.fit_i = sin.fit_i;
                fvin.fit_j = sin.fit_j;
                fvin.fock = sin.fock;
                fvin.metric_double_commutator = sin.metric_double_commutator;
                fvin.metric_f12 = sin.metric_f12;
                fvin.metric_f12_over_coulomb = sin.metric_f12_over_coulomb;
                fvin.metric_f12_squared = sin.metric_f12_squared;
                fvin.raw_coulomb_j = sin.raw_coulomb_j;
                fvin.raw_double_commutator_i = sin.raw_double_commutator_i;
                fvin.raw_double_commutator_j = sin.raw_double_commutator_j;
                fvin.raw_f12_i = sin.raw_f12_i;
                fvin.raw_f12_j = sin.raw_f12_j;
                fvin.raw_f12_over_coulomb_i = sin.raw_f12_over_coulomb_i;
                fvin.raw_f12_over_coulomb_j = sin.raw_f12_over_coulomb_j;
                fvin.raw_f12_squared_i = sin.raw_f12_squared_i;
                fvin.raw_f12_squared_j = sin.raw_f12_squared_j;
                fvin.select_i = sin.select_i;
                fvin.select_j = sin.select_j;
                fvo = same_aot::run_mp2_f12_same_spin_vjp_cpu(o_full, v, n_cabs, n_aux, fvin,
                                                              w_fv_arena.data(), w_fv_arena.size(),
                                                              &dispatch_uccsd_pair_gemm);
                pw += same_aot::mp2_f12_same_spin_vjp_contraction_work(o_full, v, n_cabs, n_aux);
              }
              commit_ordered(p_idx, [&]() {
                total_work += pw;
                mp2_f12_energy += ef;
                e_f12_occ[i] += 0.5 * ef;
                e_f12_occ[j] += 0.5 * ef;
                if (need_mp2_cabs_forces) {
                  auto& odst = *mp2_ord_cot;
                  add_vec(is_alpha ? odst.bar_fock_alpha : odst.bar_fock_beta, ovo->bar_fock);
                  add_occ_slice(is_alpha ? odst.bar_fit_corr_alpha : odst.bar_fit_corr_beta, o_full,
                                ifull, ovo->bar_fit_i);
                  add_occ_slice(
                      is_alpha ? odst.bar_raw_coul_corr_alpha : odst.bar_raw_coul_corr_beta, o_full,
                      jfull, ovo->bar_raw_coulomb_j);

                  auto& fdst = *mp2_f12_cot;
                  add_vec(is_alpha ? fdst.bar_fock_alpha : fdst.bar_fock_beta, fvo->bar_fock);
                  add_vec(is_alpha ? fdst.bar_exchange_alpha : fdst.bar_exchange_beta,
                          fvo->bar_exchange);
                  add_occ_slice(is_alpha ? fdst.bar_fit_corr_alpha : fdst.bar_fit_corr_beta, o_full,
                                ifull, fvo->bar_fit_i);
                  add_occ_slice(is_alpha ? fdst.bar_fit_corr_alpha : fdst.bar_fit_corr_beta, o_full,
                                jfull, fvo->bar_fit_j);
                  add_occ_slice(
                      is_alpha ? fdst.bar_raw_coul_corr_alpha : fdst.bar_raw_coul_corr_beta, o_full,
                      jfull, fvo->bar_raw_coulomb_j);
                  add_occ_slice(is_alpha ? fdst.bar_raw_f12_alpha : fdst.bar_raw_f12_beta, o_full,
                                ifull, fvo->bar_raw_f12_i);
                  add_occ_slice(is_alpha ? fdst.bar_raw_f12_alpha : fdst.bar_raw_f12_beta, o_full,
                                jfull, fvo->bar_raw_f12_j);
                  add_occ_slice(is_alpha ? fdst.bar_raw_f12_sq_alpha : fdst.bar_raw_f12_sq_beta,
                                o_full, ifull, fvo->bar_raw_f12_squared_i);
                  add_occ_slice(is_alpha ? fdst.bar_raw_f12_sq_alpha : fdst.bar_raw_f12_sq_beta,
                                o_full, jfull, fvo->bar_raw_f12_squared_j);
                  add_occ_slice(
                      is_alpha ? fdst.bar_raw_f12_over_r_alpha : fdst.bar_raw_f12_over_r_beta,
                      o_full, ifull, fvo->bar_raw_f12_over_coulomb_i);
                  add_occ_slice(
                      is_alpha ? fdst.bar_raw_f12_over_r_alpha : fdst.bar_raw_f12_over_r_beta,
                      o_full, jfull, fvo->bar_raw_f12_over_coulomb_j);
                  add_occ_slice(is_alpha ? fdst.bar_raw_comm_alpha : fdst.bar_raw_comm_beta, o_full,
                                ifull, fvo->bar_raw_double_commutator_i);
                  add_occ_slice(is_alpha ? fdst.bar_raw_comm_alpha : fdst.bar_raw_comm_beta, o_full,
                                jfull, fvo->bar_raw_double_commutator_j);
                  add_vec(fdst.bar_metric_f12, fvo->bar_metric_f12);
                  add_vec(fdst.bar_metric_f12_sq, fvo->bar_metric_f12_squared);
                  add_vec(fdst.bar_metric_f12_over_r, fvo->bar_metric_f12_over_coulomb);
                  add_vec(fdst.bar_metric_comm, fvo->bar_metric_double_commutator);
                }
              });
            }
          });
    };
    run_ss_dd_par(true, oa_full, active_occ_a, va, e_f12_occ_a);
    run_ss_dd_par(false, ob_full, active_occ_b, vb, e_f12_occ_b);

    if (oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
      std::vector<std::pair<std::size_t, std::size_t>> ab_pairs;
      ab_pairs.reserve(oa * ob);
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j) ab_pairs.emplace_back(i, j);
      const std::size_t p_sz =
          opp_aot::mp2_f12_opp_spin_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux);
      const std::size_t v_sz = need_mp2_cabs_forces ? opp_aot::mp2_f12_opp_spin_vjp_arena_elements(
                                                          oa_full, ob_full, n_mo, n_ri, n_aux)
                                                    : 0;
      const std::size_t ov_sz = need_mp2_cabs_forces
                                    ? opp_aot::mp2_f12_opp_spin_ordinary_vjp_arena_elements(
                                          oa_full, ob_full, n_mo, n_ri, n_aux)
                                    : 0;
      const std::size_t nw_max =
          (ab_pairs.size() >= 4) ? std::min<std::size_t>(6, ab_pairs.size()) : std::size_t{1};
      detail::run_ordered_parallel_pairs(
          ab_pairs.size(), nw_max, [&](std::size_t wid, std::size_t nw, auto&& commit_ordered) {
            ScopedUccsdLinalgPlan w_scoped(nw > 1 ? w_plan : plan, /*use_comp=*/true);
            w_scoped.set_cuda_device(cuda_device_id);
            std::vector<double> w_p_arena(p_sz, 0.0);
            std::vector<double> w_ov_arena(need_mp2_cabs_forces ? ov_sz : 0, 0.0);
            std::vector<double> w_fv_arena(need_mp2_cabs_forces ? v_sz : 0, 0.0);
            std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
            for (std::size_t p_idx = wid; p_idx < ab_pairs.size(); p_idx += nw) {
              const std::size_t i = ab_pairs[p_idx].first;
              const std::size_t j = ab_pairs[p_idx].second;
              const std::size_t ifull = active_occ_a[i];
              const std::size_t jfull = active_occ_b[j];
              std::fill(sel_i.begin(), sel_i.end(), 0.0);
              std::fill(sel_j.begin(), sel_j.end(), 0.0);
              sel_i[ifull] = 1.0;
              sel_j[jfull] = 1.0;
              opp_aot::mp2_f12_opp_spin_Inputs oin{};
              oin.cross_overlap = state.cross_overlap_ri.data();
              oin.exchange_alpha = state.exchange_ri_alpha.data();
              oin.exchange_beta = state.exchange_ri_beta.data();
              oin.fit_i_alpha = state.fit_by_occ_alpha[ifull].data();
              oin.fit_j_beta = state.fit_by_occ_beta[jfull].data();
              oin.fock_alpha = state.fock_ri_alpha.data();
              oin.fock_beta = state.fock_ri_beta.data();
              oin.metric_double_commutator = state.metric_double_commutator.data();
              oin.metric_geminal = state.metric_f12.data();
              oin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
              oin.metric_squared_geminal = state.metric_f12_squared.data();
              oin.raw_coulomb_j_beta = state.raw_coulomb_by_occ_beta[jfull].data();
              oin.raw_double_commutator_i_alpha =
                  state.raw_double_commutator_by_occ_alpha[ifull].data();
              oin.raw_double_commutator_j_beta =
                  state.raw_double_commutator_by_occ_beta[jfull].data();
              oin.raw_geminal_coulomb_i_alpha =
                  state.raw_f12_over_coulomb_by_occ_alpha[ifull].data();
              oin.raw_geminal_coulomb_j_beta = state.raw_f12_over_coulomb_by_occ_beta[jfull].data();
              oin.raw_geminal_i_alpha = state.raw_f12_by_occ_alpha[ifull].data();
              oin.raw_geminal_j_beta = state.raw_f12_by_occ_beta[jfull].data();
              oin.raw_squared_geminal_i_alpha = state.raw_f12_squared_by_occ_alpha[ifull].data();
              oin.raw_squared_geminal_j_beta = state.raw_f12_squared_by_occ_beta[jfull].data();
              oin.select_i = sel_i.data();
              oin.select_j = sel_j.data();
              const auto oout = opp_aot::run_mp2_f12_opp_spin_cpu(
                  oa_full, ob_full, n_mo, n_ri, n_aux, oin, w_p_arena.data(), w_p_arena.size(),
                  &dispatch_uccsd_pair_gemm);
              const double ef = oout.pair_energy[0];
              std::size_t pw =
                  opp_aot::mp2_f12_opp_spin_contraction_work(oa_full, ob_full, n_mo, n_ri, n_aux);

              std::optional<opp_aot::mp2_f12_opp_spin_ordinary_vjp_Outputs> ovo;
              std::optional<opp_aot::mp2_f12_opp_spin_vjp_Outputs> fvo;
              if (need_mp2_cabs_forces) {
                opp_aot::mp2_f12_opp_spin_ordinary_vjp_Inputs ovin{};
                ovin.bar_ordinary_pair_energy = &bar_one;
                ovin.fit_i_alpha = oin.fit_i_alpha;
                ovin.fock_alpha = oin.fock_alpha;
                ovin.fock_beta = oin.fock_beta;
                ovin.raw_coulomb_j_beta = oin.raw_coulomb_j_beta;
                ovin.select_i = oin.select_i;
                ovin.select_j = oin.select_j;
                ovo = opp_aot::run_mp2_f12_opp_spin_ordinary_vjp_cpu(
                    oa_full, ob_full, n_mo, n_ri, n_aux, ovin, w_ov_arena.data(), w_ov_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                pw += opp_aot::mp2_f12_opp_spin_ordinary_vjp_contraction_work(oa_full, ob_full,
                                                                              n_mo, n_ri, n_aux);

                opp_aot::mp2_f12_opp_spin_vjp_Inputs fvin{};
                fvin.bar_ordinary_pair_energy = &bar_zero;
                fvin.bar_pair_energy = &bar_one;
                fvin.cross_overlap = oin.cross_overlap;
                fvin.exchange_alpha = oin.exchange_alpha;
                fvin.exchange_beta = oin.exchange_beta;
                fvin.fit_i_alpha = oin.fit_i_alpha;
                fvin.fit_j_beta = oin.fit_j_beta;
                fvin.fock_alpha = oin.fock_alpha;
                fvin.fock_beta = oin.fock_beta;
                fvin.metric_double_commutator = oin.metric_double_commutator;
                fvin.metric_geminal = oin.metric_geminal;
                fvin.metric_geminal_coulomb = oin.metric_geminal_coulomb;
                fvin.metric_squared_geminal = oin.metric_squared_geminal;
                fvin.raw_coulomb_j_beta = oin.raw_coulomb_j_beta;
                fvin.raw_double_commutator_i_alpha = oin.raw_double_commutator_i_alpha;
                fvin.raw_double_commutator_j_beta = oin.raw_double_commutator_j_beta;
                fvin.raw_geminal_coulomb_i_alpha = oin.raw_geminal_coulomb_i_alpha;
                fvin.raw_geminal_coulomb_j_beta = oin.raw_geminal_coulomb_j_beta;
                fvin.raw_geminal_i_alpha = oin.raw_geminal_i_alpha;
                fvin.raw_geminal_j_beta = oin.raw_geminal_j_beta;
                fvin.raw_squared_geminal_i_alpha = oin.raw_squared_geminal_i_alpha;
                fvin.raw_squared_geminal_j_beta = oin.raw_squared_geminal_j_beta;
                fvin.select_i = oin.select_i;
                fvin.select_j = oin.select_j;
                fvo = opp_aot::run_mp2_f12_opp_spin_vjp_cpu(
                    oa_full, ob_full, n_mo, n_ri, n_aux, fvin, w_fv_arena.data(), w_fv_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                pw += opp_aot::mp2_f12_opp_spin_vjp_contraction_work(oa_full, ob_full, n_mo, n_ri,
                                                                     n_aux);
              }
              commit_ordered(p_idx, [&]() {
                total_work += pw;
                mp2_f12_energy += ef;
                e_f12_occ_a[i] += 0.5 * ef;
                e_f12_occ_b[j] += 0.5 * ef;
                if (need_mp2_cabs_forces) {
                  auto& odst = *mp2_ord_cot;
                  add_vec(odst.bar_fock_alpha, ovo->bar_fock_alpha);
                  add_vec(odst.bar_fock_beta, ovo->bar_fock_beta);
                  add_occ_slice(odst.bar_fit_corr_alpha, oa_full, ifull, ovo->bar_fit_i_alpha);
                  add_occ_slice(odst.bar_raw_coul_corr_beta, ob_full, jfull,
                                ovo->bar_raw_coulomb_j_beta);

                  auto& fdst = *mp2_f12_cot;
                  add_vec(fdst.bar_cross_overlap, fvo->bar_cross_overlap);
                  add_vec(fdst.bar_fock_alpha, fvo->bar_fock_alpha);
                  add_vec(fdst.bar_fock_beta, fvo->bar_fock_beta);
                  add_vec(fdst.bar_exchange_alpha, fvo->bar_exchange_alpha);
                  add_vec(fdst.bar_exchange_beta, fvo->bar_exchange_beta);
                  add_occ_slice(fdst.bar_fit_corr_alpha, oa_full, ifull, fvo->bar_fit_i_alpha);
                  add_occ_slice(fdst.bar_fit_corr_beta, ob_full, jfull, fvo->bar_fit_j_beta);
                  add_occ_slice(fdst.bar_raw_coul_corr_beta, ob_full, jfull,
                                fvo->bar_raw_coulomb_j_beta);
                  add_occ_slice(fdst.bar_raw_f12_alpha, oa_full, ifull,
                                fvo->bar_raw_geminal_i_alpha);
                  add_occ_slice(fdst.bar_raw_f12_beta, ob_full, jfull, fvo->bar_raw_geminal_j_beta);
                  add_occ_slice(fdst.bar_raw_f12_sq_alpha, oa_full, ifull,
                                fvo->bar_raw_squared_geminal_i_alpha);
                  add_occ_slice(fdst.bar_raw_f12_sq_beta, ob_full, jfull,
                                fvo->bar_raw_squared_geminal_j_beta);
                  add_occ_slice(fdst.bar_raw_f12_over_r_alpha, oa_full, ifull,
                                fvo->bar_raw_geminal_coulomb_i_alpha);
                  add_occ_slice(fdst.bar_raw_f12_over_r_beta, ob_full, jfull,
                                fvo->bar_raw_geminal_coulomb_j_beta);
                  add_occ_slice(fdst.bar_raw_comm_alpha, oa_full, ifull,
                                fvo->bar_raw_double_commutator_i_alpha);
                  add_occ_slice(fdst.bar_raw_comm_beta, ob_full, jfull,
                                fvo->bar_raw_double_commutator_j_beta);
                  add_vec(fdst.bar_metric_f12, fvo->bar_metric_geminal);
                  add_vec(fdst.bar_metric_f12_sq, fvo->bar_metric_squared_geminal);
                  add_vec(fdst.bar_metric_f12_over_r, fvo->bar_metric_geminal_coulomb);
                  add_vec(fdst.bar_metric_comm, fvo->bar_metric_double_commutator);
                }
              });
            }
          });
    }
    cuda_uhf_mp2_pairs_ran = true;
  }
#endif
  std::vector<double> bar_c_aa_from_mp2(oa * oa * va * va, 0.0);
  std::vector<double> bar_c_bb_from_mp2(ob * ob * vb * vb, 0.0);
  std::vector<double> bar_c_ab_from_mp2(oa * ob * va * vb, 0.0);
  UccsdIntegralCotangents bg_delta_cc(g);

  auto eval_mp2_same_spin = [&](bool is_alpha, std::size_t o_full,
                                const std::vector<std::size_t>& act_occ, std::size_t v,
                                const std::vector<double>& eps_o, const std::vector<double>& eps_v,
                                const std::vector<double>& g_oovv, const std::vector<double>& c_ss,
                                std::vector<double>& e_mp2_occ, std::vector<double>& e_f12_occ,
                                std::vector<double>& bar_c_from_mp2,
                                std::vector<double>& bar_goovv_delta) {
    const std::size_t o = act_occ.size();
    const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
    const auto& exch_ri = is_alpha ? state.exchange_ri_alpha : state.exchange_ri_beta;
    const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
    const auto& rc_occ = is_alpha ? state.raw_coulomb_by_occ_alpha : state.raw_coulomb_by_occ_beta;
    const auto& rf_occ = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
    const auto& rfs_occ =
        is_alpha ? state.raw_f12_squared_by_occ_alpha : state.raw_f12_squared_by_occ_beta;
    const auto& rfg_occ =
        is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha : state.raw_f12_over_coulomb_by_occ_beta;
    const auto& rcm_occ = is_alpha ? state.raw_double_commutator_by_occ_alpha
                                   : state.raw_double_commutator_by_occ_beta;

    std::vector<double> ss_arena;
    if (options.enable_f12 && o >= 2 && v >= 1 && n_cabs >= 1) {
      const std::size_t p_sz = same_aot::mp2_f12_same_spin_arena_elements(o_full, v, n_cabs, n_aux);
      const std::size_t v_sz =
          need_mp2_cabs_forces
              ? same_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux)
              : 0;
      const std::size_t ordinary_v_sz =
          need_mp2_cabs_forces && use_compensated_ordinary_pair_vjp
              ? same_aot::mp2_f12_same_spin_ordinary_vjp_arena_elements(o_full, v, n_cabs, n_aux)
              : 0;
      ss_arena.assign(std::max({p_sz, v_sz, ordinary_v_sz}), 0.0);
    }
    std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
    for (std::size_t i = 0; i < o; ++i) {
      const std::size_t ifull = act_occ[i];
      for (std::size_t j = i + 1; j < o; ++j) {
        const std::size_t jfull = act_occ[j];
        double e_ord_ij = 0.0;
        double e_cc_ij = 0.0;
        for (std::size_t a = 0; a < v; ++a) {
          for (std::size_t b = 0; b < v; ++b) {
            const std::size_t idx = ((i * o + j) * v + a) * v + b;
            const double gv = g_oovv[idx];
            const double cv = options.enable_f12 ? c_ss[idx] : 0.0;
            const double gap = eps_v[a] + eps_v[b] - eps_o[i] - eps_o[j];
            const double inv_g = 1.0 / gap;
            e_ord_ij -= 0.5 * gv * gv * inv_g;
            if (options.enable_f12) {
              e_cc_ij -= 0.5 * ((gv + cv) * (gv + cv) - gv * gv) * inv_g;
            }
            if (compute_forces) {
              // -E_mp2_ref_ij = +0.5 * (gv + 1_ccsd_f12 * cv)^2 / gap.
              const double c_eff = ccsd_f12_coupling ? cv : 0.0;
              const double mv = gv + c_eff;
              const double dmv = mv * inv_g;
              bar_goovv_delta[idx] += dmv;
              if (ccsd_f12_coupling) bar_c_from_mp2[idx] += dmv;
              const double bgap = -0.5 * mv * mv * inv_g * inv_g;
              auto& bf = is_alpha ? delta_cc_cot->bar_fock_alpha : delta_cc_cot->bar_fock_beta;
              bf[(o_full + a) * n_ri + (o_full + a)] += bgap;
              bf[(o_full + b) * n_ri + (o_full + b)] += bgap;
              bf[ifull * n_ri + ifull] -= bgap;
              bf[jfull * n_ri + jfull] -= bgap;
            }
          }
        }
        mp2_ord_energy += e_ord_ij;
        mp2_c_couple_energy += e_cc_ij;
        e_mp2_occ[i] += 0.5 * e_ord_ij;
        e_mp2_occ[j] += 0.5 * e_ord_ij;

        if (options.enable_f12 && n_cabs > 0) {
          if (!cuda_uhf_mp2_pairs_ran) {
            std::fill(sel_i.begin(), sel_i.end(), 0.0);
            std::fill(sel_j.begin(), sel_j.end(), 0.0);
            sel_i[ifull] = 1.0;
            sel_j[jfull] = 1.0;
            same_aot::mp2_f12_same_spin_Inputs sin{};
            sin.exchange = exch_ri.data();
            sin.fit_i = fit_occ[ifull].data();
            sin.fit_j = fit_occ[jfull].data();
            sin.fock = fock_ri.data();
            sin.metric_double_commutator = state.metric_double_commutator.data();
            sin.metric_f12 = state.metric_f12.data();
            sin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
            sin.metric_f12_squared = state.metric_f12_squared.data();
            sin.raw_coulomb_j = rc_occ[jfull].data();
            sin.raw_double_commutator_i = rcm_occ[ifull].data();
            sin.raw_double_commutator_j = rcm_occ[jfull].data();
            sin.raw_f12_i = rf_occ[ifull].data();
            sin.raw_f12_j = rf_occ[jfull].data();
            sin.raw_f12_over_coulomb_i = rfg_occ[ifull].data();
            sin.raw_f12_over_coulomb_j = rfg_occ[jfull].data();
            sin.raw_f12_squared_i = rfs_occ[ifull].data();
            sin.raw_f12_squared_j = rfs_occ[jfull].data();
            sin.select_i = sel_i.data();
            sin.select_j = sel_j.data();
            if (!(cuda_device_id >= 0 && state.needs_compensated_corr_pairs())) {
              used_host_f12_energy_contractions = true;
            }
            const auto sout =
                same_aot::run_mp2_f12_same_spin_cpu(o_full, v, n_cabs, n_aux, sin, ss_arena.data(),
                                                    ss_arena.size(), &dispatch_uccsd_pair_gemm);
            total_work += same_aot::mp2_f12_same_spin_contraction_work(o_full, v, n_cabs, n_aux);
            const double ef = sout.pair_energy[0];
            mp2_f12_energy += ef;
            e_f12_occ[i] += 0.5 * ef;
            e_f12_occ[j] += 0.5 * ef;

            if (need_mp2_cabs_forces) {
              auto run_ss_vjp = [&](double w_ord, double w_f12, MolecularF12UhfRiCotangents& dst) {
                same_aot::mp2_f12_same_spin_vjp_Inputs vin{};
                vin.bar_ordinary_pair_energy = &w_ord;
                vin.bar_pair_energy = &w_f12;
                vin.exchange = sin.exchange;
                vin.fit_i = sin.fit_i;
                vin.fit_j = sin.fit_j;
                vin.fock = sin.fock;
                vin.metric_double_commutator = sin.metric_double_commutator;
                vin.metric_f12 = sin.metric_f12;
                vin.metric_f12_over_coulomb = sin.metric_f12_over_coulomb;
                vin.metric_f12_squared = sin.metric_f12_squared;
                vin.raw_coulomb_j = sin.raw_coulomb_j;
                vin.raw_double_commutator_i = sin.raw_double_commutator_i;
                vin.raw_double_commutator_j = sin.raw_double_commutator_j;
                vin.raw_f12_i = sin.raw_f12_i;
                vin.raw_f12_j = sin.raw_f12_j;
                vin.raw_f12_over_coulomb_i = sin.raw_f12_over_coulomb_i;
                vin.raw_f12_over_coulomb_j = sin.raw_f12_over_coulomb_j;
                vin.raw_f12_squared_i = sin.raw_f12_squared_i;
                vin.raw_f12_squared_j = sin.raw_f12_squared_j;
                vin.select_i = sin.select_i;
                vin.select_j = sin.select_j;
                const auto vout = same_aot::run_mp2_f12_same_spin_vjp_cpu(
                    o_full, v, n_cabs, n_aux, vin, ss_arena.data(), ss_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                total_work +=
                    same_aot::mp2_f12_same_spin_vjp_contraction_work(o_full, v, n_cabs, n_aux);
                add_vec(is_alpha ? dst.bar_fock_alpha : dst.bar_fock_beta, vout.bar_fock);
                add_vec(is_alpha ? dst.bar_exchange_alpha : dst.bar_exchange_beta,
                        vout.bar_exchange);
                add_occ_slice(is_alpha ? dst.bar_fit_corr_alpha : dst.bar_fit_corr_beta, o_full,
                              ifull, vout.bar_fit_i);
                add_occ_slice(is_alpha ? dst.bar_fit_corr_alpha : dst.bar_fit_corr_beta, o_full,
                              jfull, vout.bar_fit_j);
                add_occ_slice(is_alpha ? dst.bar_raw_coul_corr_alpha : dst.bar_raw_coul_corr_beta,
                              o_full, jfull, vout.bar_raw_coulomb_j);
                add_occ_slice(is_alpha ? dst.bar_raw_f12_alpha : dst.bar_raw_f12_beta, o_full,
                              ifull, vout.bar_raw_f12_i);
                add_occ_slice(is_alpha ? dst.bar_raw_f12_alpha : dst.bar_raw_f12_beta, o_full,
                              jfull, vout.bar_raw_f12_j);
                add_occ_slice(is_alpha ? dst.bar_raw_f12_sq_alpha : dst.bar_raw_f12_sq_beta, o_full,
                              ifull, vout.bar_raw_f12_squared_i);
                add_occ_slice(is_alpha ? dst.bar_raw_f12_sq_alpha : dst.bar_raw_f12_sq_beta, o_full,
                              jfull, vout.bar_raw_f12_squared_j);
                add_occ_slice(is_alpha ? dst.bar_raw_f12_over_r_alpha : dst.bar_raw_f12_over_r_beta,
                              o_full, ifull, vout.bar_raw_f12_over_coulomb_i);
                add_occ_slice(is_alpha ? dst.bar_raw_f12_over_r_alpha : dst.bar_raw_f12_over_r_beta,
                              o_full, jfull, vout.bar_raw_f12_over_coulomb_j);
                add_occ_slice(is_alpha ? dst.bar_raw_comm_alpha : dst.bar_raw_comm_beta, o_full,
                              ifull, vout.bar_raw_double_commutator_i);
                add_occ_slice(is_alpha ? dst.bar_raw_comm_alpha : dst.bar_raw_comm_beta, o_full,
                              jfull, vout.bar_raw_double_commutator_j);
                add_vec(dst.bar_metric_f12, vout.bar_metric_f12);
                add_vec(dst.bar_metric_f12_sq, vout.bar_metric_f12_squared);
                add_vec(dst.bar_metric_f12_over_r, vout.bar_metric_f12_over_coulomb);
                add_vec(dst.bar_metric_comm, vout.bar_metric_double_commutator);
              };
              if (use_compensated_ordinary_pair_vjp) {
                // Only the ordinary component is seeded. Its pullback needs the
                // Coulomb factors, Fock matrix, and the occupied pair selectors.
                same_aot::mp2_f12_same_spin_ordinary_vjp_Inputs vin{};
                vin.bar_ordinary_pair_energy = &bar_one;
                vin.fit_i = sin.fit_i;
                vin.fock = sin.fock;
                vin.raw_coulomb_j = sin.raw_coulomb_j;
                vin.select_i = sin.select_i;
                vin.select_j = sin.select_j;
                const auto vout = same_aot::run_mp2_f12_same_spin_ordinary_vjp_cpu(
                    o_full, v, n_cabs, n_aux, vin, ss_arena.data(), ss_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                total_work += same_aot::mp2_f12_same_spin_ordinary_vjp_contraction_work(
                    o_full, v, n_cabs, n_aux);
                auto& dst = *mp2_ord_cot;
                add_vec(is_alpha ? dst.bar_fock_alpha : dst.bar_fock_beta, vout.bar_fock);
                add_occ_slice(is_alpha ? dst.bar_fit_corr_alpha : dst.bar_fit_corr_beta, o_full,
                              ifull, vout.bar_fit_i);
                add_occ_slice(is_alpha ? dst.bar_raw_coul_corr_alpha : dst.bar_raw_coul_corr_beta,
                              o_full, jfull, vout.bar_raw_coulomb_j);
              } else {
                run_ss_vjp(bar_one, bar_zero, *mp2_ord_cot);
              }
              run_ss_vjp(bar_zero, bar_one, *mp2_f12_cot);
            }
          }
        } else if (need_mp2_cabs_forces) {
          // Conventional MP2 (enable_f12 == false) ordinary pullback via OBS goovv.
          UccsdIntegralCotangents bg_ord(g);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t b = 0; b < v; ++b) {
              const std::size_t idx = ((i * o + j) * v + a) * v + b;
              const double gv = g_oovv[idx];
              const double inv_g = 1.0 / (eps_v[a] + eps_v[b] - eps_o[i] - eps_o[j]);
              (is_alpha ? bg_ord.bar_goovv_aa[idx] : bg_ord.bar_goovv_bb[idx]) -= gv * inv_g;
              const double bgap = 0.5 * gv * gv * inv_g * inv_g;
              auto& bf = is_alpha ? mp2_ord_cot->bar_fock_alpha : mp2_ord_cot->bar_fock_beta;
              bf[(o_full + a) * n_ri + (o_full + a)] += bgap;
              bf[(o_full + b) * n_ri + (o_full + b)] += bgap;
              bf[ifull * n_ri + ifull] -= bgap;
              bf[jfull * n_ri + jfull] -= bgap;
            }
          if (mp2_ord_cot->bar_b_mo_corr_alpha.empty()) {
            mp2_ord_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
            mp2_ord_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
          }
          pullback_uccsd_integrals(g, bg_ord, n_ri, *mp2_ord_cot, plan);
        }
      }
    }
  };
  eval_mp2_same_spin(true, oa_full, active_occ_a, va, eps_oa, eps_va, g.goovv_aa, c_aa, e_mp2_occ_a,
                     e_f12_occ_a, bar_c_aa_from_mp2, bg_delta_cc.bar_goovv_aa);
  eval_mp2_same_spin(false, ob_full, active_occ_b, vb, eps_ob, eps_vb, g.goovv_bb, c_bb,
                     e_mp2_occ_b, e_f12_occ_b, bar_c_bb_from_mp2, bg_delta_cc.bar_goovv_bb);

  // Opposite-spin MP2-F12 via AOT mp2_f12_opp_spin (+ VJP).
  {
    std::vector<double> opp_arena;
    if (options.enable_f12 && oa >= 1 && ob >= 1 && va >= 1 && vb >= 1 && n_cabs >= 1) {
      const std::size_t p_sz =
          opp_aot::mp2_f12_opp_spin_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux);
      const std::size_t v_sz = need_mp2_cabs_forces ? opp_aot::mp2_f12_opp_spin_vjp_arena_elements(
                                                          oa_full, ob_full, n_mo, n_ri, n_aux)
                                                    : 0;
      const std::size_t ordinary_v_sz = need_mp2_cabs_forces && use_compensated_ordinary_pair_vjp
                                            ? opp_aot::mp2_f12_opp_spin_ordinary_vjp_arena_elements(
                                                  oa_full, ob_full, n_mo, n_ri, n_aux)
                                            : 0;
      opp_arena.assign(std::max({p_sz, v_sz, ordinary_v_sz}), 0.0);
    }
    std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < ob; ++j) {
        const std::size_t jfull = active_occ_b[j];
        double e_ord_ij = 0.0;
        double e_cc_ij = 0.0;
        for (std::size_t a = 0; a < va; ++a) {
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double gv = g.goovv_ab[idx];
            const double cv = options.enable_f12 ? c_ab[idx] : 0.0;
            const double inv_g = 1.0 / (eps_va[a] + eps_vb[b] - eps_oa[i] - eps_ob[j]);
            e_ord_ij -= gv * gv * inv_g;
            if (options.enable_f12) {
              e_cc_ij -= ((gv + cv) * (gv + cv) - gv * gv) * inv_g;
            }
            if (compute_forces) {
              const double c_eff = ccsd_f12_coupling ? cv : 0.0;
              const double mv = gv + c_eff;
              const double dmv = 2.0 * mv * inv_g;
              bg_delta_cc.bar_goovv_ab[idx] += dmv;
              if (ccsd_f12_coupling) bar_c_ab_from_mp2[idx] += dmv;
              const double bgap = -mv * mv * inv_g * inv_g;
              delta_cc_cot->bar_fock_alpha[(oa_full + a) * n_ri + (oa_full + a)] += bgap;
              delta_cc_cot->bar_fock_beta[(ob_full + b) * n_ri + (ob_full + b)] += bgap;
              delta_cc_cot->bar_fock_alpha[ifull * n_ri + ifull] -= bgap;
              delta_cc_cot->bar_fock_beta[jfull * n_ri + jfull] -= bgap;
            }
          }
        }
        mp2_ord_energy += e_ord_ij;
        mp2_c_couple_energy += e_cc_ij;
        e_mp2_occ_a[i] += 0.5 * e_ord_ij;
        e_mp2_occ_b[j] += 0.5 * e_ord_ij;

        if (options.enable_f12 && n_cabs > 0) {
          if (!cuda_uhf_mp2_pairs_ran) {
            std::fill(sel_i.begin(), sel_i.end(), 0.0);
            std::fill(sel_j.begin(), sel_j.end(), 0.0);
            sel_i[ifull] = 1.0;
            sel_j[jfull] = 1.0;
            opp_aot::mp2_f12_opp_spin_Inputs oin{};
            oin.cross_overlap = state.cross_overlap_ri.data();
            oin.exchange_alpha = state.exchange_ri_alpha.data();
            oin.exchange_beta = state.exchange_ri_beta.data();
            oin.fit_i_alpha = state.fit_by_occ_alpha[ifull].data();
            oin.fit_j_beta = state.fit_by_occ_beta[jfull].data();
            oin.fock_alpha = state.fock_ri_alpha.data();
            oin.fock_beta = state.fock_ri_beta.data();
            oin.metric_double_commutator = state.metric_double_commutator.data();
            oin.metric_geminal = state.metric_f12.data();
            oin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
            oin.metric_squared_geminal = state.metric_f12_squared.data();
            oin.raw_coulomb_j_beta = state.raw_coulomb_by_occ_beta[jfull].data();
            oin.raw_double_commutator_i_alpha =
                state.raw_double_commutator_by_occ_alpha[ifull].data();
            oin.raw_double_commutator_j_beta =
                state.raw_double_commutator_by_occ_beta[jfull].data();
            oin.raw_geminal_coulomb_i_alpha = state.raw_f12_over_coulomb_by_occ_alpha[ifull].data();
            oin.raw_geminal_coulomb_j_beta = state.raw_f12_over_coulomb_by_occ_beta[jfull].data();
            oin.raw_geminal_i_alpha = state.raw_f12_by_occ_alpha[ifull].data();
            oin.raw_geminal_j_beta = state.raw_f12_by_occ_beta[jfull].data();
            oin.raw_squared_geminal_i_alpha = state.raw_f12_squared_by_occ_alpha[ifull].data();
            oin.raw_squared_geminal_j_beta = state.raw_f12_squared_by_occ_beta[jfull].data();
            oin.select_i = sel_i.data();
            oin.select_j = sel_j.data();
            if (!(cuda_device_id >= 0 && state.needs_compensated_corr_pairs())) {
              used_host_f12_energy_contractions = true;
            }
            const auto oout = opp_aot::run_mp2_f12_opp_spin_cpu(
                oa_full, ob_full, n_mo, n_ri, n_aux, oin, opp_arena.data(), opp_arena.size(),
                &dispatch_uccsd_pair_gemm);
            total_work +=
                opp_aot::mp2_f12_opp_spin_contraction_work(oa_full, ob_full, n_mo, n_ri, n_aux);
            const double ef = oout.pair_energy[0];
            mp2_f12_energy += ef;
            e_f12_occ_a[i] += 0.5 * ef;
            e_f12_occ_b[j] += 0.5 * ef;

            if (need_mp2_cabs_forces) {
              auto run_opp_vjp = [&](double w_ord, double w_f12, MolecularF12UhfRiCotangents& dst) {
                opp_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
                vin.bar_ordinary_pair_energy = &w_ord;
                vin.bar_pair_energy = &w_f12;
                vin.cross_overlap = oin.cross_overlap;
                vin.exchange_alpha = oin.exchange_alpha;
                vin.exchange_beta = oin.exchange_beta;
                vin.fit_i_alpha = oin.fit_i_alpha;
                vin.fit_j_beta = oin.fit_j_beta;
                vin.fock_alpha = oin.fock_alpha;
                vin.fock_beta = oin.fock_beta;
                vin.metric_double_commutator = oin.metric_double_commutator;
                vin.metric_geminal = oin.metric_geminal;
                vin.metric_geminal_coulomb = oin.metric_geminal_coulomb;
                vin.metric_squared_geminal = oin.metric_squared_geminal;
                vin.raw_coulomb_j_beta = oin.raw_coulomb_j_beta;
                vin.raw_double_commutator_i_alpha = oin.raw_double_commutator_i_alpha;
                vin.raw_double_commutator_j_beta = oin.raw_double_commutator_j_beta;
                vin.raw_geminal_coulomb_i_alpha = oin.raw_geminal_coulomb_i_alpha;
                vin.raw_geminal_coulomb_j_beta = oin.raw_geminal_coulomb_j_beta;
                vin.raw_geminal_i_alpha = oin.raw_geminal_i_alpha;
                vin.raw_geminal_j_beta = oin.raw_geminal_j_beta;
                vin.raw_squared_geminal_i_alpha = oin.raw_squared_geminal_i_alpha;
                vin.raw_squared_geminal_j_beta = oin.raw_squared_geminal_j_beta;
                vin.select_i = oin.select_i;
                vin.select_j = oin.select_j;
                const auto vout = opp_aot::run_mp2_f12_opp_spin_vjp_cpu(
                    oa_full, ob_full, n_mo, n_ri, n_aux, vin, opp_arena.data(), opp_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                total_work += opp_aot::mp2_f12_opp_spin_vjp_contraction_work(oa_full, ob_full, n_mo,
                                                                             n_ri, n_aux);
                add_vec(dst.bar_cross_overlap, vout.bar_cross_overlap);
                add_vec(dst.bar_fock_alpha, vout.bar_fock_alpha);
                add_vec(dst.bar_fock_beta, vout.bar_fock_beta);
                add_vec(dst.bar_exchange_alpha, vout.bar_exchange_alpha);
                add_vec(dst.bar_exchange_beta, vout.bar_exchange_beta);
                add_occ_slice(dst.bar_fit_corr_alpha, oa_full, ifull, vout.bar_fit_i_alpha);
                add_occ_slice(dst.bar_fit_corr_beta, ob_full, jfull, vout.bar_fit_j_beta);
                add_occ_slice(dst.bar_raw_coul_corr_beta, ob_full, jfull,
                              vout.bar_raw_coulomb_j_beta);
                add_occ_slice(dst.bar_raw_f12_alpha, oa_full, ifull, vout.bar_raw_geminal_i_alpha);
                add_occ_slice(dst.bar_raw_f12_beta, ob_full, jfull, vout.bar_raw_geminal_j_beta);
                add_occ_slice(dst.bar_raw_f12_sq_alpha, oa_full, ifull,
                              vout.bar_raw_squared_geminal_i_alpha);
                add_occ_slice(dst.bar_raw_f12_sq_beta, ob_full, jfull,
                              vout.bar_raw_squared_geminal_j_beta);
                add_occ_slice(dst.bar_raw_f12_over_r_alpha, oa_full, ifull,
                              vout.bar_raw_geminal_coulomb_i_alpha);
                add_occ_slice(dst.bar_raw_f12_over_r_beta, ob_full, jfull,
                              vout.bar_raw_geminal_coulomb_j_beta);
                add_occ_slice(dst.bar_raw_comm_alpha, oa_full, ifull,
                              vout.bar_raw_double_commutator_i_alpha);
                add_occ_slice(dst.bar_raw_comm_beta, ob_full, jfull,
                              vout.bar_raw_double_commutator_j_beta);
                add_vec(dst.bar_metric_f12, vout.bar_metric_geminal);
                add_vec(dst.bar_metric_f12_sq, vout.bar_metric_squared_geminal);
                add_vec(dst.bar_metric_f12_over_r, vout.bar_metric_geminal_coulomb);
                add_vec(dst.bar_metric_comm, vout.bar_metric_double_commutator);
              };
              if (use_compensated_ordinary_pair_vjp) {
                opp_aot::mp2_f12_opp_spin_ordinary_vjp_Inputs vin{};
                vin.bar_ordinary_pair_energy = &bar_one;
                vin.fit_i_alpha = oin.fit_i_alpha;
                vin.fock_alpha = oin.fock_alpha;
                vin.fock_beta = oin.fock_beta;
                vin.raw_coulomb_j_beta = oin.raw_coulomb_j_beta;
                vin.select_i = oin.select_i;
                vin.select_j = oin.select_j;
                const auto vout = opp_aot::run_mp2_f12_opp_spin_ordinary_vjp_cpu(
                    oa_full, ob_full, n_mo, n_ri, n_aux, vin, opp_arena.data(), opp_arena.size(),
                    &dispatch_uccsd_pair_gemm);
                total_work += opp_aot::mp2_f12_opp_spin_ordinary_vjp_contraction_work(
                    oa_full, ob_full, n_mo, n_ri, n_aux);
                auto& dst = *mp2_ord_cot;
                add_vec(dst.bar_fock_alpha, vout.bar_fock_alpha);
                add_vec(dst.bar_fock_beta, vout.bar_fock_beta);
                add_occ_slice(dst.bar_fit_corr_alpha, oa_full, ifull, vout.bar_fit_i_alpha);
                add_occ_slice(dst.bar_raw_coul_corr_beta, ob_full, jfull,
                              vout.bar_raw_coulomb_j_beta);
              } else {
                run_opp_vjp(bar_one, bar_zero, *mp2_ord_cot);
              }
              run_opp_vjp(bar_zero, bar_one, *mp2_f12_cot);
            }
          }
        } else if (need_mp2_cabs_forces) {
          UccsdIntegralCotangents bg_ord(g);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
              const double gv = g.goovv_ab[idx];
              const double inv_g = 1.0 / (eps_va[a] + eps_vb[b] - eps_oa[i] - eps_ob[j]);
              bg_ord.bar_goovv_ab[idx] -= 2.0 * gv * inv_g;
              const double bgap = gv * gv * inv_g * inv_g;
              mp2_ord_cot->bar_fock_alpha[(oa_full + a) * n_ri + (oa_full + a)] += bgap;
              mp2_ord_cot->bar_fock_beta[(ob_full + b) * n_ri + (ob_full + b)] += bgap;
              mp2_ord_cot->bar_fock_alpha[ifull * n_ri + ifull] -= bgap;
              mp2_ord_cot->bar_fock_beta[jfull * n_ri + jfull] -= bgap;
            }
          if (mp2_ord_cot->bar_b_mo_corr_alpha.empty()) {
            mp2_ord_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
            mp2_ord_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
          }
          pullback_uccsd_integrals(g, bg_ord, n_ri, *mp2_ord_cot, plan);
        }
      }
    }
  }
  const double f12_uncoupled_energy = mp2_f12_energy - mp2_c_couple_energy;

  // In fused-force mode, fold mp2_ord_cot into mp2_f12_cot immediately after Section 5 so the
  // second RI cotangent bundle (~5-6 GiB on multi-H UHF) is freed before forward UCCSD / Lambda.
  bool mp2_cot_prefolded = false;
  if (compute_forces && need_mp2_cabs_forces && options.fused_force_weights.has_value()) {
    const auto& fw = *options.fused_force_weights;
    scale_uhf_ri_cotangents(*mp2_f12_cot, options.enable_f12 ? fw.w_mp2_f12 : 0.0);
    if (fw.w_mp2_ord != 0.0) {
      axpy_uhf_ri_cotangents(*mp2_f12_cot, fw.w_mp2_ord, *mp2_ord_cot);
    }
    mp2_ord_cot.reset();
    mp2_cot_prefolded = true;
  }

  // 6. Solve open-shell DF-UCCSD(-F12b) amplitude equations with Pulay DIIS.
  std::vector<double> t1a(oa * va, 0.0);
  std::vector<double> t1b(ob * vb, 0.0);
  std::vector<double> t2aa(oa * oa * va * va, 0.0);
  std::vector<double> t2ab(oa * ob * va * vb, 0.0);
  std::vector<double> t2bb(ob * ob * vb * vb, 0.0);

  // Initialize from MP2(-F12) doubles.
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t idx = ((i * oa + j) * va + a) * va + b;
          const double num = g.goovv_aa[idx] + (ccsd_f12_coupling ? c_aa[idx] : 0.0);
          t2aa[idx] = num / (eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b]);
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
          const double num = g.goovv_bb[idx] + (ccsd_f12_coupling ? c_bb[idx] : 0.0);
          t2bb[idx] = num / (eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b]);
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          const double num = g.goovv_ab[idx] + (ccsd_f12_coupling ? c_ab[idx] : 0.0);
          t2ab[idx] = num / (eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b]);
        }

  const std::size_t aux_tile = std::max<std::size_t>(1, options.ladder_aux_tile);
  double amp_tol = std::min(options.amplitude_tolerance, 1.0e-11);
  double eng_tol = std::min(options.energy_tolerance, 1.0e-12);
  double res_l2_tol = 1.0e-10;
  if (const char* env_tol = std::getenv("GQC_CCSD_AMP_TOL");
      env_tol != nullptr && env_tol[0] != '\0') {
    char* endp = nullptr;
    const double parsed = std::strtod(env_tol, &endp);
    if (endp != env_tol && std::isfinite(parsed) && parsed > 0.0 && parsed <= 1.0e-6) {
      res_l2_tol = parsed;
      amp_tol = std::min(amp_tol, parsed);
      eng_tol = std::min(eng_tol, parsed);
    }
  }

  const std::size_t s_t1a = t1a.size(), s_t1b = t1b.size(), s_t2aa = t2aa.size(),
                    s_t2ab = t2ab.size(), s_t2bb = t2bb.size();
  const std::size_t full_amp_sz = s_t1a + s_t1b + s_t2aa + s_t2ab + s_t2bb;

  detail::DiisGram gram;
  std::vector<std::vector<double>> diis_vecs;
  std::vector<std::vector<double>> diis_errs;
  double prev_e = std::numeric_limits<double>::quiet_NaN();
  double final_res_norm = 0.0;
  double e_cc_conv = 0.0;
  std::size_t iters_done = 0;
  bool converged = false;

#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<detail::UhfF12CouplingCudaEvaluator> cuda_f12_coup;
  if (cuda_device_id >= 0 && ccsd_f12_coupling) {
    cuda_f12_coup = std::make_unique<detail::UhfF12CouplingCudaEvaluator>(
        cuda_device_id, oa, ob, va, vb, c_aa, v_aa, v_vo_aa, c_bb, v_bb, v_vo_bb, c_ab, v_ab,
        v_vo_ab, v_ov_ab);
  }
  const bool need_cpu_f12_arenas = ccsd_f12_coupling && !cuda_f12_coup;
#else
  const bool need_cpu_f12_arenas = ccsd_f12_coupling;
#endif
  namespace f12_ss_aot = generativeqc::f12::ucc_f12_ss_aot;
  namespace f12_ab_aot = generativeqc::f12::ucc_f12_ab_aot;
  std::vector<double> f12_ss_a_arena(
      need_cpu_f12_arenas && oa > 0 && va > 0
          ? std::max({f12_ss_aot::ucc_f12_ss_res_arena_elements(oa, va),
                      f12_ss_aot::ucc_f12_ss_res_vjp_arena_elements(oa, va),
                      f12_ss_aot::ucc_f12_ss_ene_arena_elements(oa, va),
                      f12_ss_aot::ucc_f12_ss_ene_vjp_arena_elements(oa, va)})
          : 0,
      0.0);
  std::vector<double> f12_ss_b_arena(
      need_cpu_f12_arenas && ob > 0 && vb > 0
          ? std::max({f12_ss_aot::ucc_f12_ss_res_arena_elements(ob, vb),
                      f12_ss_aot::ucc_f12_ss_res_vjp_arena_elements(ob, vb),
                      f12_ss_aot::ucc_f12_ss_ene_arena_elements(ob, vb),
                      f12_ss_aot::ucc_f12_ss_ene_vjp_arena_elements(ob, vb)})
          : 0,
      0.0);
  std::vector<double> f12_ab_arena(
      need_cpu_f12_arenas && oa > 0 && ob > 0 && va > 0 && vb > 0
          ? std::max({f12_ab_aot::ucc_f12_ab_res_arena_elements(oa, ob, va, vb),
                      f12_ab_aot::ucc_f12_ab_res_vjp_arena_elements(oa, ob, va, vb),
                      f12_ab_aot::ucc_f12_ab_ene_arena_elements(oa, ob, va, vb),
                      f12_ab_aot::ucc_f12_ab_ene_vjp_arena_elements(oa, ob, va, vb)})
          : 0,
      0.0);

  // Optional FP32 auxiliary warm-start before exact FP64 DIIS polishing to full tolerance.
  bool in_fp32_warmup = false;
  std::vector<double> t2aa_init_bk, t2ab_init_bk, t2bb_init_bk;
#if GENERATIVEQC_HAS_CUDA
  const bool disable_fp32_uccsd = (std::getenv("GQC_F12_DISABLE_CCSD_FP32") != nullptr &&
                                   std::getenv("GQC_F12_DISABLE_CCSD_FP32")[0] == '1');
  if (!disable_fp32_uccsd && cuda_engine && std::max(va, vb) >= 32 && g.n_aux >= 48) {
    in_fp32_warmup = true;
    t2aa_init_bk = t2aa;
    t2ab_init_bk = t2ab;
    t2bb_init_bk = t2bb;
  }
#endif
  std::size_t fp32_iters = 0;
  std::size_t fp32_delta_iters = 0;
  std::size_t fp64_iters = 0;
  std::size_t fp32_stall_count = 0;
  double best_fp32_res = std::numeric_limits<double>::infinity();
  std::vector<double> best_fp32_t1a, best_fp32_t1b, best_fp32_t2aa, best_fp32_t2ab, best_fp32_t2bb;
  constexpr std::size_t kMaxFp32WarmupIters = 36;
  detail::AnchoredDeltaPolicy delta_policy;
  detail::ForwardCcsdRescuePolicy rescue_policy;
  std::vector<double> best_fp64_t1a, best_fp64_t1b, best_fp64_t2aa, best_fp64_t2ab, best_fp64_t2bb;
#if GENERATIVEQC_HAS_CUDA
  const bool fp32_delta_eligible = !disable_fp32_uccsd && static_cast<bool>(cuda_engine) &&
                                   std::max(va, vb) >= 32 && g.n_aux >= 48 &&
                                   detail::use_large_uhf_ccsd_primal(oa, ob, va, vb);
#else
  const bool fp32_delta_eligible = false;
#endif

  auto rollback_to_best_fp64 = [&]() {
    gram = {};
    diis_vecs.clear();
    diis_errs.clear();
    prev_e = std::numeric_limits<double>::quiet_NaN();
    if (!best_fp64_t1a.empty() || !best_fp64_t1b.empty()) {
      t1a = best_fp64_t1a;
      t1b = best_fp64_t1b;
      t2aa = best_fp64_t2aa;
      t2ab = best_fp64_t2ab;
      t2bb = best_fp64_t2bb;
    }
  };

  auto end_fp32_warmup = [&](bool rollback) {
    in_fp32_warmup = false;
#if GENERATIVEQC_HAS_CUDA
    if (rollback && cuda_engine) cuda_engine->release_fp32_cache();
#endif
    gram = {};
    diis_vecs.clear();
    diis_errs.clear();
    prev_e = std::numeric_limits<double>::quiet_NaN();
    if (rollback) {
      std::fill(t1a.begin(), t1a.end(), 0.0);
      std::fill(t1b.begin(), t1b.end(), 0.0);
      t2aa = t2aa_init_bk;
      t2ab = t2ab_init_bk;
      t2bb = t2bb_init_bk;
    } else if (!best_fp32_t1a.empty() || !best_fp32_t1b.empty()) {
      t1a = std::move(best_fp32_t1a);
      t1b = std::move(best_fp32_t1b);
      t2aa = std::move(best_fp32_t2aa);
      t2ab = std::move(best_fp32_t2ab);
      t2bb = std::move(best_fp32_t2bb);
    }
    best_fp32_t1a.clear();
    best_fp32_t1a.shrink_to_fit();
    best_fp32_t1b.clear();
    best_fp32_t1b.shrink_to_fit();
    best_fp32_t2aa.clear();
    best_fp32_t2aa.shrink_to_fit();
    best_fp32_t2ab.clear();
    best_fp32_t2ab.shrink_to_fit();
    best_fp32_t2bb.clear();
    best_fp32_t2bb.shrink_to_fit();
    t2aa_init_bk.clear();
    t2aa_init_bk.shrink_to_fit();
    t2ab_init_bk.clear();
    t2ab_init_bk.shrink_to_fit();
    t2bb_init_bk.clear();
    t2bb_init_bk.shrink_to_fit();
  };

  std::vector<double> r1a, r1b, r2aa, r2ab, r2bb;
  while (fp64_iters < rescue_policy.effective_max_iterations(options.max_iterations) ||
         delta_policy.certify_fp64_next) {
    double e_conv = 0.0;
    bool ran_fp32 = false;
    bool ran_fp32_delta = false;
#if GENERATIVEQC_HAS_CUDA
    if (in_fp32_warmup && cuda_engine) {
      F12ProfileScope prof_u32("uhf_ccsd_res_fp32", true);
      try {
        ran_fp32 = cuda_engine->eval_residuals_fp32_virtual(
            t1a, t1b, t2aa, t2ab, t2bb, aux_tile, e_conv, r1a, r1b, r2aa, r2ab, r2bb, total_work);
      } catch (...) {
        cuda_engine->release_fp32_cache();
        ran_fp32 = false;
      }
      if (!ran_fp32) {
        if (fp32_iters == 0) cuda_engine->release_fp32_cache();
        end_fp32_warmup(/*rollback=*/fp32_iters > 0);
      }
    } else if (delta_policy.active && fp32_delta_eligible &&
               detail::AnchoredDeltaPolicy::has_delta_budget(fp32_delta_iters,
                                                             options.max_iterations)) {
      F12ProfileScope prof_udelta("uhf_ccsd_res_fp32_delta", true);
      ran_fp32_delta = delta_policy.run_device_delta(
          [&]() {
            return cuda_engine->eval_residuals_fp32_delta_anchored(t1a, t1b, t2aa, t2ab, t2bb,
                                                                   aux_tile, e_conv, r1a, r1b, r2aa,
                                                                   r2ab, r2bb, total_work);
          },
          rollback_to_best_fp64, fp32_iters, fp32_delta_iters);
    }
#endif
    if (!ran_fp32 && !ran_fp32_delta) {
      F12ProfileScope prof_u64("uhf_ccsd_res", cuda_device_id >= 0);
      // Leave short solves and mixed-precision warmup unchanged. Late DIIS
      // extrapolates can amplify forbidden same-spin components. Only the
      // input is projected. Recompute and certify all five raw residuals.
      detail::project_late_uhf_trial(fp64_iters, oa, va, t2aa);
      detail::project_late_uhf_trial(fp64_iters, ob, vb, t2bb);
      eval_uccsd_res(t1a, t1b, t2aa, t2ab, t2bb, aux_tile, e_conv, r1a, r1b, r2aa, r2ab, r2bb);
    }
    if (ccsd_f12_coupling) {
      F12ProfileScope prof_uf12("uhf_f12_pair_res", cuda_device_id >= 0);
#if GENERATIVEQC_HAS_CUDA
      if (cuda_f12_coup) {
        cuda_f12_coup->eval_res(t1a, t1b, r1a, r1b, r2aa, r2ab, r2bb, total_work);
      } else
#endif
      {
        if (oa > 0 && va > 0) {
          used_host_f12_energy_contractions = true;
          f12_ss_aot::ucc_f12_ss_res_Inputs in{};
          in.c_ss = c_aa.data();
          in.t1 = t1a.data();
          in.v_ss = v_aa.data();
          in.v_vo_ss = v_vo_aa.data();
          const auto out = f12_ss_aot::run_ucc_f12_ss_res_cpu(
              oa, va, in, f12_ss_a_arena.data(), f12_ss_a_arena.size(), &dispatch_uccsd_gemm);
          total_work += f12_ss_aot::ucc_f12_ss_res_contraction_work(oa, va);
          for (std::size_t k = 0; k < s_t1a; ++k) r1a[k] += out.r1_f12[k];
          for (std::size_t k = 0; k < s_t2aa; ++k) r2aa[k] += out.r2_f12[k];
        }
        if (ob > 0 && vb > 0) {
          f12_ss_aot::ucc_f12_ss_res_Inputs in{};
          in.c_ss = c_bb.data();
          in.t1 = t1b.data();
          in.v_ss = v_bb.data();
          in.v_vo_ss = v_vo_bb.data();
          const auto out = f12_ss_aot::run_ucc_f12_ss_res_cpu(
              ob, vb, in, f12_ss_b_arena.data(), f12_ss_b_arena.size(), &dispatch_uccsd_gemm);
          total_work += f12_ss_aot::ucc_f12_ss_res_contraction_work(ob, vb);
          for (std::size_t k = 0; k < s_t1b; ++k) r1b[k] += out.r1_f12[k];
          for (std::size_t k = 0; k < s_t2bb; ++k) r2bb[k] += out.r2_f12[k];
        }
        if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
          f12_ab_aot::ucc_f12_ab_res_Inputs in{};
          in.c_ab = c_ab.data();
          in.t1a = t1a.data();
          in.t1b = t1b.data();
          in.v_ab = v_ab.data();
          in.v_ov_ab = v_ov_ab.data();
          in.v_vo_ab = v_vo_ab.data();
          const auto out = f12_ab_aot::run_ucc_f12_ab_res_cpu(
              oa, ob, va, vb, in, f12_ab_arena.data(), f12_ab_arena.size(), &dispatch_uccsd_gemm);
          total_work += f12_ab_aot::ucc_f12_ab_res_contraction_work(oa, ob, va, vb);
          for (std::size_t k = 0; k < s_t1a; ++k) r1a[k] += out.r1a_f12[k];
          for (std::size_t k = 0; k < s_t1b; ++k) r1b[k] += out.r1b_f12[k];
          for (std::size_t k = 0; k < s_t2ab; ++k) r2ab[k] += out.r2ab_f12[k];
        }
      }
    }

    double res_sq = 0.0;
    for (double v : r1a) res_sq += v * v;
    for (double v : r1b) res_sq += v * v;
    for (double v : r2aa) res_sq += v * v;
    for (double v : r2ab) res_sq += v * v;
    for (double v : r2bb) res_sq += v * v;
    const double res_l2 = std::sqrt(res_sq);
    final_res_norm = full_amp_sz > 0 ? std::sqrt(res_sq / static_cast<double>(full_amp_sz)) : 0.0;

    const double de = std::isfinite(prev_e) ? std::abs(e_conv - prev_e) : 1.0;
    const bool primal_ready = (final_res_norm < amp_tol && de < eng_tol && res_l2 < res_l2_tol);
    if (ran_fp32 || ran_fp32_delta) {
      ++fp32_iters;
      if (ran_fp32_delta) ++fp32_delta_iters;
    } else {
      ++fp64_iters;
    }
    iters_done = fp32_iters + fp64_iters;

    if (ran_fp32_delta) {
      const auto delta_obs = delta_policy.observe_delta(e_conv, res_l2, primal_ready);
      if (!delta_obs.accepted) {
        if (delta_obs.rollback_to_best) {
          rollback_to_best_fp64();
        }
        continue;
      }
      prev_e = e_conv;
      e_cc_conv = e_conv;
      if (primal_ready) {
        // Certify exact convergence on the very next iteration with full FP64 eval_residuals.
        continue;
      }
    } else if (ran_fp32) {
      prev_e = e_conv;
      e_cc_conv = e_conv;
      if (!std::isfinite(res_l2) || final_res_norm > 10.0) {
        end_fp32_warmup(/*rollback=*/true);
        continue;
      }
      if (res_l2 < best_fp32_res) {
        if (res_l2 < 0.98 * best_fp32_res) {
          fp32_stall_count = 0;
        } else {
          ++fp32_stall_count;
        }
        best_fp32_res = res_l2;
        best_fp32_t1a = t1a;
        best_fp32_t1b = t1b;
        best_fp32_t2aa = t2aa;
        best_fp32_t2ab = t2ab;
        best_fp32_t2bb = t2bb;
      } else {
        ++fp32_stall_count;
      }
      const bool hit_floor = (res_l2 < 5.0e-6) || (res_l2 < 2.0e-4 && fp32_stall_count >= 3) ||
                             (fp32_stall_count >= 5) || (fp32_iters >= kMaxFp32WarmupIters) ||
                             (fp32_iters >= 12 && res_l2 > 10.0 * best_fp32_res);
      if (hit_floor) {
        end_fp32_warmup(/*rollback=*/false);
        continue;
      }
    } else {
      const bool was_delta_anchor_refresh = delta_policy.used_delta_since_cert;
      const double prev_anchor_res = delta_policy.anchor_res_l2;
      const auto fp64_obs = delta_policy.observe_fp64(res_l2);
      if (fp64_obs.rollback_to_best) {
        rollback_to_best_fp64();
        continue;
      }
      if (fp64_obs.snapshot_best && fp32_delta_eligible) {
        best_fp64_t1a = t1a;
        best_fp64_t1b = t1b;
        best_fp64_t2aa = t2aa;
        best_fp64_t2ab = t2ab;
        best_fp64_t2bb = t2bb;
      }
      prev_e = e_conv;
      e_cc_conv = e_conv;
      if (primal_ready) {
        const char* diag = std::getenv("GQC_F12_DIAG_FOCK_SKEW");
        if (diag != nullptr && diag[0] == '1') {
          std::fprintf(stderr,
                       "[F12_PB_DIAG UHF] fp64_iters=%zu fp32_iters=%zu "
                       "primal_l2=%.17g delta_e=%.17g rms=%.17g\n",
                       fp64_iters, fp32_iters, res_l2, de, final_res_norm);
        }
        converged = true;
        break;
      }
      const bool flush_diis = rescue_policy.observe_fp64(fp64_iters, res_l2);
      const bool flush_anchor =
          was_delta_anchor_refresh && rescue_policy.observe_anchor_refresh(prev_anchor_res, res_l2);
      if (flush_diis || flush_anchor) {
        gram = {};
        diis_vecs.clear();
        diis_errs.clear();
      }
      if (fp64_iters >= options.max_iterations && !rescue_policy.extended) {
        if (rescue_policy.try_extend_budget(fp64_iters, res_l2, options.max_iterations)) {
          gram = {};
          diis_vecs.clear();
          diis_errs.clear();
        }
      }
      const bool can_delta =
          fp32_delta_eligible && !rescue_policy.use_damped_precond() &&
          detail::AnchoredDeltaPolicy::has_delta_budget(fp32_delta_iters, options.max_iterations);
      (void)delta_policy.try_enable_from_fp64(can_delta, res_l2, primal_ready);
    }

    std::vector<double> step(full_amp_sz, 0.0);
    double max_abs_dt = 0.0;
    std::size_t off = 0;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t a = 0; a < va; ++a) {
        const std::size_t ia = i * va + a;
        const double dt = rescue_policy.preconditioned_step(r1a[ia], eps_oa[i] - eps_va[a], false);
        step[off + ia] = dt;
        (void)core::update_finite_max_abs(max_abs_dt, dt);
      }
    off += s_t1a;
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t a = 0; a < vb; ++a) {
        const std::size_t ia = i * vb + a;
        const double dt = rescue_policy.preconditioned_step(r1b[ia], eps_ob[i] - eps_vb[a], false);
        step[off + ia] = dt;
        (void)core::update_finite_max_abs(max_abs_dt, dt);
      }
    off += s_t1b;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < va; ++b) {
            const std::size_t idx = ((i * oa + j) * va + a) * va + b;
            const double dt = rescue_policy.preconditioned_step(
                r2aa[idx], eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b], true);
            step[off + idx] = dt;
            (void)core::update_finite_max_abs(max_abs_dt, dt);
          }
    off += s_t2aa;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double dt = rescue_policy.preconditioned_step(
                r2ab[idx], eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b], true);
            step[off + idx] = dt;
            (void)core::update_finite_max_abs(max_abs_dt, dt);
          }
    off += s_t2ab;
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
            const double dt = rescue_policy.preconditioned_step(
                r2bb[idx], eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b], true);
            step[off + idx] = dt;
            (void)core::update_finite_max_abs(max_abs_dt, dt);
          }
    if (!ran_fp32 && !ran_fp32_delta && !rescue_policy.use_damped_precond() &&
        std::isfinite(max_abs_dt) &&
        max_abs_dt > detail::ForwardCcsdRescuePolicy::kOvershootTrigger) {
      if (rescue_policy.activate_overshoot()) {
        gram = {};
        diis_vecs.clear();
        diis_errs.clear();
      }
    }
    if (rescue_policy.use_damped_precond() && rescue_policy.trust_cap > 0.0 &&
        std::isfinite(max_abs_dt) && max_abs_dt > rescue_policy.trust_cap) {
      const double scale = rescue_policy.trust_cap / max_abs_dt;
      for (double& x : step) x *= scale;
    }
    {
      std::size_t o2 = 0;
      for (std::size_t k = 0; k < s_t1a; ++k) t1a[k] += step[o2 + k];
      o2 += s_t1a;
      for (std::size_t k = 0; k < s_t1b; ++k) t1b[k] += step[o2 + k];
      o2 += s_t1b;
      for (std::size_t k = 0; k < s_t2aa; ++k) t2aa[k] += step[o2 + k];
      o2 += s_t2aa;
      for (std::size_t k = 0; k < s_t2ab; ++k) t2ab[k] += step[o2 + k];
      o2 += s_t2ab;
      for (std::size_t k = 0; k < s_t2bb; ++k) t2bb[k] += step[o2 + k];
    }

    const std::size_t fwd_host_budget = resolve_f12_host_budget_bytes(
        options.mp2_f12.host_budget_mib, options.mp2_f12.host_memory_budget_bytes);
    const std::size_t max_fwd_diis =
        detail::compute_budgeted_diis_capacity(full_amp_sz * sizeof(double), fwd_host_budget,
                                               detail::DiisGram::capacity, diis_vecs.size());

    if (max_fwd_diis >= 2) {
      std::vector<double> state_vec;
      if (diis_vecs.size() >= max_fwd_diis) {
        gram.discard_oldest();
        state_vec = std::move(diis_vecs.front());
        diis_vecs.erase(diis_vecs.begin());
        diis_errs.erase(diis_errs.begin());
      }
      state_vec.resize(full_amp_sz);
      auto it = state_vec.begin();
      it = std::copy(t1a.begin(), t1a.end(), it);
      it = std::copy(t1b.begin(), t1b.end(), it);
      it = std::copy(t2aa.begin(), t2aa.end(), it);
      it = std::copy(t2ab.begin(), t2ab.end(), it);
      std::copy(t2bb.begin(), t2bb.end(), it);
      diis_vecs.push_back(std::move(state_vec));
      diis_errs.push_back(std::move(step));

      gram.update(diis_errs, diis_errs.size() - 1);
      std::vector<double> diis_weights;
      if (detail::solve_guarded_pulay_diis(
              gram, diis_vecs, diis_errs, rescue_policy.use_guarded_diis(), solve_linear_system_uhf,
              diis_weights, detail::ForwardCcsdRescuePolicy::kMaxWeightL1)) {
        std::fill(t1a.begin(), t1a.end(), 0.0);
        std::fill(t1b.begin(), t1b.end(), 0.0);
        std::fill(t2aa.begin(), t2aa.end(), 0.0);
        std::fill(t2ab.begin(), t2ab.end(), 0.0);
        std::fill(t2bb.begin(), t2bb.end(), 0.0);
        for (std::size_t p = 0; p < diis_weights.size(); ++p) {
          const double w = diis_weights[p];
          const double* sv = diis_vecs[p].data();
          std::size_t o2 = 0;
          for (std::size_t k = 0; k < s_t1a; ++k) t1a[k] += w * sv[o2 + k];
          o2 += s_t1a;
          for (std::size_t k = 0; k < s_t1b; ++k) t1b[k] += w * sv[o2 + k];
          o2 += s_t1b;
          for (std::size_t k = 0; k < s_t2aa; ++k) t2aa[k] += w * sv[o2 + k];
          o2 += s_t2aa;
          for (std::size_t k = 0; k < s_t2ab; ++k) t2ab[k] += w * sv[o2 + k];
          o2 += s_t2ab;
          for (std::size_t k = 0; k < s_t2bb; ++k) t2bb[k] += w * sv[o2 + k];
        }
      }
    }
  }
  diis_vecs.clear();
  diis_vecs.shrink_to_fit();
  diis_errs.clear();
  diis_errs.shrink_to_fit();
  best_fp64_t1a.clear();
  best_fp64_t1a.shrink_to_fit();
  best_fp64_t1b.clear();
  best_fp64_t1b.shrink_to_fit();
  best_fp64_t2aa.clear();
  best_fp64_t2aa.shrink_to_fit();
  best_fp64_t2ab.clear();
  best_fp64_t2ab.shrink_to_fit();
  best_fp64_t2bb.clear();
  best_fp64_t2bb.shrink_to_fit();
#if GENERATIVEQC_HAS_CUDA
  if (cuda_engine) cuda_engine->release_fp32_cache();
#endif
  if (!converged) {
    throw std::runtime_error("open-shell DF-UCCSD-F12b failed to converge within max_iterations");
  }

  // 7. Final UCCSD-F12b correlation energy and direct amplitude/integral gradients via compiler
  // AOT kernels (`df_uccsd_core_{amp,param}_vjp`, `ucc_f12_ss_ene[_vjp]`, `ucc_f12_ab_ene[_vjp]`).
  double e_c_couple = 0.0;
  double e_v_couple = 0.0;
  double e_s_couple = 0.0;
  std::vector<double> grad_t1a(s_t1a, 0.0), grad_t1b(s_t1b, 0.0);
  std::vector<double> grad_t2aa(s_t2aa, 0.0), grad_t2ab(s_t2ab, 0.0), grad_t2bb(s_t2bb, 0.0);
  std::vector<double> bar_c_aa_cc = bar_c_aa_from_mp2;
  std::vector<double> bar_c_bb_cc = bar_c_bb_from_mp2;
  std::vector<double> bar_c_ab_cc = bar_c_ab_from_mp2;
  std::vector<double> bar_v_aa_cc(s_t2aa, 0.0), bar_v_bb_cc(s_t2bb, 0.0), bar_v_ab_cc(s_t2ab, 0.0);
  const bool f12_force_cot = ccsd_f12_coupling && compute_forces;
  std::vector<double> bar_v_vo_aa_cc(f12_force_cot ? oa * oa * va * oa : 0, 0.0);
  std::vector<double> bar_v_vo_bb_cc(f12_force_cot ? ob * ob * vb * ob : 0, 0.0);
  std::vector<double> bar_v_vo_ab_cc(f12_force_cot ? oa * ob * va * ob : 0, 0.0);
  std::vector<double> bar_v_ov_ab_cc(f12_force_cot ? oa * ob * oa * vb : 0, 0.0);

  if (compute_forces) {
    const std::vector<double> z1a(s_t1a, 0.0), z1b(s_t1b, 0.0), z2aa(s_t2aa, 0.0),
        z2ab(s_t2ab, 0.0), z2bb(s_t2bb, 0.0);
    eval_uccsd_vjp(t1a, t1b, t2aa, t2ab, t2bb, 1.0, z1a, z1b, z2aa, z2ab, z2bb, aux_tile, grad_t1a,
                   grad_t1b, grad_t2aa, grad_t2ab, grad_t2bb, &bg_delta_cc);
  }
  if (ccsd_f12_coupling) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_f12_coup) {
      cuda_f12_coup->eval_ene(
          t1a, t1b, t2aa, t2ab, t2bb, compute_forces, e_c_couple, e_v_couple, e_s_couple,
          compute_forces ? &grad_t1a : nullptr, compute_forces ? &grad_t1b : nullptr,
          compute_forces ? &grad_t2aa : nullptr, compute_forces ? &grad_t2ab : nullptr,
          compute_forces ? &grad_t2bb : nullptr, compute_forces ? &bar_c_aa_cc : nullptr,
          compute_forces ? &bar_c_bb_cc : nullptr, compute_forces ? &bar_c_ab_cc : nullptr,
          compute_forces ? &bar_v_aa_cc : nullptr, compute_forces ? &bar_v_bb_cc : nullptr,
          compute_forces ? &bar_v_ab_cc : nullptr, compute_forces ? &bar_v_vo_aa_cc : nullptr,
          compute_forces ? &bar_v_vo_bb_cc : nullptr, compute_forces ? &bar_v_vo_ab_cc : nullptr,
          compute_forces ? &bar_v_ov_ab_cc : nullptr, total_work);
    } else
#endif
    {
      const double one = 1.0;
      if (oa > 0 && va > 0) {
        f12_ss_aot::ucc_f12_ss_ene_Inputs ein{};
        ein.c_ss = c_aa.data();
        ein.t1 = t1a.data();
        ein.t2 = t2aa.data();
        ein.v_ss = v_aa.data();
        ein.v_vo_ss = v_vo_aa.data();
        const auto eout = f12_ss_aot::run_ucc_f12_ss_ene_cpu(
            oa, va, ein, f12_ss_a_arena.data(), f12_ss_a_arena.size(), &dispatch_uccsd_gemm);
        total_work += f12_ss_aot::ucc_f12_ss_ene_contraction_work(oa, va);
        e_c_couple += *eout.e_c;
        e_v_couple += *eout.e_v;
        e_s_couple += *eout.e_s;
        if (compute_forces) {
          f12_ss_aot::ucc_f12_ss_ene_vjp_Inputs vin{};
          vin.bar_e_c = &one;
          vin.bar_e_s = &one;
          vin.bar_e_v = &one;
          vin.c_ss = c_aa.data();
          vin.t1 = t1a.data();
          vin.t2 = t2aa.data();
          vin.v_ss = v_aa.data();
          vin.v_vo_ss = v_vo_aa.data();
          const auto vout = f12_ss_aot::run_ucc_f12_ss_ene_vjp_cpu(
              oa, va, vin, f12_ss_a_arena.data(), f12_ss_a_arena.size(), &dispatch_uccsd_gemm);
          total_work += f12_ss_aot::ucc_f12_ss_ene_vjp_contraction_work(oa, va);
          for (std::size_t k = 0; k < s_t1a; ++k) grad_t1a[k] += vout.bar_t1[k];
          for (std::size_t k = 0; k < s_t2aa; ++k) {
            grad_t2aa[k] += vout.bar_t2[k];
            bar_c_aa_cc[k] += vout.bar_c_ss[k];
            bar_v_aa_cc[k] += vout.bar_v_ss[k];
          }
          for (std::size_t k = 0; k < bar_v_vo_aa_cc.size(); ++k) {
            bar_v_vo_aa_cc[k] += vout.bar_v_vo_ss[k];
          }
        }
      }
      if (ob > 0 && vb > 0) {
        f12_ss_aot::ucc_f12_ss_ene_Inputs ein{};
        ein.c_ss = c_bb.data();
        ein.t1 = t1b.data();
        ein.t2 = t2bb.data();
        ein.v_ss = v_bb.data();
        ein.v_vo_ss = v_vo_bb.data();
        const auto eout = f12_ss_aot::run_ucc_f12_ss_ene_cpu(
            ob, vb, ein, f12_ss_b_arena.data(), f12_ss_b_arena.size(), &dispatch_uccsd_gemm);
        total_work += f12_ss_aot::ucc_f12_ss_ene_contraction_work(ob, vb);
        e_c_couple += *eout.e_c;
        e_v_couple += *eout.e_v;
        e_s_couple += *eout.e_s;
        if (compute_forces) {
          f12_ss_aot::ucc_f12_ss_ene_vjp_Inputs vin{};
          vin.bar_e_c = &one;
          vin.bar_e_s = &one;
          vin.bar_e_v = &one;
          vin.c_ss = c_bb.data();
          vin.t1 = t1b.data();
          vin.t2 = t2bb.data();
          vin.v_ss = v_bb.data();
          vin.v_vo_ss = v_vo_bb.data();
          const auto vout = f12_ss_aot::run_ucc_f12_ss_ene_vjp_cpu(
              ob, vb, vin, f12_ss_b_arena.data(), f12_ss_b_arena.size(), &dispatch_uccsd_gemm);
          total_work += f12_ss_aot::ucc_f12_ss_ene_vjp_contraction_work(ob, vb);
          for (std::size_t k = 0; k < s_t1b; ++k) grad_t1b[k] += vout.bar_t1[k];
          for (std::size_t k = 0; k < s_t2bb; ++k) {
            grad_t2bb[k] += vout.bar_t2[k];
            bar_c_bb_cc[k] += vout.bar_c_ss[k];
            bar_v_bb_cc[k] += vout.bar_v_ss[k];
          }
          for (std::size_t k = 0; k < bar_v_vo_bb_cc.size(); ++k) {
            bar_v_vo_bb_cc[k] += vout.bar_v_vo_ss[k];
          }
        }
      }
      if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
        f12_ab_aot::ucc_f12_ab_ene_Inputs ein{};
        ein.c_ab = c_ab.data();
        ein.t1a = t1a.data();
        ein.t1b = t1b.data();
        ein.t2ab = t2ab.data();
        ein.v_ab = v_ab.data();
        ein.v_ov_ab = v_ov_ab.data();
        ein.v_vo_ab = v_vo_ab.data();
        const auto eout = f12_ab_aot::run_ucc_f12_ab_ene_cpu(
            oa, ob, va, vb, ein, f12_ab_arena.data(), f12_ab_arena.size(), &dispatch_uccsd_gemm);
        total_work += f12_ab_aot::ucc_f12_ab_ene_contraction_work(oa, ob, va, vb);
        e_c_couple += *eout.e_c;
        e_v_couple += *eout.e_v;
        e_s_couple += *eout.e_s;
        if (compute_forces) {
          f12_ab_aot::ucc_f12_ab_ene_vjp_Inputs vin{};
          vin.bar_e_c = &one;
          vin.bar_e_s = &one;
          vin.bar_e_v = &one;
          vin.c_ab = c_ab.data();
          vin.t1a = t1a.data();
          vin.t1b = t1b.data();
          vin.t2ab = t2ab.data();
          vin.v_ab = v_ab.data();
          vin.v_ov_ab = v_ov_ab.data();
          vin.v_vo_ab = v_vo_ab.data();
          const auto vout = f12_ab_aot::run_ucc_f12_ab_ene_vjp_cpu(
              oa, ob, va, vb, vin, f12_ab_arena.data(), f12_ab_arena.size(), &dispatch_uccsd_gemm);
          total_work += f12_ab_aot::ucc_f12_ab_ene_vjp_contraction_work(oa, ob, va, vb);
          for (std::size_t k = 0; k < s_t1a; ++k) grad_t1a[k] += vout.bar_t1a[k];
          for (std::size_t k = 0; k < s_t1b; ++k) grad_t1b[k] += vout.bar_t1b[k];
          for (std::size_t k = 0; k < s_t2ab; ++k) {
            grad_t2ab[k] += vout.bar_t2ab[k];
            bar_c_ab_cc[k] += vout.bar_c_ab[k];
            bar_v_ab_cc[k] += vout.bar_v_ab[k];
          }
          for (std::size_t k = 0; k < bar_v_vo_ab_cc.size(); ++k) {
            bar_v_vo_ab_cc[k] += vout.bar_v_vo_ab[k];
          }
          for (std::size_t k = 0; k < bar_v_ov_ab_cc.size(); ++k) {
            bar_v_ov_ab_cc[k] += vout.bar_v_ov_ab[k];
          }
        }
      }
    }
  }

  const double e_cc_f12b =
      ccsd_f12_coupling ? (e_cc_conv + f12_uncoupled_energy + e_c_couple + e_v_couple + e_s_couple)
                        : e_cc_conv;
  const double e_mp2_ref = ccsd_f12_coupling ? (mp2_ord_energy + mp2_f12_energy) : mp2_ord_energy;

  // 8. Optional spin-blocked UHF perturbative triples: ConventionalT or TPlus (#3202, #3530,
  // #3602).
  const bool run_tplus_scaling =
      options.enable_f12 && (options.triples_model == F12TriplesModel::TPlus ||
                             options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes);
  F12EffectiveTriplesModel effective_triples_report = F12EffectiveTriplesModel::None;
  if (options.triples_model == F12TriplesModel::ConventionalT) {
    effective_triples_report = F12EffectiveTriplesModel::ConventionalT;
  } else if (options.triples_model == F12TriplesModel::TPlus) {
    effective_triples_report = options.enable_f12
                                   ? F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes
                                   : F12EffectiveTriplesModel::ConventionalT;
  } else if (options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes) {
    effective_triples_report = F12EffectiveTriplesModel::TPlusConventionalAmplitudes;
  }
  double e_t_conv = 0.0;
  double e_triples = 0.0;
  std::vector<double> tplus_mp2_out;
  std::vector<double> tplus_f12_out;
  std::vector<double> tplus_triples_out;
  std::vector<double> tplus_scales_out;
  std::vector<double> tplus_mp2_a_out, tplus_f12_a_out, tplus_t_a_out, tplus_q_a_out;
  std::vector<double> tplus_mp2_b_out, tplus_f12_b_out, tplus_t_b_out, tplus_q_b_out;
  std::array<double, 16> telemetry{};
  std::optional<MolecularF12UhfRiCotangents> triples_cot;
  std::vector<double> grad_t1a_t, grad_t1b_t, grad_t2aa_t, grad_t2ab_t, grad_t2bb_t;
  if (options.triples_model == F12TriplesModel::ConventionalT ||
      options.triples_model == F12TriplesModel::TPlus ||
      options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes) {
    // Structural inactivity contract (#3602 §3a): precompute (T+) orbital weights q_i = 1 + F_i/M_i
    // before GPU triples execution because q_i depends only on (M_i, F_i), enabling single-pass
    // UhfTriplesPass::EnergyAndWeightedAdjoint to eliminate the separate primal pass (~90-130 s).
    std::vector<double> mp2_all, f12_all;
    std::unique_ptr<bool[]> inactive;
    std::vector<double> w_t_a(oa, 1.0), w_t_b(ob, 1.0);
    if (run_tplus_scaling) {
      mp2_all.assign(oa + ob, 0.0);
      f12_all.assign(oa + ob, 0.0);
      inactive.reset(new bool[oa + ob]{});
      const bool alpha_structurally_inactive = (va == 0 || ((oa > 0 ? (oa - 1) : 0) + ob) == 0);
      const bool beta_structurally_inactive = (vb == 0 || ((ob > 0 ? (ob - 1) : 0) + oa) == 0);
      for (std::size_t i = 0; i < oa; ++i) {
        mp2_all[i] = e_mp2_occ_a[i];
        f12_all[i] = e_f12_occ_a[i];
        inactive[i] = alpha_structurally_inactive;
      }
      for (std::size_t i = 0; i < ob; ++i) {
        mp2_all[oa + i] = e_mp2_occ_b[i];
        f12_all[oa + i] = e_f12_occ_b[i];
        inactive[oa + i] = beta_structurally_inactive;
      }
    }

    bool fused_cuda_triples_done = false;
    UhfTriplesEvalResult t_fwd{};
    std::optional<UccsdIntegralCotangents> bg_t_fused;
    UhfTriplesAdjoint t_adj_fused{};
#if GENERATIVEQC_HAS_CUDA
    if (compute_forces && cuda_engine) {
      if (run_tplus_scaling) {
        std::vector<double> zero_t(oa + ob, 0.0);
        const auto w_res = compute_tplus_correction_cpu(
            mp2_all, f12_all, zero_t, std::span<const bool>(inactive.get(), oa + ob));
        for (std::size_t i = 0; i < oa; ++i) w_t_a[i] = w_res.triples_cotangent[i];
        for (std::size_t i = 0; i < ob; ++i) w_t_b[i] = w_res.triples_cotangent[oa + i];
      }
      bg_t_fused.emplace(g);
      t_adj_fused.bar_t1a.assign(s_t1a, 0.0);
      t_adj_fused.bar_t1b.assign(s_t1b, 0.0);
      t_adj_fused.bar_t2aa.assign(s_t2aa, 0.0);
      t_adj_fused.bar_t2ab.assign(s_t2ab, 0.0);
      t_adj_fused.bar_t2bb.assign(s_t2bb, 0.0);
      t_adj_fused.bg = &(*bg_t_fused);
      t_adj_fused.w_occ_alpha = w_t_a;
      t_adj_fused.w_occ_beta = w_t_b;
      t_fwd = eval_uhf_triples(eps_oa, eps_va, eps_ob, eps_vb, t1a, t1b, t2aa, t2ab, t2bb,
                               &t_adj_fused, /*need_energy_with_adj=*/true);
      fused_cuda_triples_done = true;
    }
#endif
    if (!fused_cuda_triples_done) {
      t_fwd = eval_uhf_triples(eps_oa, eps_va, eps_ob, eps_vb, t1a, t1b, t2aa, t2ab, t2bb, nullptr);
    }
    e_t_conv = t_fwd.e_total;
    total_work += t_fwd.work;
    for (std::size_t s = 0; s < 4; ++s) {
      telemetry[s] = t_fwd.sector_energies[s];
      telemetry[4 + s] = t_fwd.sector_triples[s];
    }
    telemetry[8] = static_cast<double>(t_fwd.work);

    std::optional<TPlusResult> tplus_res;
    if (run_tplus_scaling) {
      std::vector<double> t_all(oa + ob, 0.0);
      for (std::size_t i = 0; i < oa; ++i) t_all[i] = t_fwd.e_occ_alpha[i];
      for (std::size_t i = 0; i < ob; ++i) t_all[oa + i] = t_fwd.e_occ_beta[i];
      tplus_res = compute_tplus_correction_cpu(mp2_all, f12_all, t_all,
                                               std::span<const bool>(inactive.get(), oa + ob));
      e_triples = tplus_res->energy;
      for (std::size_t i = 0; i < oa; ++i) w_t_a[i] = tplus_res->triples_cotangent[i];
      for (std::size_t i = 0; i < ob; ++i) w_t_b[i] = tplus_res->triples_cotangent[oa + i];
      telemetry[9] = std::abs(e_t_conv) > 1.0e-18 ? (e_triples / e_t_conv) : 1.0;
    } else {
      e_triples = e_t_conv;
      telemetry[9] = 1.0;
    }
    tplus_mp2_out.reserve(oa + ob);
    tplus_f12_out.reserve(oa + ob);
    tplus_triples_out.reserve(oa + ob);
    tplus_scales_out.reserve(oa + ob);
    tplus_mp2_a_out.reserve(oa);
    tplus_f12_a_out.reserve(oa);
    tplus_t_a_out.reserve(oa);
    tplus_q_a_out.reserve(oa);
    tplus_mp2_b_out.reserve(ob);
    tplus_f12_b_out.reserve(ob);
    tplus_t_b_out.reserve(ob);
    tplus_q_b_out.reserve(ob);
    for (std::size_t i = 0; i < oa; ++i) {
      const double f_a = options.enable_f12 ? e_f12_occ_a[i] : 0.0;
      tplus_mp2_out.push_back(e_mp2_occ_a[i]);
      tplus_f12_out.push_back(f_a);
      tplus_triples_out.push_back(t_fwd.e_occ_alpha[i]);
      tplus_scales_out.push_back(w_t_a[i]);
      tplus_mp2_a_out.push_back(e_mp2_occ_a[i]);
      tplus_f12_a_out.push_back(f_a);
      tplus_t_a_out.push_back(t_fwd.e_occ_alpha[i]);
      tplus_q_a_out.push_back(w_t_a[i]);
    }
    for (std::size_t i = 0; i < ob; ++i) {
      const double f_b = options.enable_f12 ? e_f12_occ_b[i] : 0.0;
      tplus_mp2_out.push_back(e_mp2_occ_b[i]);
      tplus_f12_out.push_back(f_b);
      tplus_triples_out.push_back(t_fwd.e_occ_beta[i]);
      tplus_scales_out.push_back(w_t_b[i]);
      tplus_mp2_b_out.push_back(e_mp2_occ_b[i]);
      tplus_f12_b_out.push_back(f_b);
      tplus_t_b_out.push_back(t_fwd.e_occ_beta[i]);
      tplus_q_b_out.push_back(w_t_b[i]);
    }

    if (compute_forces) {
      triples_cot.emplace(oa_full, ob_full, n_ri, n_aux);
      triples_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
      triples_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
      if (fused_cuda_triples_done) {
        grad_t1a_t = std::move(t_adj_fused.bar_t1a);
        grad_t1b_t = std::move(t_adj_fused.bar_t1b);
        grad_t2aa_t = std::move(t_adj_fused.bar_t2aa);
        grad_t2ab_t = std::move(t_adj_fused.bar_t2ab);
        grad_t2bb_t = std::move(t_adj_fused.bar_t2bb);
        pullback_uccsd_integrals(g, *bg_t_fused, n_ri, *triples_cot, plan);
        bg_t_fused.reset();
      } else {
        UccsdIntegralCotangents bg_t(g);
        UhfTriplesAdjoint t_adj;
        t_adj.bar_t1a.assign(s_t1a, 0.0);
        t_adj.bar_t1b.assign(s_t1b, 0.0);
        t_adj.bar_t2aa.assign(s_t2aa, 0.0);
        t_adj.bar_t2ab.assign(s_t2ab, 0.0);
        t_adj.bar_t2bb.assign(s_t2bb, 0.0);
        t_adj.bg = &bg_t;
        t_adj.w_occ_alpha = w_t_a;
        t_adj.w_occ_beta = w_t_b;
        (void)eval_uhf_triples(eps_oa, eps_va, eps_ob, eps_vb, t1a, t1b, t2aa, t2ab, t2bb, &t_adj);
        grad_t1a_t = std::move(t_adj.bar_t1a);
        grad_t1b_t = std::move(t_adj.bar_t1b);
        grad_t2aa_t = std::move(t_adj.bar_t2aa);
        grad_t2ab_t = std::move(t_adj.bar_t2ab);
        grad_t2bb_t = std::move(t_adj.bar_t2bb);
        pullback_uccsd_integrals(g, bg_t, n_ri, *triples_cot, plan);
      }

      // If (T+), pull back mp2_cotangent and f12_cotangent through AOT UHF MP2-F12 VJPs!
      if (tplus_res.has_value() && n_cabs > 0) {
        F12ProfileScope prof_utp_vjp("uhf_mp2_f12_pairs_vjp", cuda_device_id >= 0);
#if GENERATIVEQC_HAS_CUDA
        if (cuda_device_id >= 0 && !state.needs_compensated_corr_pairs()) {
          const std::span<const double> w_ord_a_sp(tplus_res->mp2_cotangent.data(), oa);
          const std::span<const double> w_ord_b_sp(tplus_res->mp2_cotangent.data() + oa, ob);
          const std::span<const double> w_f12_a_sp(tplus_res->f12_cotangent.data(), oa);
          const std::span<const double> w_f12_b_sp(tplus_res->f12_cotangent.data() + oa, ob);
          (void)detail::eval_uhf_mp2_f12_pairs_cuda(
              cuda_device_id, state, active_occ_a, active_occ_b, /*run_primal=*/false, w_ord_a_sp,
              w_ord_b_sp, w_f12_a_sp, w_f12_b_sp, nullptr, nullptr, &(*triples_cot), total_work);
        } else
#endif
        {
          auto pb_tplus_same = [&](bool is_alpha, std::size_t o_full,
                                   const std::vector<std::size_t>& act_occ, std::size_t v,
                                   std::size_t occ_offset) {
            const std::size_t o = act_occ.size();
            if (o < 2 || v < 1) return;
            const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
            const auto& exch_ri = is_alpha ? state.exchange_ri_alpha : state.exchange_ri_beta;
            const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
            const auto& rc_occ =
                is_alpha ? state.raw_coulomb_by_occ_alpha : state.raw_coulomb_by_occ_beta;
            const auto& rf_occ = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
            const auto& rfs_occ =
                is_alpha ? state.raw_f12_squared_by_occ_alpha : state.raw_f12_squared_by_occ_beta;
            const auto& rfg_occ = is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha
                                           : state.raw_f12_over_coulomb_by_occ_beta;
            const auto& rcm_occ = is_alpha ? state.raw_double_commutator_by_occ_alpha
                                           : state.raw_double_commutator_by_occ_beta;
            const std::size_t ss_arena_sz =
                same_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux);
            std::vector<std::pair<std::size_t, std::size_t>> pairs;
            pairs.reserve(o * (o - 1) / 2);
            for (std::size_t i = 0; i < o; ++i)
              for (std::size_t j = i + 1; j < o; ++j) pairs.emplace_back(i, j);
            tensor::CpuLinalgPlan w_plan = plan;
            w_plan.thread_ownership = tensor::CpuLinalgThreadOwnership::task_parallel;
            w_plan.provider_threads = 1;
            const std::size_t nw_max = (cuda_device_id >= 0 && use_comp_pairs && pairs.size() >= 4)
                                           ? std::min<std::size_t>(6, pairs.size())
                                           : std::size_t{1};
            detail::run_ordered_parallel_pairs(
                pairs.size(), nw_max, [&](std::size_t wid, std::size_t nw, auto&& commit_ordered) {
                  ScopedUccsdLinalgPlan w_scoped(nw > 1 ? w_plan : plan, use_comp_pairs);
#if GENERATIVEQC_HAS_CUDA
                  w_scoped.set_cuda_device(cuda_device_id);
#endif
                  std::vector<double> ss_arena(ss_arena_sz, 0.0);
                  std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
                  for (std::size_t p_idx = wid; p_idx < pairs.size(); p_idx += nw) {
                    const std::size_t i = pairs[p_idx].first;
                    const std::size_t j = pairs[p_idx].second;
                    const std::size_t ifull = act_occ[i];
                    const std::size_t jfull = act_occ[j];
                    const double w_ord = 0.5 * (tplus_res->mp2_cotangent[occ_offset + i] +
                                                tplus_res->mp2_cotangent[occ_offset + j]);
                    const double w_f12 = 0.5 * (tplus_res->f12_cotangent[occ_offset + i] +
                                                tplus_res->f12_cotangent[occ_offset + j]);
                    std::fill(sel_i.begin(), sel_i.end(), 0.0);
                    std::fill(sel_j.begin(), sel_j.end(), 0.0);
                    sel_i[ifull] = 1.0;
                    sel_j[jfull] = 1.0;
                    same_aot::mp2_f12_same_spin_vjp_Inputs vin{};
                    vin.bar_ordinary_pair_energy = &w_ord;
                    vin.bar_pair_energy = &w_f12;
                    vin.exchange = exch_ri.data();
                    vin.fit_i = fit_occ[ifull].data();
                    vin.fit_j = fit_occ[jfull].data();
                    vin.fock = fock_ri.data();
                    vin.metric_double_commutator = state.metric_double_commutator.data();
                    vin.metric_f12 = state.metric_f12.data();
                    vin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
                    vin.metric_f12_squared = state.metric_f12_squared.data();
                    vin.raw_coulomb_j = rc_occ[jfull].data();
                    vin.raw_double_commutator_i = rcm_occ[ifull].data();
                    vin.raw_double_commutator_j = rcm_occ[jfull].data();
                    vin.raw_f12_i = rf_occ[ifull].data();
                    vin.raw_f12_j = rf_occ[jfull].data();
                    vin.raw_f12_over_coulomb_i = rfg_occ[ifull].data();
                    vin.raw_f12_over_coulomb_j = rfg_occ[jfull].data();
                    vin.raw_f12_squared_i = rfs_occ[ifull].data();
                    vin.raw_f12_squared_j = rfs_occ[jfull].data();
                    vin.select_i = sel_i.data();
                    vin.select_j = sel_j.data();
                    const auto vout = same_aot::run_mp2_f12_same_spin_vjp_cpu(
                        o_full, v, n_cabs, n_aux, vin, ss_arena.data(), ss_arena.size(),
                        &dispatch_uccsd_pair_gemm);
                    commit_ordered(p_idx, [&]() {
                      add_vec(is_alpha ? triples_cot->bar_fock_alpha : triples_cot->bar_fock_beta,
                              vout.bar_fock);
                      add_vec(is_alpha ? triples_cot->bar_exchange_alpha
                                       : triples_cot->bar_exchange_beta,
                              vout.bar_exchange);
                      add_occ_slice(is_alpha ? triples_cot->bar_fit_corr_alpha
                                             : triples_cot->bar_fit_corr_beta,
                                    o_full, ifull, vout.bar_fit_i);
                      add_occ_slice(is_alpha ? triples_cot->bar_fit_corr_alpha
                                             : triples_cot->bar_fit_corr_beta,
                                    o_full, jfull, vout.bar_fit_j);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_coul_corr_alpha
                                             : triples_cot->bar_raw_coul_corr_beta,
                                    o_full, jfull, vout.bar_raw_coulomb_j);
                      add_occ_slice(
                          is_alpha ? triples_cot->bar_raw_f12_alpha : triples_cot->bar_raw_f12_beta,
                          o_full, ifull, vout.bar_raw_f12_i);
                      add_occ_slice(
                          is_alpha ? triples_cot->bar_raw_f12_alpha : triples_cot->bar_raw_f12_beta,
                          o_full, jfull, vout.bar_raw_f12_j);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_f12_sq_alpha
                                             : triples_cot->bar_raw_f12_sq_beta,
                                    o_full, ifull, vout.bar_raw_f12_squared_i);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_f12_sq_alpha
                                             : triples_cot->bar_raw_f12_sq_beta,
                                    o_full, jfull, vout.bar_raw_f12_squared_j);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_f12_over_r_alpha
                                             : triples_cot->bar_raw_f12_over_r_beta,
                                    o_full, ifull, vout.bar_raw_f12_over_coulomb_i);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_f12_over_r_alpha
                                             : triples_cot->bar_raw_f12_over_r_beta,
                                    o_full, jfull, vout.bar_raw_f12_over_coulomb_j);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_comm_alpha
                                             : triples_cot->bar_raw_comm_beta,
                                    o_full, ifull, vout.bar_raw_double_commutator_i);
                      add_occ_slice(is_alpha ? triples_cot->bar_raw_comm_alpha
                                             : triples_cot->bar_raw_comm_beta,
                                    o_full, jfull, vout.bar_raw_double_commutator_j);
                      add_vec(triples_cot->bar_metric_f12, vout.bar_metric_f12);
                      add_vec(triples_cot->bar_metric_f12_sq, vout.bar_metric_f12_squared);
                      add_vec(triples_cot->bar_metric_f12_over_r, vout.bar_metric_f12_over_coulomb);
                      add_vec(triples_cot->bar_metric_comm, vout.bar_metric_double_commutator);
                    });
                  }
                });
          };
          pb_tplus_same(true, oa_full, active_occ_a, va, 0);
          pb_tplus_same(false, ob_full, active_occ_b, vb, oa);
          if (oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
            const std::size_t opp_arena_sz =
                opp_aot::mp2_f12_opp_spin_vjp_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux);
            std::vector<std::pair<std::size_t, std::size_t>> ab_pairs;
            ab_pairs.reserve(oa * ob);
            for (std::size_t i = 0; i < oa; ++i)
              for (std::size_t j = 0; j < ob; ++j) ab_pairs.emplace_back(i, j);
            tensor::CpuLinalgPlan w_plan = plan;
            w_plan.thread_ownership = tensor::CpuLinalgThreadOwnership::task_parallel;
            w_plan.provider_threads = 1;
            const std::size_t nw_max =
                (cuda_device_id >= 0 && use_comp_pairs && ab_pairs.size() >= 4)
                    ? std::min<std::size_t>(6, ab_pairs.size())
                    : std::size_t{1};
            detail::run_ordered_parallel_pairs(
                ab_pairs.size(), nw_max,
                [&](std::size_t wid, std::size_t nw, auto&& commit_ordered) {
                  ScopedUccsdLinalgPlan w_scoped(nw > 1 ? w_plan : plan, use_comp_pairs);
#if GENERATIVEQC_HAS_CUDA
                  w_scoped.set_cuda_device(cuda_device_id);
#endif
                  std::vector<double> opp_arena(opp_arena_sz, 0.0);
                  std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
                  for (std::size_t p_idx = wid; p_idx < ab_pairs.size(); p_idx += nw) {
                    const std::size_t i = ab_pairs[p_idx].first;
                    const std::size_t j = ab_pairs[p_idx].second;
                    const std::size_t ifull = active_occ_a[i];
                    const std::size_t jfull = active_occ_b[j];
                    const double w_ord =
                        0.5 * (tplus_res->mp2_cotangent[i] + tplus_res->mp2_cotangent[oa + j]);
                    const double w_f12 =
                        0.5 * (tplus_res->f12_cotangent[i] + tplus_res->f12_cotangent[oa + j]);
                    std::fill(sel_i.begin(), sel_i.end(), 0.0);
                    std::fill(sel_j.begin(), sel_j.end(), 0.0);
                    sel_i[ifull] = 1.0;
                    sel_j[jfull] = 1.0;
                    opp_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
                    vin.bar_ordinary_pair_energy = &w_ord;
                    vin.bar_pair_energy = &w_f12;
                    vin.cross_overlap = state.cross_overlap_ri.data();
                    vin.exchange_alpha = state.exchange_ri_alpha.data();
                    vin.exchange_beta = state.exchange_ri_beta.data();
                    vin.fit_i_alpha = state.fit_by_occ_alpha[ifull].data();
                    vin.fit_j_beta = state.fit_by_occ_beta[jfull].data();
                    vin.fock_alpha = state.fock_ri_alpha.data();
                    vin.fock_beta = state.fock_ri_beta.data();
                    vin.metric_double_commutator = state.metric_double_commutator.data();
                    vin.metric_geminal = state.metric_f12.data();
                    vin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
                    vin.metric_squared_geminal = state.metric_f12_squared.data();
                    vin.raw_coulomb_j_beta = state.raw_coulomb_by_occ_beta[jfull].data();
                    vin.raw_double_commutator_i_alpha =
                        state.raw_double_commutator_by_occ_alpha[ifull].data();
                    vin.raw_double_commutator_j_beta =
                        state.raw_double_commutator_by_occ_beta[jfull].data();
                    vin.raw_geminal_coulomb_i_alpha =
                        state.raw_f12_over_coulomb_by_occ_alpha[ifull].data();
                    vin.raw_geminal_coulomb_j_beta =
                        state.raw_f12_over_coulomb_by_occ_beta[jfull].data();
                    vin.raw_geminal_i_alpha = state.raw_f12_by_occ_alpha[ifull].data();
                    vin.raw_geminal_j_beta = state.raw_f12_by_occ_beta[jfull].data();
                    vin.raw_squared_geminal_i_alpha =
                        state.raw_f12_squared_by_occ_alpha[ifull].data();
                    vin.raw_squared_geminal_j_beta =
                        state.raw_f12_squared_by_occ_beta[jfull].data();
                    vin.select_i = sel_i.data();
                    vin.select_j = sel_j.data();
                    const auto vout = opp_aot::run_mp2_f12_opp_spin_vjp_cpu(
                        oa_full, ob_full, n_mo, n_ri, n_aux, vin, opp_arena.data(),
                        opp_arena.size(), &dispatch_uccsd_pair_gemm);
                    commit_ordered(p_idx, [&]() {
                      add_vec(triples_cot->bar_cross_overlap, vout.bar_cross_overlap);
                      add_vec(triples_cot->bar_fock_alpha, vout.bar_fock_alpha);
                      add_vec(triples_cot->bar_fock_beta, vout.bar_fock_beta);
                      add_vec(triples_cot->bar_exchange_alpha, vout.bar_exchange_alpha);
                      add_vec(triples_cot->bar_exchange_beta, vout.bar_exchange_beta);
                      add_occ_slice(triples_cot->bar_fit_corr_alpha, oa_full, ifull,
                                    vout.bar_fit_i_alpha);
                      add_occ_slice(triples_cot->bar_fit_corr_beta, ob_full, jfull,
                                    vout.bar_fit_j_beta);
                      add_occ_slice(triples_cot->bar_raw_coul_corr_beta, ob_full, jfull,
                                    vout.bar_raw_coulomb_j_beta);
                      add_occ_slice(triples_cot->bar_raw_f12_alpha, oa_full, ifull,
                                    vout.bar_raw_geminal_i_alpha);
                      add_occ_slice(triples_cot->bar_raw_f12_beta, ob_full, jfull,
                                    vout.bar_raw_geminal_j_beta);
                      add_occ_slice(triples_cot->bar_raw_f12_sq_alpha, oa_full, ifull,
                                    vout.bar_raw_squared_geminal_i_alpha);
                      add_occ_slice(triples_cot->bar_raw_f12_sq_beta, ob_full, jfull,
                                    vout.bar_raw_squared_geminal_j_beta);
                      add_occ_slice(triples_cot->bar_raw_f12_over_r_alpha, oa_full, ifull,
                                    vout.bar_raw_geminal_coulomb_i_alpha);
                      add_occ_slice(triples_cot->bar_raw_f12_over_r_beta, ob_full, jfull,
                                    vout.bar_raw_geminal_coulomb_j_beta);
                      add_occ_slice(triples_cot->bar_raw_comm_alpha, oa_full, ifull,
                                    vout.bar_raw_double_commutator_i_alpha);
                      add_occ_slice(triples_cot->bar_raw_comm_beta, ob_full, jfull,
                                    vout.bar_raw_double_commutator_j_beta);
                      add_vec(triples_cot->bar_metric_f12, vout.bar_metric_geminal);
                      add_vec(triples_cot->bar_metric_f12_sq, vout.bar_metric_squared_geminal);
                      add_vec(triples_cot->bar_metric_f12_over_r, vout.bar_metric_geminal_coulomb);
                      add_vec(triples_cot->bar_metric_comm, vout.bar_metric_double_commutator);
                    });
                  }
                });
          }
        }
      }
    }
  }

  // 9. Amplitude diagnostics & 16-slot triples telemetry buffer.
  double t1_diag = 0.0, d1_diag = 0.0, max_t1 = 0.0, max_t2 = 0.0;
  compute_uhf_amplitude_diagnostics(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, plan, t1_diag,
                                    d1_diag, max_t1, max_t2);
  telemetry[10] = (compute_forces && options.triples_model != F12TriplesModel::None) ? 1.0 : 0.0;
  telemetry[11] = 1.0;  // UHF spin-blocked path
  telemetry[12] = t1_diag;
  telemetry[13] = d1_diag;
  telemetry[14] = max_t1;
  telemetry[15] = max_t2;

  MolecularDfCcsdF12Result res;
  res.is_unrestricted = true;
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = options.enable_f12 ? e_cabs_total : 0.0;
  res.mp2_ordinary_energy = mp2_ord_energy;
  res.mp2_f12_correction_energy = options.enable_f12 ? mp2_f12_energy : 0.0;
  res.ccsd_conventional_corr_energy = e_cc_conv;
  res.ccsd_f12b_corr_energy = e_cc_f12b;
  res.delta_ccsd_f12b_energy = e_cc_f12b - e_mp2_ref;
  res.conventional_triples_energy = e_t_conv;
  res.triples_energy = e_triples;
  res.effective_triples_model = effective_triples_report;
  res.tplus_mp2_occ = std::move(tplus_mp2_out);
  res.tplus_f12_occ = std::move(tplus_f12_out);
  res.tplus_triples_occ = std::move(tplus_triples_out);
  res.tplus_scale_factors = std::move(tplus_scales_out);
  res.tplus_mp2_occ_alpha = std::move(tplus_mp2_a_out);
  res.tplus_f12_occ_alpha = std::move(tplus_f12_a_out);
  res.tplus_triples_occ_alpha = std::move(tplus_t_a_out);
  res.tplus_scale_factors_alpha = std::move(tplus_q_a_out);
  res.tplus_mp2_occ_beta = std::move(tplus_mp2_b_out);
  res.tplus_f12_occ_beta = std::move(tplus_f12_b_out);
  res.tplus_triples_occ_beta = std::move(tplus_t_b_out);
  res.tplus_scale_factors_beta = std::move(tplus_q_b_out);
  res.total_energy =
      res.hf_energy + res.cabs_singles_energy + res.ccsd_f12b_corr_energy + res.triples_energy;
  res.n_occ = oa_full;
  res.n_vir = va;
  res.n_occ_alpha = oa_full;
  res.n_occ_beta = ob_full;
  res.n_vir_alpha = va;
  res.n_vir_beta = vb;
  res.n_frozen_core = n_frz;
  res.n_frozen_core_alpha = n_frz;
  res.n_frozen_core_beta = n_frz_b;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_obs_ao = state.n_obs_ao;
  res.ccsd_iterations = iters_done;
  res.final_residual_norm = final_res_norm;
  res.t1_diagnostic = t1_diag;
  res.d1_diagnostic = d1_diag;
  res.max_abs_t1 = max_t1;
  res.max_abs_t2 = max_t2;
  res.triples_telemetry = telemetry;
  res.mo_coefficients_obs = state.mo_coefficients_obs_alpha;
  res.mo_coefficients_obs_beta = state.mo_coefficients_obs_beta;
  res.obs_overlap = state.obs_overlap;
  res.homo_energy = state.homo_energy;
  res.lumo_energy = state.lumo_energy;
  res.homo_energy_alpha = state.homo_energy_alpha;
  res.homo_energy_beta = state.homo_energy_beta;
  res.has_spin_resolved_homo = state.has_spin_resolved_homo;
  res.s_squared = state.s_squared;
  res.spin_contamination = state.spin_contamination;
  res.stability_restarts = state.stability_restarts;
  res.internal_stability = state.internal_stability;
  res.frozen_occupied_indices = occ_space_a.frozen_indices;
  res.frozen_occupied_indices_beta = occ_space_b.frozen_indices;
  if (occ_space_a.has_boundary_shell_gap && occ_space_b.has_boundary_shell_gap) {
    res.has_boundary_shell_gap = true;
    res.boundary_shell_gap_eh =
        std::min(occ_space_a.boundary_shell_gap_eh, occ_space_b.boundary_shell_gap_eh);
  } else if (occ_space_a.has_boundary_shell_gap) {
    res.has_boundary_shell_gap = true;
    res.boundary_shell_gap_eh = occ_space_a.boundary_shell_gap_eh;
  } else if (occ_space_b.has_boundary_shell_gap) {
    res.has_boundary_shell_gap = true;
    res.boundary_shell_gap_eh = occ_space_b.boundary_shell_gap_eh;
  }

  // 10. Analytic nuclear forces via antisymmetric-packed UHF Lambda-GMRES + AOT pullbacks + UHF
  // CPHF.
  if (compute_forces) {
    // Pack only independent antisymmetric coordinates for t2aa (i<j, a<b) and t2bb (i<j, a<b)
    // so the Lambda Jacobian is strictly nonsingular even on small/empty spin blocks!
    const std::size_t np_oa = oa >= 2 ? (oa * (oa - 1) / 2) : 0;
    const std::size_t np_va = va >= 2 ? (va * (va - 1) / 2) : 0;
    const std::size_t np_ob = ob >= 2 ? (ob * (ob - 1) / 2) : 0;
    const std::size_t np_vb = vb >= 2 ? (vb * (vb - 1) / 2) : 0;
    const std::size_t p_aa = np_oa * np_va;
    const std::size_t p_bb = np_ob * np_vb;
    const std::size_t pack_dim = s_t1a + s_t1b + p_aa + s_t2ab + p_bb;

    std::vector<std::pair<std::size_t, std::size_t>> occ_pairs_a;
    occ_pairs_a.reserve(np_oa);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = i + 1; j < oa; ++j) occ_pairs_a.emplace_back(i, j);
    std::vector<std::pair<std::size_t, std::size_t>> occ_pairs_b;
    occ_pairs_b.reserve(np_ob);
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = i + 1; j < ob; ++j) occ_pairs_b.emplace_back(i, j);

    auto unpack_lambda = [&](std::span<const double> x, std::vector<double>& l1a,
                             std::vector<double>& l1b, std::vector<double>& l2aa,
                             std::vector<double>& l2ab, std::vector<double>& l2bb) {
      l1a.resize(s_t1a);
      std::copy_n(x.data(), s_t1a, l1a.data());
      std::size_t off = s_t1a;
      l1b.resize(s_t1b);
      std::copy_n(x.data() + off, s_t1b, l1b.data());
      off += s_t1b;
      if (l2aa.size() != s_t2aa) {
        l2aa.assign(s_t2aa, 0.0);
      } else {
        for (std::size_t i = 0; i < oa; ++i) {
          std::fill_n(l2aa.data() + (i * oa + i) * va * va, va * va, 0.0);
        }
      }
      const std::size_t off_aa = off;
      detail::host_parallel_for_chunks(np_oa, 1, [&](std::size_t p_beg, std::size_t p_end) {
        for (std::size_t p = p_beg; p < p_end; ++p) {
          const auto [i, j] = occ_pairs_a[p];
          double* const blk_ij = l2aa.data() + (i * oa + j) * va * va;
          double* const blk_ji = l2aa.data() + (j * oa + i) * va * va;
          const double* const src = x.data() + off_aa + p * np_va;
          std::size_t idx = 0;
          for (std::size_t a = 0; a < va; ++a) {
            blk_ij[a * va + a] = 0.0;
            blk_ji[a * va + a] = 0.0;
            for (std::size_t b = a + 1; b < va; ++b) {
              const double v = 0.25 * src[idx++];
              blk_ij[a * va + b] = v;
              blk_ji[a * va + b] = -v;
              blk_ij[b * va + a] = -v;
              blk_ji[b * va + a] = v;
            }
          }
        }
      });
      off += p_aa;
      l2ab.resize(s_t2ab);
      const std::size_t off_ab = off;
      detail::host_parallel_for_chunks(s_t2ab, 32768, [&](std::size_t b, std::size_t e) {
        std::copy_n(x.data() + off_ab + b, e - b, l2ab.data() + b);
      });
      off += s_t2ab;
      if (l2bb.size() != s_t2bb) {
        l2bb.assign(s_t2bb, 0.0);
      } else {
        for (std::size_t i = 0; i < ob; ++i) {
          std::fill_n(l2bb.data() + (i * ob + i) * vb * vb, vb * vb, 0.0);
        }
      }
      const std::size_t off_bb = off;
      detail::host_parallel_for_chunks(np_ob, 1, [&](std::size_t p_beg, std::size_t p_end) {
        for (std::size_t p = p_beg; p < p_end; ++p) {
          const auto [i, j] = occ_pairs_b[p];
          double* const blk_ij = l2bb.data() + (i * ob + j) * vb * vb;
          double* const blk_ji = l2bb.data() + (j * ob + i) * vb * vb;
          const double* const src = x.data() + off_bb + p * np_vb;
          std::size_t idx = 0;
          for (std::size_t a = 0; a < vb; ++a) {
            blk_ij[a * vb + a] = 0.0;
            blk_ji[a * vb + a] = 0.0;
            for (std::size_t b = a + 1; b < vb; ++b) {
              const double v = 0.25 * src[idx++];
              blk_ij[a * vb + b] = v;
              blk_ji[a * vb + b] = -v;
              blk_ij[b * vb + a] = -v;
              blk_ji[b * vb + a] = v;
            }
          }
        }
      });
    };
    auto pack_grad = [&](const std::vector<double>& g1a, const std::vector<double>& g1b,
                         const std::vector<double>& g2aa, const std::vector<double>& g2ab,
                         const std::vector<double>& g2bb, std::span<double> out_v,
                         double scale = 1.0) {
      std::size_t off = 0;
      for (std::size_t k = 0; k < s_t1a; ++k) out_v[off + k] = scale * g1a[k];
      off += s_t1a;
      for (std::size_t k = 0; k < s_t1b; ++k) out_v[off + k] = scale * g1b[k];
      off += s_t1b;
      const std::size_t off_aa = off;
      detail::host_parallel_for_chunks(np_oa, 1, [&](std::size_t p_beg, std::size_t p_end) {
        for (std::size_t p = p_beg; p < p_end; ++p) {
          const auto [i, j] = occ_pairs_a[p];
          const double* const blk_ij = g2aa.data() + (i * oa + j) * va * va;
          const double* const blk_ji = g2aa.data() + (j * oa + i) * va * va;
          double* const dst = out_v.data() + off_aa + p * np_va;
          std::size_t idx = 0;
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b) {
              dst[idx++] = scale * (blk_ij[a * va + b] - blk_ji[a * va + b] - blk_ij[b * va + a] +
                                    blk_ji[b * va + a]);
            }
        }
      });
      off += p_aa;
      const std::size_t off_ab = off;
      detail::host_parallel_for_chunks(s_t2ab, 32768, [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) out_v[off_ab + k] = scale * g2ab[k];
      });
      off += s_t2ab;
      const std::size_t off_bb = off;
      detail::host_parallel_for_chunks(np_ob, 1, [&](std::size_t p_beg, std::size_t p_end) {
        for (std::size_t p = p_beg; p < p_end; ++p) {
          const auto [i, j] = occ_pairs_b[p];
          const double* const blk_ij = g2bb.data() + (i * ob + j) * vb * vb;
          const double* const blk_ji = g2bb.data() + (j * ob + i) * vb * vb;
          double* const dst = out_v.data() + off_bb + p * np_vb;
          std::size_t idx = 0;
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b) {
              dst[idx++] = scale * (blk_ij[a * vb + b] - blk_ji[a * vb + b] - blk_ij[b * vb + a] +
                                    blk_ji[b * vb + a]);
            }
        }
      });
    };

    std::vector<double> diag_precond(pack_dim, 0.0);
    {
      std::size_t off = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t a = 0; a < va; ++a)
          diag_precond[off++] = std::max(std::abs(eps_va[a] - eps_oa[i]), 1.0e-2);
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t a = 0; a < vb; ++a)
          diag_precond[off++] = std::max(std::abs(eps_vb[a] - eps_ob[i]), 1.0e-2);
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b)
              diag_precond[off++] =
                  std::max(std::abs(eps_va[a] + eps_va[b] - eps_oa[i] - eps_oa[j]), 1.0e-2);
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b)
              diag_precond[off++] =
                  std::max(std::abs(eps_va[a] + eps_vb[b] - eps_oa[i] - eps_ob[j]), 1.0e-2);
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b)
              diag_precond[off++] =
                  std::max(std::abs(eps_vb[a] + eps_vb[b] - eps_ob[i] - eps_ob[j]), 1.0e-2);
    }

    // Compiler-derived F12 residual VJP helper (`ucc_f12_{ss,ab}_res_vjp`).
    auto apply_f12_res_vjp = [&](const std::vector<double>& l1a, const std::vector<double>& l1b,
                                 const std::vector<double>& l2aa, const std::vector<double>& l2ab,
                                 const std::vector<double>& l2bb, std::vector<double>* bt1a,
                                 std::vector<double>* bt1b, std::vector<double>* bc_aa,
                                 std::vector<double>* bc_bb, std::vector<double>* bc_ab,
                                 std::vector<double>* bv_aa, std::vector<double>* bv_bb,
                                 std::vector<double>* bv_ab, std::vector<double>* bv_vo_aa,
                                 std::vector<double>* bv_vo_bb, std::vector<double>* bv_vo_ab,
                                 std::vector<double>* bv_ov_ab) {
      if (!ccsd_f12_coupling) return;
#if GENERATIVEQC_HAS_CUDA
      if (cuda_f12_coup) {
        cuda_f12_coup->eval_res_vjp(t1a, t1b, l1a, l1b, l2aa, l2ab, l2bb, bt1a, bt1b, bc_aa, bc_bb,
                                    bc_ab, bv_aa, bv_bb, bv_ab, bv_vo_aa, bv_vo_bb, bv_vo_ab,
                                    bv_ov_ab, total_work);
        return;
      }
#endif
      if (oa > 0 && va > 0) {
        f12_ss_aot::ucc_f12_ss_res_vjp_Inputs vin{};
        vin.bar_r1_f12 = l1a.data();
        vin.bar_r2_f12 = l2aa.data();
        vin.t1 = t1a.data();
        vin.v_vo_ss = v_vo_aa.data();
        const auto vout = f12_ss_aot::run_ucc_f12_ss_res_vjp_cpu(
            oa, va, vin, f12_ss_a_arena.data(), f12_ss_a_arena.size(), &dispatch_uccsd_gemm);
        total_work += f12_ss_aot::ucc_f12_ss_res_vjp_contraction_work(oa, va);
        if (bt1a)
          for (std::size_t k = 0; k < s_t1a; ++k) (*bt1a)[k] += vout.bar_t1[k];
        if (bc_aa)
          for (std::size_t k = 0; k < s_t2aa; ++k) (*bc_aa)[k] += vout.bar_c_ss[k];
        if (bv_aa)
          for (std::size_t k = 0; k < s_t2aa; ++k) (*bv_aa)[k] += vout.bar_v_ss[k];
        if (bv_vo_aa)
          for (std::size_t k = 0; k < bv_vo_aa->size(); ++k) (*bv_vo_aa)[k] += vout.bar_v_vo_ss[k];
      }
      if (ob > 0 && vb > 0) {
        f12_ss_aot::ucc_f12_ss_res_vjp_Inputs vin{};
        vin.bar_r1_f12 = l1b.data();
        vin.bar_r2_f12 = l2bb.data();
        vin.t1 = t1b.data();
        vin.v_vo_ss = v_vo_bb.data();
        const auto vout = f12_ss_aot::run_ucc_f12_ss_res_vjp_cpu(
            ob, vb, vin, f12_ss_b_arena.data(), f12_ss_b_arena.size(), &dispatch_uccsd_gemm);
        total_work += f12_ss_aot::ucc_f12_ss_res_vjp_contraction_work(ob, vb);
        if (bt1b)
          for (std::size_t k = 0; k < s_t1b; ++k) (*bt1b)[k] += vout.bar_t1[k];
        if (bc_bb)
          for (std::size_t k = 0; k < s_t2bb; ++k) (*bc_bb)[k] += vout.bar_c_ss[k];
        if (bv_bb)
          for (std::size_t k = 0; k < s_t2bb; ++k) (*bv_bb)[k] += vout.bar_v_ss[k];
        if (bv_vo_bb)
          for (std::size_t k = 0; k < bv_vo_bb->size(); ++k) (*bv_vo_bb)[k] += vout.bar_v_vo_ss[k];
      }
      if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
        f12_ab_aot::ucc_f12_ab_res_vjp_Inputs vin{};
        vin.bar_r1a_f12 = l1a.data();
        vin.bar_r1b_f12 = l1b.data();
        vin.bar_r2ab_f12 = l2ab.data();
        vin.t1a = t1a.data();
        vin.t1b = t1b.data();
        vin.v_ov_ab = v_ov_ab.data();
        vin.v_vo_ab = v_vo_ab.data();
        const auto vout = f12_ab_aot::run_ucc_f12_ab_res_vjp_cpu(
            oa, ob, va, vb, vin, f12_ab_arena.data(), f12_ab_arena.size(), &dispatch_uccsd_gemm);
        total_work += f12_ab_aot::ucc_f12_ab_res_vjp_contraction_work(oa, ob, va, vb);
        if (bt1a)
          for (std::size_t k = 0; k < s_t1a; ++k) (*bt1a)[k] += vout.bar_t1a[k];
        if (bt1b)
          for (std::size_t k = 0; k < s_t1b; ++k) (*bt1b)[k] += vout.bar_t1b[k];
        if (bc_ab)
          for (std::size_t k = 0; k < s_t2ab; ++k) (*bc_ab)[k] += vout.bar_c_ab[k];
        if (bv_ab)
          for (std::size_t k = 0; k < s_t2ab; ++k) (*bv_ab)[k] += vout.bar_v_ab[k];
        if (bv_vo_ab)
          for (std::size_t k = 0; k < bv_vo_ab->size(); ++k) (*bv_vo_ab)[k] += vout.bar_v_vo_ab[k];
        if (bv_ov_ab)
          for (std::size_t k = 0; k < bv_ov_ab->size(); ++k) (*bv_ov_ab)[k] += vout.bar_v_ov_ab[k];
      }
    };

    // Reusable scratch vectors across all outer FP64 and inner FP32 Lambda iterations
    // (eliminates repeated ~1 GiB/iter malloc/zero-fill/free page-fault overhead on heavy UHF).
    std::vector<double> lam_l1a, lam_l1b, lam_l2aa, lam_l2ab, lam_l2bb;
    std::vector<double> lam_bt1a, lam_bt1b, lam_bt2aa, lam_bt2ab, lam_bt2bb;
    const response::LinearResponseProblem lambda_problem(
        pack_dim, [&](std::span<const double> x, std::span<double> y) {
          unpack_lambda(x, lam_l1a, lam_l1b, lam_l2aa, lam_l2ab, lam_l2bb);
          eval_uccsd_vjp(t1a, t1b, t2aa, t2ab, t2bb, 0.0, lam_l1a, lam_l1b, lam_l2aa, lam_l2ab,
                         lam_l2bb, aux_tile, lam_bt1a, lam_bt1b, lam_bt2aa, lam_bt2ab, lam_bt2bb,
                         nullptr, /*packed_lambda=*/true);
          apply_f12_res_vjp(lam_l1a, lam_l1b, lam_l2aa, lam_l2ab, lam_l2bb, &lam_bt1a, &lam_bt1b,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr);
          pack_grad(lam_bt1a, lam_bt1b, lam_bt2aa, lam_bt2ab, lam_bt2bb, y, 1.0);
        });
    const std::size_t lambda_host_budget_bytes =
        detail::resolve_live_host_solver_budget_bytes(resolve_f12_host_budget_bytes(
            options.mp2_f12.host_budget_mib, options.mp2_f12.host_memory_budget_bytes));

    auto solve_uhf_lambda = [&](std::span<const double> rhs) {
      F12ProfileScope prof_lam("lambda_solve");
#if GENERATIVEQC_HAS_CUDA
      const bool disable_fp32_lambda =
          disable_fp32_uccsd || (std::getenv("GQC_F12_DISABLE_LAMBDA_FP32") != nullptr &&
                                 std::getenv("GQC_F12_DISABLE_LAMBDA_FP32")[0] == '1');
      if (cuda_engine && !disable_fp32_lambda && std::max(va, vb) >= 16 && g.n_aux >= 16) {
        struct UhfLambdaCacheGuard {
          detail::UhfCcsdCudaEngine* eng;
          ~UhfLambdaCacheGuard() noexcept {
            if (eng) eng->release_lambda_fp32_cache();
          }
        } guard{cuda_engine.get()};
        auto approx_apply = [&](std::span<const double> x, std::span<double> y) -> bool {
          unpack_lambda(x, lam_l1a, lam_l1b, lam_l2aa, lam_l2ab, lam_l2bb);
          bool ok = false;
          {
            F12ProfileScope prof_vjp_f32("uhf_ccsd_amp_vjp_fp32", true);
            ok = cuda_engine->eval_residual_vjp_fp32(t1a, t1b, t2aa, t2ab, t2bb, lam_l1a, lam_l1b,
                                                     lam_l2aa, lam_l2ab, lam_l2bb, lam_bt1a,
                                                     lam_bt1b, lam_bt2aa, lam_bt2ab, lam_bt2bb,
                                                     total_work, /*packed_lambda=*/true);
          }
          if (!ok) return false;
          apply_f12_res_vjp(lam_l1a, lam_l1b, lam_l2aa, lam_l2ab, lam_l2bb, &lam_bt1a, &lam_bt1b,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr);
          pack_grad(lam_bt1a, lam_bt1b, lam_bt2aa, lam_bt2ab, lam_bt2bb, y, 1.0);
          return true;
        };
        return detail::solve_lambda_mixed_precision_ir(lambda_problem, approx_apply, rhs,
                                                       diag_precond, lambda_host_budget_bytes);
      }
#endif
      return detail::solve_lambda_budgeted_diis_or_gmres(lambda_problem, rhs, diag_precond,
                                                         lambda_host_budget_bytes);
    };

    // Helper: pull back bar_c_aa, bar_c_bb, bar_c_ab into RI cotangents.
    auto pullback_c_uhf = [&](const std::vector<double>& bc_aa, const std::vector<double>& bc_bb,
                              const std::vector<double>& bc_ab, MolecularF12UhfRiCotangents& cot) {
      if (!options.enable_f12 || n_cabs == 0) return;
      auto pb_ss = [&](bool is_alpha, std::size_t o_full, const std::vector<std::size_t>& act_occ,
                       std::size_t v, const std::vector<double>& bc_ss) {
        const std::size_t o = act_occ.size();
        const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
        const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
        const auto& raw_f12 = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
        auto& bf_ri = is_alpha ? cot.bar_fock_alpha : cot.bar_fock_beta;
        auto& bfit = is_alpha ? cot.bar_fit_corr_alpha : cot.bar_fit_corr_beta;
        auto& braw = is_alpha ? cot.bar_raw_f12_alpha : cot.bar_raw_f12_beta;
        std::vector<double> f_vc(v * n_cabs, 0.0), bar_f_vc(v * n_cabs, 0.0);
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            f_vc[a * n_cabs + x] = fock_ri[(o_full + a) * n_ri + (n_mo + x)];
        for (std::size_t i = 0; i < o; ++i) {
          const std::size_t ifull = act_occ[i];
          for (std::size_t j = i + 1; j < o; ++j) {
            const std::size_t jfull = act_occ[j];
            std::vector<double> bar_c_dir(v * v, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t b = 0; b < v; ++b) {
                const double sab =
                    bc_ss[((i * o + j) * v + a) * v + b] - bc_ss[((j * o + i) * v + a) * v + b];
                const double sba =
                    bc_ss[((i * o + j) * v + b) * v + a] - bc_ss[((j * o + i) * v + b) * v + a];
                bar_c_dir[a * v + b] = 0.25 * (sab - sba);
              }
            const auto g_vc = build_robust_df_pair_matrix_uhf(
                n_aux, n_ri, v, o_full, n_cabs, n_mo, fit_occ[ifull], fit_occ[jfull],
                raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
            const auto g_cv = build_robust_df_pair_matrix_uhf(
                n_aux, n_ri, n_cabs, n_mo, v, o_full, fit_occ[ifull], fit_occ[jfull],
                raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
            std::vector<double> bg_vc(v * n_cabs, 0.0), bg_cv(n_cabs * v, 0.0);
            tensor::cpu_gemm('N', 'N', v, n_cabs, v, bar_c_dir.data(), f_vc.data(), bg_vc.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'N', v, n_cabs, v, bar_c_dir.data(), g_vc.data(), bar_f_vc.data(),
                             1.0, 1.0, plan);
            tensor::cpu_gemm('N', 'T', v, n_cabs, v, bar_c_dir.data(), g_cv.data(), bar_f_vc.data(),
                             1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', n_cabs, v, v, f_vc.data(), bar_c_dir.data(), bg_cv.data(),
                             1.0, 0.0, plan);
            pullback_robust_df_pair_matrix_uhf(n_aux, o_full, o_full, n_ri, ifull, jfull, v, o_full,
                                               n_cabs, n_mo, bg_vc, fit_occ[ifull], fit_occ[jfull],
                                               raw_f12[ifull], raw_f12[jfull], state.metric_f12,
                                               bfit, bfit, braw, braw, cot.bar_metric_f12, plan);
            pullback_robust_df_pair_matrix_uhf(
                n_aux, o_full, o_full, n_ri, ifull, jfull, n_cabs, n_mo, v, o_full, bg_cv,
                fit_occ[ifull], fit_occ[jfull], raw_f12[ifull], raw_f12[jfull], state.metric_f12,
                bfit, bfit, braw, braw, cot.bar_metric_f12, plan);
          }
        }
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            bf_ri[(o_full + a) * n_ri + (n_mo + x)] += bar_f_vc[a * n_cabs + x];
      };
      pb_ss(true, oa_full, active_occ_a, va, bc_aa);
      pb_ss(false, ob_full, active_occ_b, vb, bc_bb);

      // Opposite-spin C_ab pullback through dress_opp_spin_ri!
      std::vector<double> fa_vc(va * n_cabs, 0.0), fb_vc(vb * n_cabs, 0.0);
      std::vector<double> bar_fa_vc(va * n_cabs, 0.0), bar_fb_vc(vb * n_cabs, 0.0);
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t x = 0; x < n_cabs; ++x)
          fa_vc[a * n_cabs + x] = state.fock_ri_alpha[(oa_full + a) * n_ri + (n_mo + x)];
      for (std::size_t b = 0; b < vb; ++b)
        for (std::size_t x = 0; x < n_cabs; ++x)
          fb_vc[b * n_cabs + x] = state.fock_ri_beta[(ob_full + b) * n_ri + (n_mo + x)];
      for (std::size_t i = 0; i < oa; ++i) {
        const std::size_t ifull = active_occ_a[i];
        for (std::size_t j = 0; j < ob; ++j) {
          const std::size_t jfull = active_occ_b[j];
          const double* bc_pair = bc_ab.data() + (i * ob + j) * va * vb;
          const auto f_raw_ri = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
              state.fit_by_occ_beta[jfull], state.raw_f12_by_occ_alpha[ifull],
              state.raw_f12_by_occ_beta[jfull], state.metric_f12, plan);
          const auto f_dr = dress_opp_spin_ri(n_ri, f_raw_ri, state.cross_overlap_ri, plan);
          std::vector<double> f_vc(va * n_cabs, 0.0), f_cv(n_cabs * vb, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t x = 0; x < n_cabs; ++x)
              f_vc[a * n_cabs + x] = f_dr[(oa_full + a) * n_ri + (n_mo + x)];
          for (std::size_t x = 0; x < n_cabs; ++x)
            for (std::size_t b = 0; b < vb; ++b)
              f_cv[x * vb + b] = f_dr[(n_mo + x) * n_ri + (ob_full + b)];
          std::vector<double> bf_vc(va * n_cabs, 0.0), bf_cv(n_cabs * vb, 0.0);
          // c_pair = f_vc * fb_vc^T + fa_vc * f_cv
          tensor::cpu_gemm('N', 'N', va, n_cabs, vb, bc_pair, fb_vc.data(), bf_vc.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', vb, n_cabs, va, bc_pair, f_vc.data(), bar_fb_vc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'T', va, n_cabs, vb, bc_pair, f_cv.data(), bar_fa_vc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('T', 'N', n_cabs, vb, va, fa_vc.data(), bc_pair, bf_cv.data(), 1.0, 0.0,
                           plan);
          std::vector<double> bar_f_dr(n_ri * n_ri, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t x = 0; x < n_cabs; ++x)
              bar_f_dr[(oa_full + a) * n_ri + (n_mo + x)] += bf_vc[a * n_cabs + x];
          for (std::size_t x = 0; x < n_cabs; ++x)
            for (std::size_t b = 0; b < vb; ++b)
              bar_f_dr[(n_mo + x) * n_ri + (ob_full + b)] += bf_cv[x * vb + b];
          const auto bar_f_raw = pullback_dress_opp_spin_ri(
              n_ri, bar_f_dr, f_raw_ri, state.cross_overlap_ri, cot.bar_cross_overlap, plan);
          pullback_robust_df_pair_matrix_uhf(
              n_aux, oa_full, ob_full, n_ri, ifull, jfull, n_ri, 0, n_ri, 0, bar_f_raw,
              state.fit_by_occ_alpha[ifull], state.fit_by_occ_beta[jfull],
              state.raw_f12_by_occ_alpha[ifull], state.raw_f12_by_occ_beta[jfull], state.metric_f12,
              cot.bar_fit_corr_alpha, cot.bar_fit_corr_beta, cot.bar_raw_f12_alpha,
              cot.bar_raw_f12_beta, cot.bar_metric_f12, plan);
        }
      }
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t x = 0; x < n_cabs; ++x)
          cot.bar_fock_alpha[(oa_full + a) * n_ri + (n_mo + x)] += bar_fa_vc[a * n_cabs + x];
      for (std::size_t b = 0; b < vb; ++b)
        for (std::size_t x = 0; x < n_cabs; ++x)
          cot.bar_fock_beta[(ob_full + b) * n_ri + (n_mo + x)] += bar_fb_vc[b * n_cabs + x];
    };

    // Helper: pull back bar_v_{aa,bb,ab} and bar_v_vo_{aa,bb,ab}, bar_v_ov_ab via AOT
    // cc_f12_v_tile_vjp (ZERO O(V^4)!).
    auto pullback_v_uhf = [&](const std::vector<double>& bv_aa, const std::vector<double>& bv_bb,
                              const std::vector<double>& bv_ab, const std::vector<double>& bv_vo_aa,
                              const std::vector<double>& bv_vo_bb,
                              const std::vector<double>& bv_vo_ab,
                              const std::vector<double>& bv_ov_ab,
                              MolecularF12UhfRiCotangents& cot) {
      if (!ccsd_f12_coupling) return;
      F12ProfileScope prof_uv_pb("uhf_v_block_pullback", cuda_device_id >= 0);
      auto pb_v_tile = [&](const std::vector<std::size_t>& left_idx,
                           const std::vector<std::size_t>& right_idx,
                           const std::vector<double>& gem_obs, const std::vector<double>& fit_l_obs,
                           const std::vector<double>& raw_r_obs,
                           const std::vector<double>& bar_v_block, std::vector<double>& bar_gem_obs,
                           std::vector<double>& bar_fg_block, std::vector<double>& bar_fit_l,
                           std::vector<double>& bar_raw_r) {
        const std::size_t nl = left_idx.size();
        const std::size_t nr = right_idx.size();
        bar_fg_block.assign(nl * nr, 0.0);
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
            std::vector<double> bar_vt(left * right, 0.0);
            for (std::size_t al = 0; al < left; ++al)
              for (std::size_t bl = 0; bl < right; ++bl)
                bar_vt[al * right + bl] = bar_v_block[(a0 + al) * nr + (b0 + bl)];
            vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
            vin.bar_v = bar_vt.data();
            vin.fit_left = fit_left.data();
            vin.geminal_obs = gem_obs.data();
            vin.raw_coulomb_right = raw_right.data();
            const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                n_mo, n_aux, left, right, vin, vtile_arena.data(), vtile_arena.size(),
                &dispatch_uccsd_gemm);
            total_work += vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo, n_aux, left, right);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t al = 0; al < left; ++al) {
                double* dst = bar_fit_l.data() + (p * n_mo + left_idx[a0 + al]) * n_mo;
                const double* src = vout.bar_fit_left + (p * left + al) * n_mo;
                for (std::size_t q = 0; q < n_mo; ++q) dst[q] += src[q];
              }
              for (std::size_t bl = 0; bl < right; ++bl) {
                double* dst = bar_raw_r.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo;
                const double* src = vout.bar_raw_coulomb_right + (p * right + bl) * n_mo;
                for (std::size_t q = 0; q < n_mo; ++q) dst[q] += src[q];
              }
            }
            for (std::size_t k = 0; k < n_mo * n_mo; ++k) bar_gem_obs[k] += vout.bar_geminal_obs[k];
            for (std::size_t al = 0; al < left; ++al)
              for (std::size_t bl = 0; bl < right; ++bl)
                bar_fg_block[(a0 + al) * nr + (b0 + bl)] +=
                    vout.bar_geminal_coulomb[al * right + bl];
          }
        }
      };

      auto pb_v_ss = [&](bool is_alpha, std::size_t o_full, const std::vector<std::size_t>& act_occ,
                         const std::vector<std::size_t>& vir_idx, std::size_t v,
                         const std::vector<double>& bv_ss, const std::vector<double>& bv_vo_ss) {
        const std::size_t o = act_occ.size();
        const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
        const auto& raw_f12 = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
        const auto& raw_fg = is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha
                                      : state.raw_f12_over_coulomb_by_occ_beta;
        const auto& fit_obs = is_alpha ? fit_obs_a : fit_obs_b;
        const auto& raw_obs = is_alpha ? raw_obs_a : raw_obs_b;
        auto& bfit_obs = is_alpha ? cot.bar_fit_coul_obs_alpha : cot.bar_fit_coul_obs_beta;
        auto& braw_obs = is_alpha ? cot.bar_raw_coul_obs_alpha : cot.bar_raw_coul_obs_beta;
        auto& bfit = is_alpha ? cot.bar_fit_corr_alpha : cot.bar_fit_corr_beta;
        auto& bf12 = is_alpha ? cot.bar_raw_f12_alpha : cot.bar_raw_f12_beta;
        auto& bfg = is_alpha ? cot.bar_raw_f12_over_r_alpha : cot.bar_raw_f12_over_r_beta;
#if GENERATIVEQC_HAS_CUDA
        auto cuda_v_ss_owner =
            (o >= 2) ? make_scoped_cuda_v(is_alpha ? b_mo_a : b_mo_b, is_alpha ? b_mo_a : b_mo_b)
                     : nullptr;
#endif
        for (std::size_t i = 0; i < o; ++i) {
          const std::size_t ifull = act_occ[i];
          for (std::size_t j = i + 1; j < o; ++j) {
            const std::size_t jfull = act_occ[j];
            const auto g_obs_raw = build_robust_df_pair_matrix_uhf(
                n_aux, n_ri, n_mo, 0, n_mo, 0, fit_occ[ifull], fit_occ[jfull], raw_f12[ifull],
                raw_f12[jfull], state.metric_f12, plan);
            std::vector<double> g_obs_as(n_mo * n_mo, 0.0);
            for (std::size_t p = 0; p < n_mo; ++p)
              for (std::size_t q = 0; q < n_mo; ++q)
                g_obs_as[p * n_mo + q] = 0.25 * (g_obs_raw[p * n_mo + q] - g_obs_raw[q * n_mo + p]);
            std::vector<double> bv_pair(v * v, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t b = 0; b < v; ++b)
                bv_pair[a * v + b] =
                    bv_ss[((i * o + j) * v + a) * v + b] - bv_ss[((j * o + i) * v + a) * v + b];
            std::vector<double> bv_vo_pair(v * o, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t k = 0; k < o; ++k)
                bv_vo_pair[a * o + k] = bv_vo_ss[((i * o + j) * v + a) * o + k] -
                                        bv_vo_ss[((j * o + i) * v + a) * o + k];

            std::vector<double> bar_g_as(n_mo * n_mo, 0.0);
            std::vector<double> bar_fg_raw(n_mo * n_mo, 0.0);
#if GENERATIVEQC_HAS_CUDA
            detail::ProjectedVBlockCudaEvaluator* cuda_v_ss = cuda_v_ss_owner.get();
            if (cuda_v_ss != nullptr) {
              auto& bar_b_ss = is_alpha ? cot.bar_b_mo_corr_alpha : cot.bar_b_mo_corr_beta;
              if (bar_b_ss.empty() && n_aux > 0 && n_mo > 0) {
                bar_b_ss.assign(n_aux * n_mo * n_mo, 0.0);
              }
              std::vector<double> bar_v_full(n_mo * n_mo, 0.0);
              for (std::size_t a = 0; a < v; ++a)
                for (std::size_t b = 0; b < v; ++b)
                  bar_v_full[vir_idx[a] * n_mo + vir_idx[b]] += bv_pair[a * v + b];
              for (std::size_t a = 0; a < v; ++a)
                for (std::size_t k = 0; k < o; ++k)
                  bar_v_full[vir_idx[a] * n_mo + act_occ[k]] += bv_vo_pair[a * o + k];
              std::vector<double> bar_fg_as(n_mo * n_mo, 0.0);
              cuda_v_ss->pullback_full(g_obs_as, bar_v_full, bar_g_as, bar_fg_as, bar_b_ss,
                                       bar_b_ss, total_work);
              for (std::size_t p = 0; p < n_mo; ++p)
                for (std::size_t q = 0; q < n_mo; ++q)
                  bar_fg_raw[p * n_mo + q] =
                      0.25 * (bar_fg_as[p * n_mo + q] - bar_fg_as[q * n_mo + p]);
            } else
#endif
            {
              if (bfit_obs.empty() && n_aux > 0 && n_mo > 0) {
                bfit_obs.assign(n_aux * n_mo * n_mo, 0.0);
              }
              if (braw_obs.empty() && n_aux > 0 && n_mo > 0) {
                braw_obs.assign(n_aux * n_mo * n_mo, 0.0);
              }
              std::vector<double> bar_fg_vv_as, bar_fg_vo_as;
              pb_v_tile(vir_idx, vir_idx, g_obs_as, fit_obs, raw_obs, bv_pair, bar_g_as,
                        bar_fg_vv_as, bfit_obs, braw_obs);
              pb_v_tile(vir_idx, act_occ, g_obs_as, fit_obs, raw_obs, bv_vo_pair, bar_g_as,
                        bar_fg_vo_as, bfit_obs, braw_obs);
              for (std::size_t a = 0; a < v; ++a)
                for (std::size_t b = 0; b < v; ++b) {
                  const double val = 0.25 * bar_fg_vv_as[a * v + b];
                  bar_fg_raw[(o_full + a) * n_mo + (o_full + b)] += val;
                  bar_fg_raw[(o_full + b) * n_mo + (o_full + a)] -= val;
                }
              for (std::size_t a = 0; a < v; ++a)
                for (std::size_t k = 0; k < o; ++k) {
                  const double val = 0.25 * bar_fg_vo_as[a * o + k];
                  bar_fg_raw[(o_full + a) * n_mo + act_occ[k]] += val;
                  bar_fg_raw[act_occ[k] * n_mo + (o_full + a)] -= val;
                }
            }
            std::vector<double> bar_g_raw(n_mo * n_mo, 0.0);
            for (std::size_t p = 0; p < n_mo; ++p)
              for (std::size_t q = 0; q < n_mo; ++q)
                bar_g_raw[p * n_mo + q] = 0.25 * (bar_g_as[p * n_mo + q] - bar_g_as[q * n_mo + p]);
            pullback_robust_df_pair_matrix_uhf(n_aux, o_full, o_full, n_ri, ifull, jfull, n_mo, 0,
                                               n_mo, 0, bar_g_raw, fit_occ[ifull], fit_occ[jfull],
                                               raw_f12[ifull], raw_f12[jfull], state.metric_f12,
                                               bfit, bfit, bf12, bf12, cot.bar_metric_f12, plan);
            pullback_robust_df_pair_matrix_uhf(n_aux, o_full, o_full, n_ri, ifull, jfull, n_mo, 0,
                                               n_mo, 0, bar_fg_raw, fit_occ[ifull], fit_occ[jfull],
                                               raw_fg[ifull], raw_fg[jfull],
                                               state.metric_f12_over_coulomb, bfit, bfit, bfg, bfg,
                                               cot.bar_metric_f12_over_r, plan);
          }
        }
#if GENERATIVEQC_HAS_CUDA
        if (cuda_v_ss_owner) {
          auto& bar_b_ss = is_alpha ? cot.bar_b_mo_corr_alpha : cot.bar_b_mo_corr_beta;
          if (bar_b_ss.empty() && n_aux > 0 && n_mo > 0) {
            bar_b_ss.assign(n_aux * n_mo * n_mo, 0.0);
          }
          cuda_v_ss_owner->flush_bar_b(bar_b_ss, bar_b_ss);
        }
#endif
      };
      pb_v_ss(true, oa_full, active_occ_a, vir_a_full, va, bv_aa, bv_vo_aa);
      pb_v_ss(false, ob_full, active_occ_b, vir_b_full, vb, bv_bb, bv_vo_bb);

      // Opposite-spin V_ab, V_vo_ab, V_ov_ab pullback through dress_opp_spin_ri!
#if GENERATIVEQC_HAS_CUDA
      auto cuda_v_ab = (oa >= 1 && ob >= 1) ? make_scoped_cuda_v(b_mo_a, b_mo_b) : nullptr;
#endif
      for (std::size_t i = 0; i < oa; ++i) {
        const std::size_t ifull = active_occ_a[i];
        for (std::size_t j = 0; j < ob; ++j) {
          const std::size_t jfull = active_occ_b[j];
          const auto f_raw_ri = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
              state.fit_by_occ_beta[jfull], state.raw_f12_by_occ_alpha[ifull],
              state.raw_f12_by_occ_beta[jfull], state.metric_f12, plan);
          const auto f_dr = dress_opp_spin_ri(n_ri, f_raw_ri, state.cross_overlap_ri, plan);
          const auto fg_raw_ri = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
              state.fit_by_occ_beta[jfull], state.raw_f12_over_coulomb_by_occ_alpha[ifull],
              state.raw_f12_over_coulomb_by_occ_beta[jfull], state.metric_f12_over_coulomb, plan);
          std::vector<double> gem_obs(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q) gem_obs[p * n_mo + q] = f_dr[p * n_ri + q];

          std::vector<double> bv_pair(
              bv_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j) * va * vb),
              bv_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j + 1) * va * vb));
          std::vector<double> bv_vo_pair(
              bv_vo_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j) * va * ob),
              bv_vo_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j + 1) * va * ob));
          std::vector<double> bv_ov_pair(
              bv_ov_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j) * oa * vb),
              bv_ov_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j + 1) * oa * vb));

          std::vector<double> bar_gem_obs(n_mo * n_mo, 0.0);
          std::vector<double> bar_f_dr(n_ri * n_ri, 0.0), bar_fg_dr(n_ri * n_ri, 0.0);
#if GENERATIVEQC_HAS_CUDA
          if (cuda_v_ab) {
            if (cot.bar_b_mo_corr_alpha.empty() && n_aux > 0 && n_mo > 0) {
              cot.bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
            }
            if (cot.bar_b_mo_corr_beta.empty() && n_aux > 0 && n_mo > 0) {
              cot.bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
            }
            std::vector<double> bar_v_full(n_mo * n_mo, 0.0);
            for (std::size_t a = 0; a < va; ++a)
              for (std::size_t b = 0; b < vb; ++b)
                bar_v_full[vir_a_full[a] * n_mo + vir_b_full[b]] += bv_pair[a * vb + b];
            for (std::size_t a = 0; a < va; ++a)
              for (std::size_t k = 0; k < ob; ++k)
                bar_v_full[vir_a_full[a] * n_mo + active_occ_b[k]] += bv_vo_pair[a * ob + k];
            for (std::size_t k = 0; k < oa; ++k)
              for (std::size_t b = 0; b < vb; ++b)
                bar_v_full[active_occ_a[k] * n_mo + vir_b_full[b]] += bv_ov_pair[k * vb + b];
            std::vector<double> bar_fg_full(n_mo * n_mo, 0.0);
            cuda_v_ab->pullback_full(gem_obs, bar_v_full, bar_gem_obs, bar_fg_full,
                                     cot.bar_b_mo_corr_alpha, cot.bar_b_mo_corr_beta, total_work);
            for (std::size_t p = 0; p < n_mo; ++p)
              for (std::size_t q = 0; q < n_mo; ++q) {
                bar_f_dr[p * n_ri + q] = bar_gem_obs[p * n_mo + q];
                bar_fg_dr[p * n_ri + q] += bar_fg_full[p * n_mo + q];
              }
          } else
#endif
          {
            if (cot.bar_fit_coul_obs_alpha.empty() && n_aux > 0 && n_mo > 0) {
              cot.bar_fit_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
            }
            if (cot.bar_raw_coul_obs_beta.empty() && n_aux > 0 && n_mo > 0) {
              cot.bar_raw_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
            }
            std::vector<double> bar_fg_vv, bar_fg_vo, bar_fg_ov;
            pb_v_tile(vir_a_full, vir_b_full, gem_obs, fit_obs_a, raw_obs_b, bv_pair, bar_gem_obs,
                      bar_fg_vv, cot.bar_fit_coul_obs_alpha, cot.bar_raw_coul_obs_beta);
            pb_v_tile(vir_a_full, active_occ_b, gem_obs, fit_obs_a, raw_obs_b, bv_vo_pair,
                      bar_gem_obs, bar_fg_vo, cot.bar_fit_coul_obs_alpha,
                      cot.bar_raw_coul_obs_beta);
            pb_v_tile(active_occ_a, vir_b_full, gem_obs, fit_obs_a, raw_obs_b, bv_ov_pair,
                      bar_gem_obs, bar_fg_ov, cot.bar_fit_coul_obs_alpha,
                      cot.bar_raw_coul_obs_beta);
            for (std::size_t p = 0; p < n_mo; ++p)
              for (std::size_t q = 0; q < n_mo; ++q)
                bar_f_dr[p * n_ri + q] = bar_gem_obs[p * n_mo + q];
            for (std::size_t a = 0; a < va; ++a)
              for (std::size_t b = 0; b < vb; ++b)
                bar_fg_dr[(oa_full + a) * n_ri + (ob_full + b)] += bar_fg_vv[a * vb + b];
            for (std::size_t a = 0; a < va; ++a)
              for (std::size_t k = 0; k < ob; ++k)
                bar_fg_dr[(oa_full + a) * n_ri + active_occ_b[k]] += bar_fg_vo[a * ob + k];
            for (std::size_t k = 0; k < oa; ++k)
              for (std::size_t b = 0; b < vb; ++b)
                bar_fg_dr[active_occ_a[k] * n_ri + (ob_full + b)] += bar_fg_ov[k * vb + b];
          }
          const auto bar_f_raw = pullback_dress_opp_spin_ri(
              n_ri, bar_f_dr, f_raw_ri, state.cross_overlap_ri, cot.bar_cross_overlap, plan);
          const auto bar_fg_raw = pullback_dress_opp_spin_ri(
              n_ri, bar_fg_dr, fg_raw_ri, state.cross_overlap_ri, cot.bar_cross_overlap, plan);
          pullback_robust_df_pair_matrix_uhf(
              n_aux, oa_full, ob_full, n_ri, ifull, jfull, n_ri, 0, n_ri, 0, bar_f_raw,
              state.fit_by_occ_alpha[ifull], state.fit_by_occ_beta[jfull],
              state.raw_f12_by_occ_alpha[ifull], state.raw_f12_by_occ_beta[jfull], state.metric_f12,
              cot.bar_fit_corr_alpha, cot.bar_fit_corr_beta, cot.bar_raw_f12_alpha,
              cot.bar_raw_f12_beta, cot.bar_metric_f12, plan);
          pullback_robust_df_pair_matrix_uhf(
              n_aux, oa_full, ob_full, n_ri, ifull, jfull, n_ri, 0, n_ri, 0, bar_fg_raw,
              state.fit_by_occ_alpha[ifull], state.fit_by_occ_beta[jfull],
              state.raw_f12_over_coulomb_by_occ_alpha[ifull],
              state.raw_f12_over_coulomb_by_occ_beta[jfull], state.metric_f12_over_coulomb,
              cot.bar_fit_corr_alpha, cot.bar_fit_corr_beta, cot.bar_raw_f12_over_r_alpha,
              cot.bar_raw_f12_over_r_beta, cot.bar_metric_f12_over_r, plan);
        }
      }
#if GENERATIVEQC_HAS_CUDA
      if (cuda_v_ab) {
        if (cot.bar_b_mo_corr_alpha.empty() && n_aux > 0 && n_mo > 0) {
          cot.bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
        }
        if (cot.bar_b_mo_corr_beta.empty() && n_aux > 0 && n_mo > 0) {
          cot.bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
        }
        cuda_v_ab->flush_bar_b(cot.bar_b_mo_corr_alpha, cot.bar_b_mo_corr_beta);
      }
#endif
    };

    const bool need_delta_cc_forces = !options.skip_delta_ccsd_force_pullback;

    // 10a-10c. Solve Lambda equation(s) and pull back to exact Cartesian forces (-dE/dR).
    const std::size_t ncoord = session.ncoord();
    if (options.fused_force_weights.has_value()) {
      const auto& fw = *options.fused_force_weights;
      // Reuse delta_cc_cot in-place and release source cotangents immediately so fused mode never
      // allocates an extra OBS-DF/RI cotangent copy beyond the unfused peak.
      if (need_delta_cc_forces && fw.w_delta_cc != 0.0) {
        pullback_uccsd_integrals(g, bg_delta_cc, n_ri, *delta_cc_cot, plan);
      }
      MolecularF12UhfRiCotangents fused_cot = std::move(*delta_cc_cot);
      delta_cc_cot.reset();
      scale_uhf_ri_cotangents(fused_cot, need_delta_cc_forces ? fw.w_delta_cc : 0.0);

      if (options.enable_f12 && need_mp2_cabs_forces) {
        if (fw.w_cabs != 0.0) {
          for (std::size_t k = 0; k < bar_fock_cabs_a.size(); ++k) {
            fused_cot.bar_fock_alpha[k] += fw.w_cabs * bar_fock_cabs_a[k];
          }
          for (std::size_t k = 0; k < bar_fock_cabs_b.size(); ++k) {
            fused_cot.bar_fock_beta[k] += fw.w_cabs * bar_fock_cabs_b[k];
          }
        }
        if (mp2_cot_prefolded) {
          axpy_uhf_ri_cotangents(fused_cot, 1.0, *mp2_f12_cot);
        } else if (fw.w_mp2_f12 != 0.0) {
          axpy_uhf_ri_cotangents(fused_cot, fw.w_mp2_f12, *mp2_f12_cot);
        }
      } else if (mp2_cot_prefolded && mp2_f12_cot.has_value()) {
        axpy_uhf_ri_cotangents(fused_cot, 1.0, *mp2_f12_cot);
      }
      mp2_f12_cot.reset();
      if (!mp2_cot_prefolded && need_mp2_cabs_forces && fw.w_mp2_ord != 0.0) {
        axpy_uhf_ri_cotangents(fused_cot, fw.w_mp2_ord, *mp2_ord_cot);
      }
      mp2_ord_cot.reset();
      const bool has_triples_cot = triples_cot.has_value();
      if (has_triples_cot && fw.w_triples != 0.0) {
        axpy_uhf_ri_cotangents(fused_cot, fw.w_triples, *triples_cot);
      }
      triples_cot.reset();

      const bool active_cc_lam = need_delta_cc_forces && (fw.w_delta_cc != 0.0);
      const bool active_t_lam = has_triples_cot && (fw.w_triples != 0.0);
      if ((active_cc_lam || active_t_lam) && pack_dim > 0) {
        std::vector<double> rhs_fused(pack_dim, 0.0);
        if (active_cc_lam) {
          std::vector<double> rhs_cc(pack_dim, 0.0);
          pack_grad(grad_t1a, grad_t1b, grad_t2aa, grad_t2ab, grad_t2bb, rhs_cc, -fw.w_delta_cc);
          for (std::size_t k = 0; k < pack_dim; ++k) rhs_fused[k] += rhs_cc[k];
        }
        if (active_t_lam) {
          std::vector<double> rhs_t(pack_dim, 0.0);
          pack_grad(grad_t1a_t, grad_t1b_t, grad_t2aa_t, grad_t2ab_t, grad_t2bb_t, rhs_t,
                    -fw.w_triples);
          for (std::size_t k = 0; k < pack_dim; ++k) rhs_fused[k] += rhs_t[k];
        }
        const auto lam_res = solve_uhf_lambda(rhs_fused);
        if (!lam_res.converged) {
          throw std::runtime_error(
              std::string("open-shell fused UCCSD-F12b/(T) Lambda solver did not converge: ") +
              lam_res.status_detail);
        }
        std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
        unpack_lambda(lam_res.solution, l1a, l1b, l2aa, l2ab, l2bb);
        std::vector<double> d1a, d1b, d2aa, d2ab, d2bb;
        UccsdIntegralCotangents bg_fused_lam(g);
        eval_uccsd_vjp(t1a, t1b, t2aa, t2ab, t2bb, 0.0, l1a, l1b, l2aa, l2ab, l2bb, aux_tile, d1a,
                       d1b, d2aa, d2ab, d2bb, &bg_fused_lam,
                       /*packed_lambda=*/false, /*parameters_only=*/true);
        pullback_uccsd_integrals(g, bg_fused_lam, n_ri, fused_cot, plan);
        if (ccsd_f12_coupling) {
          auto scale_or_zero = [&](std::vector<double>& v, double s) {
            for (double& x : v) x *= s;
          };
          const double s_cc = active_cc_lam ? fw.w_delta_cc : 0.0;
          scale_or_zero(bar_c_aa_cc, s_cc);
          scale_or_zero(bar_c_bb_cc, s_cc);
          scale_or_zero(bar_c_ab_cc, s_cc);
          scale_or_zero(bar_v_aa_cc, s_cc);
          scale_or_zero(bar_v_bb_cc, s_cc);
          scale_or_zero(bar_v_ab_cc, s_cc);
          scale_or_zero(bar_v_vo_aa_cc, s_cc);
          scale_or_zero(bar_v_vo_bb_cc, s_cc);
          scale_or_zero(bar_v_vo_ab_cc, s_cc);
          scale_or_zero(bar_v_ov_ab_cc, s_cc);
          apply_f12_res_vjp(l1a, l1b, l2aa, l2ab, l2bb, nullptr, nullptr, &bar_c_aa_cc,
                            &bar_c_bb_cc, &bar_c_ab_cc, &bar_v_aa_cc, &bar_v_bb_cc, &bar_v_ab_cc,
                            &bar_v_vo_aa_cc, &bar_v_vo_bb_cc, &bar_v_vo_ab_cc, &bar_v_ov_ab_cc);
#if GENERATIVEQC_HAS_CUDA
          cuda_engine.reset();
          cuda_f12_coup.reset();
#endif
          pullback_c_uhf(bar_c_aa_cc, bar_c_bb_cc, bar_c_ab_cc, fused_cot);
          pullback_v_uhf(bar_v_aa_cc, bar_v_bb_cc, bar_v_ab_cc, bar_v_vo_aa_cc, bar_v_vo_bb_cc,
                         bar_v_vo_ab_cc, bar_v_ov_ab_cc, fused_cot);
        }
      } else if (active_cc_lam && ccsd_f12_coupling) {
        for (double& x : bar_c_aa_cc) x *= fw.w_delta_cc;
        for (double& x : bar_c_bb_cc) x *= fw.w_delta_cc;
        for (double& x : bar_c_ab_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_aa_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_bb_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_ab_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_vo_aa_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_vo_bb_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_vo_ab_cc) x *= fw.w_delta_cc;
        for (double& x : bar_v_ov_ab_cc) x *= fw.w_delta_cc;
        pullback_c_uhf(bar_c_aa_cc, bar_c_bb_cc, bar_c_ab_cc, fused_cot);
        pullback_v_uhf(bar_v_aa_cc, bar_v_bb_cc, bar_v_ab_cc, bar_v_vo_aa_cc, bar_v_vo_bb_cc,
                       bar_v_vo_ab_cc, bar_v_ov_ab_cc, fused_cot);
      }

      if (fw.w_hf != 0.0) {
        res.hf_forces = session.hf_forces();
      } else {
        res.hf_forces.assign(ncoord, 0.0);
      }
      const auto fused_corr_forces = is_zero_uhf_ri_cotangents(fused_cot)
                                         ? std::vector<double>(ncoord, 0.0)
                                         : session.pullback_subspace_forces(fused_cot, total_work);
      res.cabs_singles_forces.assign(ncoord, 0.0);
      res.mp2_f12_correction_forces.assign(ncoord, 0.0);
      res.mp2_ordinary_forces.assign(ncoord, 0.0);
      res.delta_ccsd_f12b_forces.assign(ncoord, 0.0);
      res.triples_forces.assign(ncoord, 0.0);
      res.total_forces.assign(ncoord, 0.0);
      for (std::size_t c = 0; c < ncoord; ++c) {
        res.total_forces[c] = fw.w_hf * res.hf_forces[c] + fused_corr_forces[c];
      }
    } else {
      // 10a. Solve delta_ccsd_f12b Lambda-equations: A^T lambda_cc = -grad_t_cc.
      if (need_delta_cc_forces) {
        if (pack_dim > 0) {
          std::vector<double> rhs_cc(pack_dim, 0.0);
          pack_grad(grad_t1a, grad_t1b, grad_t2aa, grad_t2ab, grad_t2bb, rhs_cc, -1.0);
          const auto lam_cc_res = solve_uhf_lambda(rhs_cc);
          if (!lam_cc_res.converged) {
            throw std::runtime_error(
                std::string("open-shell UCCSD-F12b Lambda solver did not converge: ") +
                lam_cc_res.status_detail);
          }
          std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
          unpack_lambda(lam_cc_res.solution, l1a, l1b, l2aa, l2ab, l2bb);
          std::vector<double> d1a, d1b, d2aa, d2ab, d2bb;
          eval_uccsd_vjp(t1a, t1b, t2aa, t2ab, t2bb, 0.0, l1a, l1b, l2aa, l2ab, l2bb, aux_tile, d1a,
                         d1b, d2aa, d2ab, d2bb, &bg_delta_cc,
                         /*packed_lambda=*/false, /*parameters_only=*/true);
          apply_f12_res_vjp(l1a, l1b, l2aa, l2ab, l2bb, nullptr, nullptr, &bar_c_aa_cc,
                            &bar_c_bb_cc, &bar_c_ab_cc, &bar_v_aa_cc, &bar_v_bb_cc, &bar_v_ab_cc,
                            &bar_v_vo_aa_cc, &bar_v_vo_bb_cc, &bar_v_vo_ab_cc, &bar_v_ov_ab_cc);
        }
        pullback_uccsd_integrals(g, bg_delta_cc, n_ri, *delta_cc_cot, plan);
        if (ccsd_f12_coupling) {
          pullback_c_uhf(bar_c_aa_cc, bar_c_bb_cc, bar_c_ab_cc, *delta_cc_cot);
          pullback_v_uhf(bar_v_aa_cc, bar_v_bb_cc, bar_v_ab_cc, bar_v_vo_aa_cc, bar_v_vo_bb_cc,
                         bar_v_vo_ab_cc, bar_v_ov_ab_cc, *delta_cc_cot);
        }
      }

      // 10b. Solve (T)/(T+) Lambda-equations if triples requested.
      if (triples_cot.has_value() && pack_dim > 0) {
        std::vector<double> rhs_t(pack_dim, 0.0);
        pack_grad(grad_t1a_t, grad_t1b_t, grad_t2aa_t, grad_t2ab_t, grad_t2bb_t, rhs_t, -1.0);
        const auto lam_t_res = solve_uhf_lambda(rhs_t);
        if (!lam_t_res.converged) {
          throw std::runtime_error(
              std::string("open-shell UHF (T)/(T+) Lambda solver did not converge: ") +
              lam_t_res.status_detail);
        }
        std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
        unpack_lambda(lam_t_res.solution, l1a, l1b, l2aa, l2ab, l2bb);
        std::vector<double> d1a, d1b, d2aa, d2ab, d2bb;
        UccsdIntegralCotangents bg_t_lam(g);
        eval_uccsd_vjp(t1a, t1b, t2aa, t2ab, t2bb, 0.0, l1a, l1b, l2aa, l2ab, l2bb, aux_tile, d1a,
                       d1b, d2aa, d2ab, d2bb, &bg_t_lam,
                       /*packed_lambda=*/false, /*parameters_only=*/true);
        pullback_uccsd_integrals(g, bg_t_lam, n_ri, *triples_cot, plan);
        if (ccsd_f12_coupling) {
          std::vector<double> bc_aa_t(s_t2aa, 0.0), bc_bb_t(s_t2bb, 0.0), bc_ab_t(s_t2ab, 0.0);
          std::vector<double> bv_aa_t(s_t2aa, 0.0), bv_bb_t(s_t2bb, 0.0), bv_ab_t(s_t2ab, 0.0);
          std::vector<double> bv_vo_aa_t(oa * oa * va * oa, 0.0);
          std::vector<double> bv_vo_bb_t(ob * ob * vb * ob, 0.0);
          std::vector<double> bv_vo_ab_t(oa * ob * va * ob, 0.0);
          std::vector<double> bv_ov_ab_t(oa * ob * oa * vb, 0.0);
          apply_f12_res_vjp(l1a, l1b, l2aa, l2ab, l2bb, nullptr, nullptr, &bc_aa_t, &bc_bb_t,
                            &bc_ab_t, &bv_aa_t, &bv_bb_t, &bv_ab_t, &bv_vo_aa_t, &bv_vo_bb_t,
                            &bv_vo_ab_t, &bv_ov_ab_t);
          pullback_c_uhf(bc_aa_t, bc_bb_t, bc_ab_t, *triples_cot);
          pullback_v_uhf(bv_aa_t, bv_bb_t, bv_ab_t, bv_vo_aa_t, bv_vo_bb_t, bv_vo_ab_t, bv_ov_ab_t,
                         *triples_cot);
        }
      }

      // 10c. Pull back each requested component to exact Cartesian forces (-dE/dR).
      res.hf_forces = session.hf_forces();
      if (options.enable_f12 && need_mp2_cabs_forces) {
        MolecularF12UhfRiCotangents cabs_cot(oa_full, ob_full, n_ri, n_aux);
        cabs_cot.bar_fock_alpha = bar_fock_cabs_a;
        cabs_cot.bar_fock_beta = bar_fock_cabs_b;
        res.cabs_singles_forces = session.pullback_subspace_forces(cabs_cot, total_work);
        res.mp2_f12_correction_forces = session.pullback_subspace_forces(*mp2_f12_cot, total_work);
      } else {
        res.cabs_singles_forces.assign(ncoord, 0.0);
        res.mp2_f12_correction_forces.assign(ncoord, 0.0);
      }
      if (need_mp2_cabs_forces) {
        res.mp2_ordinary_forces = session.pullback_subspace_forces(*mp2_ord_cot, total_work);
      } else {
        res.mp2_ordinary_forces.assign(ncoord, 0.0);
      }
      if (need_delta_cc_forces) {
        res.delta_ccsd_f12b_forces = session.pullback_subspace_forces(*delta_cc_cot, total_work);
      } else {
        res.delta_ccsd_f12b_forces.assign(ncoord, 0.0);
      }
      if (triples_cot.has_value()) {
        res.triples_forces = session.pullback_subspace_forces(*triples_cot, total_work);
      } else {
        res.triples_forces.assign(ncoord, 0.0);
      }
      res.total_forces.assign(ncoord, 0.0);
      for (std::size_t c = 0; c < ncoord; ++c) {
        res.total_forces[c] = res.hf_forces[c] + res.cabs_singles_forces[c] +
                              res.mp2_ordinary_forces[c] + res.mp2_f12_correction_forces[c] +
                              res.delta_ccsd_f12b_forces[c] + res.triples_forces[c];
      }
    }
  }

  res.contraction_work = total_work;
#if GENERATIVEQC_HAS_CUDA
  if (used_cuda_engine) {
    const auto energy_be =
        used_host_f12_energy_contractions ? core::kHybridCudaBackend : core::kCudaBackend;
    if (compute_forces) {
      res.execution_backends = F12ExecutionBackends{
          core::kHybridCudaBackend, energy_be, core::kHybridCudaBackend, core::kHybridCudaBackend};
    } else if (used_host_f12_energy_contractions) {
      res.execution_backends =
          F12ExecutionBackends{core::kHybridCudaBackend, core::kHybridCudaBackend,
                               core::kCudaBackend, core::kCpuReferenceBackend};
    } else {
      res.execution_backends = F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend,
                                                    core::kCudaBackend, core::kCpuReferenceBackend};
    }
  }
#endif
  return res;
}

}  // namespace detail
}  // namespace generativeqc::f12
