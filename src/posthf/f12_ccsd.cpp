#include "posthf/f12_ccsd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_ccsd_pair_cpu.hpp"
#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_mp2_molecular_pair_cpu.hpp"
#include "f12/generated_f12_rhf_triples_cpu.hpp"
#include "f12/generated_f12_robust_df_pair_cpu.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/f12_ccsd_rhf_core_internal.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_pair_metric.hpp"
#include "posthf/f12_pair_parallel.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/f12_trial_amplitudes.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"
#include "runtime/f12_profile.hpp"
#include "tensor/cpu_gemm_compensated.hpp"

namespace generativeqc::f12 {

namespace detail {
// Implemented in src/posthf/f12_ccsd_uhf.cpp (#3530, #3602 §4).
[[nodiscard]] MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options,
    int cuda_device_id = -1);
}  // namespace detail

namespace {

thread_local const tensor::CpuLinalgPlan* g_ccsd_linalg_plan = nullptr;
thread_local bool g_ccsd_use_compensated_pair_gemm = false;
#if GENERATIVEQC_HAS_CUDA
thread_local detail::RobustDfPairCudaEvaluator* g_ccsd_cuda_rdf = nullptr;
thread_local int g_ccsd_cuda_device = -1;
#endif

class ScopedCcsdLinalgPlan {
 public:
  explicit ScopedCcsdLinalgPlan(const tensor::CpuLinalgPlan& plan,
                                bool use_compensated_pair_gemm = false
#if GENERATIVEQC_HAS_CUDA
                                ,
                                detail::RobustDfPairCudaEvaluator* cuda_rdf = nullptr,
                                int cuda_device = -1
#endif
                                ) noexcept
      : previous_(g_ccsd_linalg_plan),
        previous_compensated_(g_ccsd_use_compensated_pair_gemm)
#if GENERATIVEQC_HAS_CUDA
        ,
        previous_cuda_rdf_(g_ccsd_cuda_rdf),
        previous_cuda_device_(g_ccsd_cuda_device)
#endif
  {
    g_ccsd_linalg_plan = &plan;
    g_ccsd_use_compensated_pair_gemm = use_compensated_pair_gemm;
#if GENERATIVEQC_HAS_CUDA
    g_ccsd_cuda_rdf = cuda_rdf;
    g_ccsd_cuda_device = cuda_device;
#endif
  }
  ~ScopedCcsdLinalgPlan() noexcept {
    g_ccsd_linalg_plan = previous_;
    g_ccsd_use_compensated_pair_gemm = previous_compensated_;
#if GENERATIVEQC_HAS_CUDA
    g_ccsd_cuda_rdf = previous_cuda_rdf_;
    g_ccsd_cuda_device = previous_cuda_device_;
#endif
  }
  ScopedCcsdLinalgPlan(const ScopedCcsdLinalgPlan&) = delete;
  ScopedCcsdLinalgPlan& operator=(const ScopedCcsdLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
#if GENERATIVEQC_HAS_CUDA
  detail::RobustDfPairCudaEvaluator* previous_cuda_rdf_;
  int previous_cuda_device_;
#endif
};

void dispatch_ccsd_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                        double alpha, const double* a, std::size_t lda, const double* b,
                        std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_ccsd_linalg_plan != nullptr ? *g_ccsd_linalg_plan : default_plan;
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

// Compensated GEMM for robust-DF F12 pair / extended-Fock contractions under
// ill-conditioned inverse-Cholesky RI metrics (cond(J) ~ 1e10), leaving O(N^6)
// CCSD contractions on the standard fast BLAS path.
void dispatch_ccsd_pair_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                             std::size_t k, double alpha, const double* a, std::size_t lda,
                             const double* b, std::size_t ldb, double beta, double* c,
                             std::size_t ldc) {
  if (!g_ccsd_use_compensated_pair_gemm) {
    dispatch_ccsd_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#if GENERATIVEQC_HAS_CUDA
  if (g_ccsd_cuda_device >= 0 && m * n >= 1024 && m * n * k >= 8192) {
    detail::PairMetricProducts::apply(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c,
                                      ldc, [&] {
                                        dd_gemm_cuda(g_ccsd_cuda_device, trans_a, trans_b, m, n, k,
                                                     alpha, a, lda, b, ldb, beta, c, ldc);
                                      });
    return;
  }
#endif
  tensor::cpu_gemm_compensated(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

bool solve_linear_system(std::vector<double> a, std::vector<double>& b, std::size_t n) {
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
      for (std::size_t j = col; j < n; ++j) {
        std::swap(a[col * n + j], a[pivot * n + j]);
      }
      std::swap(b[col], b[pivot]);
    }
    const double diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a[row * n + col] / diag;
      a[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) {
        a[row * n + j] -= factor * a[col * n + j];
      }
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = b[row];
    for (std::size_t j = row + 1; j < n; ++j) {
      sum -= a[row * n + j] * b[j];
    }
    b[row] = sum / a[row * n + row];
    if (!std::isfinite(b[row])) {
      return false;
    }
  }
  return true;
}

// Evaluate Dunlap robust DF two-electron integral matrix M[p, q] = <p q | op | i j>
// via compiler-emitted TensorIR AOT kernel (`generated_f12_robust_df_pair_cpu.hpp`).
std::vector<double> build_robust_df_pair_matrix(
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
  if (g_ccsd_cuda_rdf != nullptr) {
    return g_ccsd_cuda_rdf->eval(n_aux, n_rows, n_cols, fit_i_sub, fit_j_sub, raw_i_sub, raw_j_sub,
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
                                                          arena.size(), &dispatch_ccsd_pair_gemm);
  return std::vector<double>(out.matrix, out.matrix + n_rows * n_cols);
}

// Exact compiler-derived reverse-mode VJP of build_robust_df_pair_matrix: accumulates cotangents
// into bar_fit_corr [n_aux, n_occ, n_ri], bar_raw_op [n_aux, n_occ, n_ri], and bar_metric [n_aux,
// n_aux].
void pullback_robust_df_pair_matrix(
    std::size_t n_aux, std::size_t n_occ, std::size_t n_ri, std::size_t i_occ, std::size_t j_occ,
    std::size_t n_rows, std::size_t row_off, std::size_t n_cols, std::size_t col_off,
    const std::vector<double>& bar_m, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_op_i,
    const std::vector<double>& raw_op_j, const std::vector<double>& metric_op,
    std::vector<double>& bar_fit_corr, std::vector<double>& bar_raw_op,
    std::vector<double>& bar_metric_op, const tensor::CpuLinalgPlan& plan) {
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
  if (g_ccsd_cuda_rdf != nullptr) {
    std::vector<double> bfi, bri, bfj, brj, bm;
    g_ccsd_cuda_rdf->pullback(n_aux, n_rows, n_cols, bar_m, fit_i_sub, fit_j_sub, raw_i_sub,
                              raw_j_sub, metric_op, bfi, bri, bfj, brj, bm);
    for (std::size_t k = 0; k < n_aux * n_aux; ++k) bar_metric_op[k] += bm[k];
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst_fi = bar_fit_corr.data() + (a * n_occ + i_occ) * n_ri + row_off;
      double* dst_ri = bar_raw_op.data() + (a * n_occ + i_occ) * n_ri + row_off;
      for (std::size_t r = 0; r < n_rows; ++r) {
        dst_fi[r] += bfi[a * n_rows + r];
        dst_ri[r] += bri[a * n_rows + r];
      }
      double* dst_fj = bar_fit_corr.data() + (a * n_occ + j_occ) * n_ri + col_off;
      double* dst_rj = bar_raw_op.data() + (a * n_occ + j_occ) * n_ri + col_off;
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
                                                       arena.size(), &dispatch_ccsd_pair_gemm);
  for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
    bar_metric_op[k] += out.bar_metric[k];
  }
  for (std::size_t a = 0; a < n_aux; ++a) {
    double* dst_fi = bar_fit_corr.data() + (a * n_occ + i_occ) * n_ri + row_off;
    double* dst_ri = bar_raw_op.data() + (a * n_occ + i_occ) * n_ri + row_off;
    for (std::size_t r = 0; r < n_rows; ++r) {
      dst_fi[r] += out.bar_fit_left[a * n_rows + r];
      dst_ri[r] += out.bar_raw_left[a * n_rows + r];
    }
    double* dst_fj = bar_fit_corr.data() + (a * n_occ + j_occ) * n_ri + col_off;
    double* dst_rj = bar_raw_op.data() + (a * n_occ + j_occ) * n_ri + col_off;
    for (std::size_t c = 0; c < n_cols; ++c) {
      dst_fj[c] += out.bar_fit_right[a * n_cols + c];
      dst_rj[c] += out.bar_raw_right[a * n_cols + c];
    }
  }
}

// Retained active-MO DF-RCCSD integrals (chemists' notation, ZERO O(V^4) and ZERO O(O V^3)):
// ovvv and vvvv are never formed; their exact contributions stream over auxiliary slices via
// compiler-emitted `generated_f12_df_rccsd_core_cpu.hpp` (`df_rccsd_virtual_{primal,amplitude_vjp,
// factor_vjp}_cpu`).
struct RccsdDfIntegrals {
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  std::vector<double> foo;   // [o, o]
  std::vector<double> fov;   // [o, v]
  std::vector<double> fvv;   // [v, v]
  std::vector<double> b_oo;  // [n_aux, o, o]
  std::vector<double> b_ov;  // [n_aux, o, v]
  std::vector<double> b_vv;  // [n_aux, v, v]
  std::vector<double> ovov;  // [o, v, o, v] = (ia|jb)
  std::vector<double> ovvo;  // [o, v, v, o] = (ia|bj)
  std::vector<double> oovv;  // [o, o, v, v] = (ij|ab)
  std::vector<double> ovoo;  // [o, v, o, o] = (ia|jk)
  std::vector<double> oooo;  // [o, o, o, o] = (ij|kl)
};

RccsdDfIntegrals build_rccsd_df_integrals(const std::vector<std::size_t>& active_occ,
                                          std::size_t n_occ_full, std::size_t n_vir,
                                          std::size_t n_aux, std::size_t n_ri,
                                          const std::vector<double>& fock_ri,
                                          const std::vector<double>& b_mo,
                                          const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_occ = active_occ.size();
  const std::size_t n_mo_full = n_occ_full + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  RccsdDfIntegrals g;
  g.n_occ = n_occ;
  g.n_vir = n_vir;
  g.n_aux = n_aux;
  g.foo.assign(oo, 0.0);
  g.fov.assign(ov, 0.0);
  g.fvv.assign(vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    const std::size_t i_f = active_occ[i];
    for (std::size_t j = 0; j < n_occ; ++j) {
      g.foo[i * n_occ + j] = fock_ri[i_f * n_ri + active_occ[j]];
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      g.fov[i * n_vir + a] = fock_ri[i_f * n_ri + (n_occ_full + a)];
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      g.fvv[a * n_vir + b] = fock_ri[(n_occ_full + a) * n_ri + (n_occ_full + b)];
    }
  }

  g.b_oo.assign(n_aux * oo, 0.0);
  g.b_ov.assign(n_aux * ov, 0.0);
  g.b_vv.assign(n_aux * vv, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_mo.data() + p * n_mo_full * n_mo_full;
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t i_f = active_occ[i];
      for (std::size_t j = 0; j < n_occ; ++j) {
        g.b_oo[(p * n_occ + i) * n_occ + j] = bp[i_f * n_mo_full + active_occ[j]];
      }
      std::copy_n(bp + i_f * n_mo_full + n_occ_full, n_vir,
                  g.b_ov.data() + (p * n_occ + i) * n_vir);
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      std::copy_n(bp + (n_occ_full + a) * n_mo_full + n_occ_full, n_vir,
                  g.b_vv.data() + (p * n_vir + a) * n_vir);
    }
  }

  g.ovov.assign(ov * ov, 0.0);
  g.ovvo.assign(ov * ov, 0.0);
  g.oovv.assign(oo * vv, 0.0);
  g.ovoo.assign(ov * oo, 0.0);
  g.oooo.assign(oo * oo, 0.0);
  if (n_aux > 0) {
    tensor::cpu_gemm('T', 'N', ov, ov, n_aux, g.b_ov.data(), g.b_ov.data(), g.ovov.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_occ; ++i)
      for (std::size_t a = 0; a < n_vir; ++a)
        for (std::size_t b = 0; b < n_vir; ++b)
          for (std::size_t j = 0; j < n_occ; ++j)
            g.ovvo[((i * n_vir + a) * n_vir + b) * n_occ + j] =
                g.ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
    tensor::cpu_gemm('T', 'N', oo, vv, n_aux, g.b_oo.data(), g.b_vv.data(), g.oovv.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', ov, oo, n_aux, g.b_ov.data(), g.b_oo.data(), g.ovoo.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, oo, n_aux, g.b_oo.data(), g.b_oo.data(), g.oooo.data(), 1.0, 0.0,
                     plan);
  }
  return g;
}

// Evaluate closed-shell DF-RCCSD conventional correlation energy and residuals via compiler-owned
// BLAS-backed AOT kernels (`df_rccsd_core_primal` + `df_rccsd_virtual_primal`, ZERO hand-written
// loops and ZERO scalar virtual-ladder loops!).
detail::DfRccsdCoreView make_rccsd_core_view(const RccsdDfIntegrals& g) noexcept {
  return detail::DfRccsdCoreView{
      g.n_occ,       g.n_vir,       g.n_aux,       g.foo.data(),  g.fov.data(),
      g.fvv.data(),  g.oooo.data(), g.oovv.data(), g.ovoo.data(), g.ovov.data(),
      g.ovvo.data(), g.b_oo.data(), g.b_ov.data(), g.b_vv.data(),
  };
}

void eval_rccsd_residuals_aot(const RccsdDfIntegrals& g, const std::vector<double>& t1,
                              const std::vector<double>& t2, std::size_t /*aux_tile*/,
                              double& e_conv_out, std::vector<double>& r1_out,
                              std::vector<double>& r2_out, std::size_t& work_acc) {
  std::vector<double> virt_arena, core_arena;
  detail::eval_df_rccsd_core_primal_cpu(make_rccsd_core_view(g), t1.data(), t2.data(), e_conv_out,
                                        r1_out, r2_out, virt_arena, core_arena, &dispatch_ccsd_gemm,
                                        work_acc);
}

// Exact compiler-derived reverse-mode VJP of DF-RCCSD energy and residuals wrt amplitudes and
// optionally RI Fock + correlation DF factors (`cot_out != nullptr`).
void rccsd_residual_vjp_aot(const RccsdDfIntegrals& g, const std::vector<double>& t1,
                            const std::vector<double>& t2, double bar_energy,
                            std::span<const double> bar_r1, std::span<const double> bar_r2,
                            std::span<double> bar_t1_out, std::span<double> bar_t2_out,
                            MolecularF12RiCotangents* cot_out,
                            const std::vector<std::size_t>& active_occ, std::size_t n_occ_full,
                            std::size_t n_mo_full, std::size_t n_ri,
                            const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t o = g.n_occ, v = g.n_vir, n_aux = g.n_aux;
  const std::size_t ov = o * v;
  const std::size_t oovv_sz = ov * ov;
  const auto view = make_rccsd_core_view(g);

  const bool want_amp_grad = !bar_t1_out.empty() || !bar_t2_out.empty();
  if (want_amp_grad && (bar_t1_out.size() != ov || bar_t2_out.size() != oovv_sz)) {
    throw std::invalid_argument("rccsd_residual_vjp_aot amplitude output size mismatch");
  }
  std::fill(bar_t1_out.begin(), bar_t1_out.end(), 0.0);
  std::fill(bar_t2_out.begin(), bar_t2_out.end(), 0.0);

  std::vector<double> virt_arena, core_arena;
  if (want_amp_grad && bar_energy != 0.0) {
    detail::eval_df_rccsd_core_rhs_cpu(o, v, bar_energy, g.fov.data(), g.ovov.data(), t1.data(),
                                       bar_t1_out, bar_t2_out, core_arena, &dispatch_ccsd_gemm,
                                       work_acc);
  }

  const bool has_bar_r =
      std::any_of(bar_r1.begin(), bar_r1.end(), [](double x) { return x != 0.0; }) ||
      std::any_of(bar_r2.begin(), bar_r2.end(), [](double x) { return x != 0.0; });
  if (want_amp_grad && has_bar_r) {
    detail::eval_df_rccsd_core_amplitude_vjp_cpu(view, t1.data(), t2.data(), bar_r1.data(),
                                                 bar_r2.data(), bar_t1_out, bar_t2_out, virt_arena,
                                                 core_arena, &dispatch_ccsd_gemm, work_acc);
  }

  if (cot_out != nullptr) {
    detail::DfRccsdCoreParamCotangents pcot{};
    detail::eval_df_rccsd_core_parameter_vjp_cpu(
        view, t1.data(), t2.data(), bar_energy, bar_r1.data(), bar_r2.data(), has_bar_r, pcot,
        virt_arena, core_arena, plan, &dispatch_ccsd_gemm, work_acc);
    if (has_bar_r) {
      for (std::size_t i = 0; i < o; ++i)
        for (std::size_t j = 0; j < o; ++j)
          cot_out->bar_fock[active_occ[i] * n_ri + active_occ[j]] += pcot.bar_foo[i * o + j];
    }
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t a = 0; a < v; ++a) {
        const double val = pcot.bar_fov[i * v + a];
        cot_out->bar_fock[active_occ[i] * n_ri + (n_occ_full + a)] += 0.5 * val;
        cot_out->bar_fock[(n_occ_full + a) * n_ri + active_occ[i]] += 0.5 * val;
      }
    if (has_bar_r) {
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b)
          cot_out->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + b)] += pcot.bar_fvv[a * v + b];
    }
    if (has_bar_r) {
      for (std::size_t i = 0; i < o; ++i)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b)
            for (std::size_t j = 0; j < o; ++j)
              pcot.bar_ovov[(i * v + a) * ov + (j * v + b)] +=
                  pcot.bar_ovvo[((i * v + a) * v + b) * o + j];
    }
    if (n_aux > 0) {
      std::vector<double> sym_ovov(ov * ov, 0.0);
      for (std::size_t p = 0; p < ov; ++p)
        for (std::size_t q = 0; q < ov; ++q)
          sym_ovov[p * ov + q] = pcot.bar_ovov[p * ov + q] + pcot.bar_ovov[q * ov + p];
      tensor::cpu_gemm('N', 'N', n_aux, ov, ov, g.b_ov.data(), sym_ovov.data(),
                       pcot.bar_b_ov.data(), 1.0, 1.0, plan);
    }
    for (std::size_t p = 0; p < n_aux; ++p) {
      double* dst = cot_out->bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
      for (std::size_t i = 0; i < o; ++i) {
        const std::size_t i_f = active_occ[i];
        for (std::size_t j = 0; j < o; ++j)
          dst[i_f * n_mo_full + active_occ[j]] += pcot.bar_b_oo[(p * o + i) * o + j];
        for (std::size_t a = 0; a < v; ++a)
          dst[i_f * n_mo_full + (n_occ_full + a)] += pcot.bar_b_ov[(p * o + i) * v + a];
      }
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b)
          dst[(n_occ_full + a) * n_mo_full + (n_occ_full + b)] +=
              pcot.bar_b_vv[(p * v + a) * v + b];
    }
  }
}

// Compute Lee-Taylor T1, Janssen-Nielsen D1, max|t1|, max|t2| for closed-shell RHF amplitudes.
void compute_rhf_amplitude_diagnostics(std::size_t n_occ, std::size_t n_vir,
                                       const std::vector<double>& t1, const std::vector<double>& t2,
                                       const tensor::CpuLinalgPlan& plan, double& t1_diag,
                                       double& d1_diag, double& max_t1, double& max_t2) {
  double t1_sq = 0.0;
  max_t1 = 0.0;
  for (double v : t1) {
    t1_sq += v * v;
    (void)core::update_finite_max_abs(max_t1, v);
  }
  max_t2 = 0.0;
  (void)core::finite_max_abs(t2, max_t2);
  t1_diag = n_occ > 0 ? std::sqrt(t1_sq / static_cast<double>(2 * n_occ)) : 0.0;
  d1_diag = 0.0;
  if (n_occ > 0 && n_vir > 0) {
    std::vector<double> gram(n_occ * n_occ, 0.0);
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, t1.data(), t1.data(), gram.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i + 1; j < n_occ; ++j) {
        const double sym = 0.5 * (gram[i * n_occ + j] + gram[j * n_occ + i]);
        gram[i * n_occ + j] = sym;
        gram[j * n_occ + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), n_occ, plan);
    double max_ev = 0.0;
    for (double v : eig.values) max_ev = std::max(max_ev, v);
    d1_diag = std::sqrt(max_ev);
  }
}

MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_impl(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options,
    int cuda_device_id) {
  if (options.ladder_aux_tile == 0 || options.v_tile_size == 0) {
    throw std::invalid_argument("CCSD-F12b tile sizes must be strictly positive");
  }
  if (options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
      !options.enable_f12) {
    throw std::invalid_argument(
        "F12TriplesModel::TPlusConventionalAmplitudes requires enable_f12=true for MP2-F12 "
        "scaling weights (#3602)");
  }
  if (options.mp2_f12.unrestricted || obs_system.multiplicity != 1) {
    return detail::compute_molecular_df_ccsd_f12b_uhf_cpu(obs_system, cabs_system, df_aux_system,
                                                          options, cuda_device_id);
  }
  if (options.mp2_f12.compute_forces &&
      options.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is energy-only and cannot be paired with analytic forces (#3202)");
  }
  // When Kállay (T+) with conventional amplitudes is requested alongside ΔCCSD-F12b on the same
  // slot, solve F12b-coupled ΔCCSD-F12b and conventional-amplitude (T+) separately so neither
  // model contaminates the other (#3602 §3a).
  if (options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
      !options.skip_f12_ccsd_amplitudes) {
    MolecularDfCcsdF12Options f12_opts = options;
    f12_opts.triples_model = F12TriplesModel::None;
    if (f12_opts.fused_force_weights.has_value()) {
      f12_opts.fused_force_weights->w_triples = 0.0;
    }
    auto res = compute_molecular_df_ccsd_f12b_impl(obs_system, cabs_system, df_aux_system, f12_opts,
                                                   cuda_device_id);

    MolecularDfCcsdF12Options tp_opts = options;
    tp_opts.skip_f12_ccsd_amplitudes = true;
    tp_opts.skip_mp2_cabs_force_pullback = true;
    tp_opts.skip_delta_ccsd_force_pullback = true;
    if (tp_opts.fused_force_weights.has_value()) {
      const double wt = tp_opts.fused_force_weights->w_triples;
      tp_opts.fused_force_weights = MolecularDfCcsdF12Options::FusedForceWeights{0, 0, 0, 0, 0, wt};
    }
    auto tp = compute_molecular_df_ccsd_f12b_impl(obs_system, cabs_system, df_aux_system, tp_opts,
                                                  cuda_device_id);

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
  const bool ccsd_f12_coupling =
      options.enable_f12 &&
      !(options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
        options.skip_f12_ccsd_amplitudes);

  // 1. Prepare shared closed-shell DF-RHF, CABS+ RI frame, OBS correlation DF, and F12 DF tensors.
  // When enable_f12 is false (e.g. conventional DF-CCSD / independent ordinary (T) slot),
  // ignore any caller-supplied CABS shells so no unused CABS integrals or RI frames are built.
  MolecularDfMp2F12Options mp2_opts = options.mp2_f12;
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
  const auto session = MolecularF12ForceSession::prepare(
      obs_system, *effective_cabs_ptr, df_aux_system, compute_forces, mp2_opts,
      /*build_obs_corr_df=*/true, /*retain_local_f12_domain_data=*/false, cuda_device_id);
  const auto& state = session.state();
  const auto& raw_coul_obs = session.raw_coul_obs();
  const auto& b_mo = session.b_mo_corr();
  const auto& fit_coul_obs = session.fit_coul_obs();

  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_mo_full = n_occ_full + n_vir;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;
  const auto& plan = options.mp2_f12.linalg_plan;

  // Resolve active occupied indices (#3588 Part 1.2 / 2.2a): frozen core orbitals remain in HF,
  // extended Fock, CABS singles, P_OBS, and Q_12, while MP2, CC, and triples correlate active
  // occupied orbitals only.
  const auto occ_space = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs, state.orbital_energies_obs,
      n_occ_full, options.mp2_f12.n_frozen_core, options.mp2_f12.frozen_occupied_indices,
      options.mp2_f12.frozen_core_policy, options.mp2_f12.use_shell_character_frozen_core,
      options.mp2_f12.frozen_core_min_shell_gap_eh, plan, "compute_molecular_df_ccsd_f12b_cpu",
      false, "rhf");
  const auto& active_occ = occ_space.active_indices;
  validate_frozen_core_orbital_gap(n_occ_full, active_occ, state.orbital_energies_obs, 1,
                                   "compute_molecular_df_ccsd_f12b_cpu");
  const std::size_t n_occ = active_occ.size();
  const std::size_t n_frz = occ_space.frozen_indices.size();
  const std::size_t n_mo = n_occ + n_vir;
  std::vector<std::size_t> act_to_full(n_mo, 0);
  for (std::size_t i = 0; i < n_occ; ++i) act_to_full[i] = active_occ[i];
  for (std::size_t a = 0; a < n_vir; ++a) act_to_full[n_occ + a] = n_occ_full + a;
  std::vector<std::size_t> vir_full(n_vir, 0);
  for (std::size_t a = 0; a < n_vir; ++a) vir_full[a] = n_occ_full + a;

  const bool use_comp_pairs =
      state.used_inverse_cholesky_whitening || state.needs_compensated_corr_pairs();
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<detail::RobustDfPairCudaEvaluator> cuda_rdf_eval;
  if (cuda_device_id >= 0 && options.enable_f12) {
    cuda_rdf_eval =
        std::make_unique<detail::RobustDfPairCudaEvaluator>(cuda_device_id, use_comp_pairs);
  }
  ScopedCcsdLinalgPlan scoped_plan(plan, use_comp_pairs, cuda_rdf_eval.get(), cuda_device_id);
#else
  ScopedCcsdLinalgPlan scoped_plan(plan, use_comp_pairs);
#endif
  std::size_t total_work = 0;

  // 2. Extended DF Fock and CABS singles on the full shared RI frame (includes frozen core).
  std::vector<double> fock_ri = state.fock_ri;
  validate_and_symmetrize_extended_df_fock_cpu(
      fock_ri, n_ri, n_occ_full, state.orbital_energies_obs, state.jk_metric_condition_number);
  const std::vector<double>& exchange_ri = state.exchange_ri;
  (void)n_ext;
  (void)n_aux_jk;

  CabsSinglesResult cabs{};
  if (options.enable_f12 && n_cabs > 0) {
    cabs = solve_cabs_singles_cpu(n_occ_full, n_ri, fock_ri, compute_forces, plan);
    total_work += cabs.contraction_work;
  }

  // Canonical active-occupied, virtual, and CABS orbital energies from diagonal of fock_ri.
  std::vector<double> eps_occ(n_occ, 0.0);
  std::vector<double> eps_vir(n_vir, 0.0);
  std::vector<double> eps_cabs(n_cabs, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i)
    eps_occ[i] = fock_ri[active_occ[i] * n_ri + active_occ[i]];
  for (std::size_t a = 0; a < n_vir; ++a) {
    eps_vir[a] = fock_ri[(n_occ_full + a) * n_ri + (n_occ_full + a)];
  }
  for (std::size_t x = 0; x < n_cabs; ++x) {
    eps_cabs[x] = fock_ri[(n_mo_full + x) * n_ri + (n_mo_full + x)];
  }

  // 3. Evaluate MP2-F12/3C(FIX) pair energies, per-occupied-orbital decompositions (for (T+)),
  //    uncoupled F12 geminal energy, and SP-weighted C_sp / V_sp / V_vo_sp couplings (#3201,
  //    #3588).
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
  const std::size_t diag_arena =
      (options.enable_f12 && n_cabs > 0)
          ? pair_aot::mp2_f12_diag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux)
          : 0;
  const std::size_t offdiag_arena =
      (options.enable_f12 && n_cabs > 0 && n_occ_full > 1)
          ? pair_aot::mp2_f12_offdiag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux)
          : 0;
  std::size_t max_pair_arena = std::max(diag_arena, offdiag_arena);
  if (compute_forces && options.enable_f12 && n_cabs > 0) {
    max_pair_arena = std::max(max_pair_arena, pair_aot::mp2_f12_diag_vjp_arena_elements(
                                                  n_occ_full, n_vir, n_cabs, n_aux));
    if (n_occ_full > 1) {
      max_pair_arena = std::max(max_pair_arena, pair_aot::mp2_f12_offdiag_vjp_arena_elements(
                                                    n_occ_full, n_vir, n_cabs, n_aux));
    }
  }
  std::vector<double> pair_arena(max_pair_arena, 0.0);

  const std::size_t oo = n_occ * n_occ;
  const std::size_t vv = n_vir * n_vir;
  // Spin-weighted C_sp [oo, vv] for MP2-F12 initialization/decoupling plus raw pair matrices
  // (indexed by i * n_occ + j for i <= j) consumed directly by compiler-owned `cc_pair_generated`.
  std::vector<double> c_sp(oo * vv, 0.0);
  std::vector<std::vector<double>> c_raw(oo);
  std::vector<std::vector<double>> v_vv_raw(oo);
  std::vector<std::vector<double>> v_vo_raw(oo);
  std::vector<std::vector<double>> v_ov_raw(oo);
  std::vector<double> e_mp2_occ(n_occ, 0.0);
  std::vector<double> e_f12_occ(n_occ, 0.0);
  double mp2_energy = 0.0;
  double mp2_f12_energy = 0.0;
  double f12_uncoupled_energy = 0.0;

  std::optional<MolecularF12RiCotangents> mp2_ord_cot;
  std::optional<MolecularF12RiCotangents> mp2_f12_cot;
  std::optional<MolecularF12RiCotangents> delta_cc_cot;
  if (compute_forces) {
    const std::size_t eff_host_budget = resolve_f12_host_budget_bytes(
        options.mp2_f12.host_budget_mib, options.mp2_f12.host_memory_budget_bytes);
    if (eff_host_budget > 0) {
      const std::size_t host_allowed = (eff_host_budget / 5) * 4;
      const std::size_t n_mo_sq = n_mo_full * n_mo_full;
      const std::size_t cot_ri_elems =
          2 * n_ri * n_ri + 6 * n_aux * n_occ_full * n_ri + 4 * n_aux * n_aux;
      const bool will_alloc_triples_cot =
          (options.triples_model == F12TriplesModel::ConventionalT ||
           options.triples_model == F12TriplesModel::TPlus ||
           options.triples_model == F12TriplesModel::TPlusConventionalAmplitudes);
      const std::size_t resident_session_elems =
          3 * n_aux * n_mo_sq + 2 * n_aux_jk * n_occ_full * n_ri +
          (2 + (options.enable_f12 ? 4 : 0)) * n_aux * n_occ_full * n_ri;
      const std::size_t n_cot_bundles = 3 + (will_alloc_triples_cot ? 1 : 0);
      const std::size_t cot_obs_df_elems =
          (3 + (will_alloc_triples_cot ? (ccsd_f12_coupling ? 3 : 1) : 0)) * n_aux * n_mo_sq;
      const std::size_t required_bytes =
          sizeof(double) *
          (resident_session_elems + n_cot_bundles * cot_ri_elems + cot_obs_df_elems);
      if (required_bytes > host_allowed) {
        throw HostBudgetCapacityError("f12_ccsd_force_cotangents", required_bytes, host_allowed);
      }
    }
    mp2_ord_cot.emplace(n_occ_full, n_ri, n_aux);
    mp2_f12_cot.emplace(n_occ_full, n_ri, n_aux);
    delta_cc_cot.emplace(n_occ_full, n_ri, n_aux);
    delta_cc_cot->bar_b_mo_corr.assign(n_aux * n_mo_full * n_mo_full, 0.0);
    delta_cc_cot->bar_fit_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
    delta_cc_cot->bar_raw_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
  }
  std::vector<std::vector<double>> bar_c_raw_from_mp2(oo);
  for (std::size_t i = 0; i < n_occ; ++i)
    for (std::size_t j = i; j < n_occ; ++j) bar_c_raw_from_mp2[i * n_occ + j].assign(vv, 0.0);

  auto add_occ_slice = [&](std::vector<double>& dst_all, std::size_t occ_idx, const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst = dst_all.data() + (a * n_occ_full + occ_idx) * n_ri;
      const double* s = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) dst[p] += s[p];
    }
  };
  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
  };

  std::vector<double> select_i(n_occ_full, 0.0);
  std::vector<double> select_j(n_occ_full, 0.0);
  const double bar_one = 1.0;

  const std::size_t tile_v = std::max<std::size_t>(1, options.v_tile_size);
  const std::size_t max_tile_dim =
      std::max<std::size_t>(1, std::min(tile_v, std::max(n_vir, n_occ)));
  std::size_t vtile_arena_sz =
      vtile_aot::cc_f12_v_tile_arena_elements(n_mo_full, n_aux, max_tile_dim, max_tile_dim);
  if (compute_forces) {
    vtile_arena_sz = std::max(vtile_arena_sz, vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                                  n_mo_full, n_aux, max_tile_dim, max_tile_dim));
  }
  std::vector<double> vtile_arena(vtile_arena_sz, 0.0);

  // Build projected V block under the OBS-only two-electron projector approximation:
  //   Q_12^{OBS} = 1 - P_OBS(1) P_OBS(2)
  // omitting the occupied x CABS cross terms (-O(1) P_CABS(2) - P_CABS(1) O(2)) of the full
  // strong-orthogonality projector (MP2-F12/3C(FIX) pair blocks remain on the full OBS+CABS RI
  // projector; forward evaluation and reverse-mode pullback are exact derivatives of this same
  // functional). Uses build-time AOT cc_f12_v_tile (zero O(V^4) allocation).
  auto eval_projected_v_block = [&](const std::vector<double>& gem_obs,
                                    const std::vector<double>& fg_obs,
                                    const std::vector<std::size_t>& left_idx,
                                    const std::vector<std::size_t>& right_idx) {
    const std::size_t nl = left_idx.size();
    const std::size_t nr = right_idx.size();
    std::vector<double> v_block(nl * nr, 0.0);
    for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
      const std::size_t left = std::min(tile_v, nl - a0);
      std::vector<double> fit_left(n_aux * left * n_mo_full, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t al = 0; al < left; ++al) {
          std::copy_n(fit_coul_obs.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full,
                      n_mo_full, fit_left.data() + (p * left + al) * n_mo_full);
        }
      }
      for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
        const std::size_t right = std::min(tile_v, nr - b0);
        std::vector<double> raw_right(n_aux * right * n_mo_full, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            std::copy_n(raw_coul_obs.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
                        n_mo_full, raw_right.data() + (p * right + bl) * n_mo_full);
          }
        }
        std::vector<double> fg_tile(left * right, 0.0);
        for (std::size_t al = 0; al < left; ++al) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            fg_tile[al * right + bl] = fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]];
          }
        }
        vtile_aot::cc_f12_v_tile_Inputs vin{};
        vin.fit_left = fit_left.data();
        vin.geminal_coulomb = fg_tile.data();
        vin.geminal_obs = gem_obs.data();
        vin.raw_coulomb_right = raw_right.data();
        const auto vout =
            vtile_aot::run_cc_f12_v_tile_cpu(n_mo_full, n_aux, left, right, vin, vtile_arena.data(),
                                             vtile_arena.size(), &dispatch_ccsd_pair_gemm);
        total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo_full, n_aux, left, right);
        for (std::size_t al = 0; al < left; ++al) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            v_block[(a0 + al) * nr + (b0 + bl)] = vout.v[al * right + bl];
          }
        }
      }
    }
    return v_block;
  };

  auto accum_bar_g_pair = [&](std::size_t i_full, std::size_t j_full,
                              const std::vector<double>& bar_g, MolecularF12RiCotangents& cot) {
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* fit_p = state.fit_by_occ[i_full].data() + p * n_ri + n_occ_full;
      const double* raw_p = state.raw_coulomb_by_occ[j_full].data() + p * n_ri + n_occ_full;
      double* bfit = cot.bar_fit_corr.data() + (p * n_occ_full + i_full) * n_ri + n_occ_full;
      double* braw = cot.bar_raw_coul_corr.data() + (p * n_occ_full + j_full) * n_ri + n_occ_full;
      for (std::size_t a = 0; a < n_vir; ++a) {
        double acc_f = 0.0;
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double bg = bar_g[a * n_vir + b];
          acc_f += bg * raw_p[b];
          braw[b] += fit_p[a] * bg;
        }
        bfit[a] += acc_f;
      }
    }
  };

  auto build_conv_pair_g = [&](std::size_t i_full, std::size_t j_full) -> std::vector<double> {
    std::vector<double> fit_v(n_aux * n_vir, 0.0), raw_v(n_aux * n_vir, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      std::copy_n(state.fit_by_occ[i_full].data() + p * n_ri + n_occ_full, n_vir,
                  fit_v.data() + p * n_vir);
      std::copy_n(state.raw_coulomb_by_occ[j_full].data() + p * n_ri + n_occ_full, n_vir,
                  raw_v.data() + p * n_vir);
    }
    std::vector<double> g_pair(vv, 0.0);
    tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_aux, fit_v.data(), raw_v.data(), g_pair.data(), 1.0,
                     0.0, plan);
    return g_pair;
  };

  const bool need_mp2_cabs_forces = compute_forces && !options.skip_mp2_cabs_force_pullback;
  const bool need_delta_cc_forces = compute_forces && !options.skip_delta_ccsd_force_pullback;
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<detail::ProjectedVBlockCudaEvaluator> cuda_v_eval;
  if (cuda_device_id >= 0 && ccsd_f12_coupling && b_mo.size() == n_aux * n_mo_full * n_mo_full) {
    cuda_v_eval = std::make_unique<detail::ProjectedVBlockCudaEvaluator>(
        cuda_device_id, n_aux, n_mo_full, n_mo_full, b_mo, b_mo,
        options.mp2_f12.device_memory_budget_bytes);
    if (!cuda_v_eval->usable()) cuda_v_eval.reset();
  }
  std::optional<detail::RhfMp2F12PairsCudaOutput> cuda_mp2_pairs;
  if (cuda_device_id >= 0 && options.enable_f12 && !state.needs_compensated_corr_pairs()) {
    F12ProfileScope prof("mp2_f12_pairs_cuda", /*gpu_sync=*/true);
    cuda_mp2_pairs = detail::eval_rhf_mp2_f12_pairs_cuda(
        cuda_device_id, state, fock_ri, exchange_ri, active_occ, {}, true, need_mp2_cabs_forces,
        need_mp2_cabs_forces ? &(*mp2_f12_cot) : nullptr,
        options.mp2_f12.device_memory_budget_bytes, total_work);
  } else if (cuda_device_id >= 0 && options.enable_f12 && state.needs_compensated_corr_pairs() &&
             n_occ >= 2) {
    F12ProfileScope prof("mp2_f12_pairs_dd_par", /*gpu_sync=*/false);
    cuda_mp2_pairs.emplace();
    cuda_mp2_pairs->pair_energy.assign(n_occ * n_occ, 0.0);
    cuda_mp2_pairs->g.resize(n_occ * n_occ);
    cuda_mp2_pairs->inv_gap.resize(n_occ * n_occ);
    cuda_mp2_pairs->c_direct.resize(n_occ * n_occ);
    cuda_mp2_pairs->c_exchange.resize(n_occ * n_occ);
    std::vector<std::pair<std::size_t, std::size_t>> pjobs;
    pjobs.reserve(n_occ * (n_occ + 1) / 2);
    for (std::size_t i = 0; i < n_occ; ++i) {
      pjobs.emplace_back(i, i);
      for (std::size_t j = i + 1; j < n_occ; ++j) pjobs.emplace_back(i, j);
    }
    tensor::CpuLinalgPlan w_plan = plan;
    w_plan.thread_ownership = tensor::CpuLinalgThreadOwnership::task_parallel;
    w_plan.provider_threads = 1;
    const std::size_t w_cnt = std::min<std::size_t>(6, pjobs.size());
    const std::size_t arena_sz = pair_arena.size();
    const auto forward_size = std::max(diag_arena, offdiag_arena);
    detail::PairMetricProducts products(n_aux, n_ri, state.metric_f12, state.metric_f12_squared,
                                        state.fit_by_occ, active_occ, arena_sz - forward_size,
                                        w_cnt);
    detail::run_ordered_parallel_pairs(
        pjobs.size(), w_cnt, [&](std::size_t wid, std::size_t nw, auto&& commit_ordered) {
          ScopedCcsdLinalgPlan w_scoped(w_plan, /*use_compensated_pair_gemm=*/true, nullptr,
                                        cuda_device_id);
          detail::PairMetricProducts::Scope metric_scope(products);
          std::vector<double> w_arena(forward_size, 0.0);
          std::vector<double> w_arena_vjp(need_mp2_cabs_forces ? arena_sz : 0, 0.0);
          std::vector<double> sel_i(n_occ_full, 0.0), sel_j(n_occ_full, 0.0);
          for (std::size_t p_idx = wid; p_idx < pjobs.size(); p_idx += nw) {
            const std::size_t i = pjobs[p_idx].first;
            const std::size_t j = pjobs[p_idx].second;
            const std::size_t i_full = active_occ[i];
            std::fill(sel_i.begin(), sel_i.end(), 0.0);
            sel_i[i_full] = 1.0;
            if (i == j) {
              pair_aot::mp2_f12_diag_Inputs din{};
              din.exchange = exchange_ri.data();
              din.fit_i = state.fit_by_occ[i_full].data();
              din.fock = fock_ri.data();
              din.metric_double_commutator = state.metric_double_commutator.data();
              din.metric_f12 = state.metric_f12.data();
              din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
              din.metric_f12_squared = state.metric_f12_squared.data();
              din.raw_coulomb_i = state.raw_coulomb_by_occ[i_full].data();
              din.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
              din.raw_f12_i = state.raw_f12_by_occ[i_full].data();
              din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
              din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
              din.select_i = sel_i.data();
              const auto dout = pair_aot::run_mp2_f12_diag_cpu(n_occ_full, n_vir, n_cabs, n_aux,
                                                               din, w_arena.data(), w_arena.size(),
                                                               &dispatch_ccsd_pair_gemm);
              const std::size_t pw =
                  pair_aot::mp2_f12_diag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
              std::optional<pair_aot::mp2_f12_diag_vjp_Outputs> dvo;
              std::size_t vw = 0;
              if (need_mp2_cabs_forces) {
                pair_aot::mp2_f12_diag_vjp_Inputs dv{};
                dv.bar_pair_energy = &bar_one;
                dv.exchange = din.exchange;
                dv.fit_i = din.fit_i;
                dv.fock = din.fock;
                dv.metric_double_commutator = din.metric_double_commutator;
                dv.metric_f12 = din.metric_f12;
                dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
                dv.metric_f12_squared = din.metric_f12_squared;
                dv.raw_coulomb_i = din.raw_coulomb_i;
                dv.raw_double_commutator_i = din.raw_double_commutator_i;
                dv.raw_f12_i = din.raw_f12_i;
                dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
                dv.raw_f12_squared_i = din.raw_f12_squared_i;
                dv.select_i = din.select_i;
                dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(n_occ_full, n_vir, n_cabs, n_aux, dv,
                                                         w_arena_vjp.data(), w_arena_vjp.size(),
                                                         &dispatch_ccsd_pair_gemm);
                vw = pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
              }
              commit_ordered(p_idx, [&]() {
                const std::size_t pidx = i * n_occ + i;
                cuda_mp2_pairs->pair_energy[pidx] = dout.pair_energy[0];
                cuda_mp2_pairs->g[pidx].assign(dout.g, dout.g + vv);
                cuda_mp2_pairs->inv_gap[pidx].assign(dout.inverse_gap, dout.inverse_gap + vv);
                cuda_mp2_pairs->c_direct[pidx].assign(dout.c_direct, dout.c_direct + vv);
                total_work += pw + vw;
                if (need_mp2_cabs_forces) {
                  add_vec(mp2_f12_cot->bar_fock, dvo->bar_fock);
                  add_vec(mp2_f12_cot->bar_exchange, dvo->bar_exchange);
                  add_occ_slice(mp2_f12_cot->bar_fit_corr, i_full, dvo->bar_fit_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_coul_corr, i_full, dvo->bar_raw_coulomb_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12, i_full, dvo->bar_raw_f12_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, i_full, dvo->bar_raw_f12_squared_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, i_full,
                                dvo->bar_raw_f12_over_coulomb_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_comm, i_full,
                                dvo->bar_raw_double_commutator_i);
                  add_vec(mp2_f12_cot->bar_metric_f12, dvo->bar_metric_f12);
                  add_vec(mp2_f12_cot->bar_metric_f12_sq, dvo->bar_metric_f12_squared);
                  add_vec(mp2_f12_cot->bar_metric_f12_over_r, dvo->bar_metric_f12_over_coulomb);
                  add_vec(mp2_f12_cot->bar_metric_comm, dvo->bar_metric_double_commutator);
                }
              });
            } else {
              const std::size_t j_full = active_occ[j];
              std::fill(sel_j.begin(), sel_j.end(), 0.0);
              sel_j[j_full] = 1.0;
              pair_aot::mp2_f12_offdiag_Inputs oin{};
              oin.exchange = exchange_ri.data();
              oin.fit_i = state.fit_by_occ[i_full].data();
              oin.fit_j = state.fit_by_occ[j_full].data();
              oin.fock = fock_ri.data();
              oin.metric_double_commutator = state.metric_double_commutator.data();
              oin.metric_f12 = state.metric_f12.data();
              oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
              oin.metric_f12_squared = state.metric_f12_squared.data();
              oin.raw_coulomb_j = state.raw_coulomb_by_occ[j_full].data();
              oin.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
              oin.raw_double_commutator_j = state.raw_double_commutator_by_occ[j_full].data();
              oin.raw_f12_i = state.raw_f12_by_occ[i_full].data();
              oin.raw_f12_j = state.raw_f12_by_occ[j_full].data();
              oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
              oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j_full].data();
              oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
              oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j_full].data();
              oin.select_i = sel_i.data();
              oin.select_j = sel_j.data();
              const auto oout = pair_aot::run_mp2_f12_offdiag_cpu(
                  n_occ_full, n_vir, n_cabs, n_aux, oin, w_arena.data(), w_arena.size(),
                  &dispatch_ccsd_pair_gemm);
              const std::size_t pw =
                  pair_aot::mp2_f12_offdiag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
              std::optional<pair_aot::mp2_f12_offdiag_vjp_Outputs> ovo;
              std::size_t vw = 0;
              if (need_mp2_cabs_forces) {
                pair_aot::mp2_f12_offdiag_vjp_Inputs ov{};
                ov.bar_pair_energy = &bar_one;
                ov.exchange = oin.exchange;
                ov.fit_i = oin.fit_i;
                ov.fit_j = oin.fit_j;
                ov.fock = oin.fock;
                ov.metric_double_commutator = oin.metric_double_commutator;
                ov.metric_f12 = oin.metric_f12;
                ov.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
                ov.metric_f12_squared = oin.metric_f12_squared;
                ov.raw_coulomb_j = oin.raw_coulomb_j;
                ov.raw_double_commutator_i = oin.raw_double_commutator_i;
                ov.raw_double_commutator_j = oin.raw_double_commutator_j;
                ov.raw_f12_i = oin.raw_f12_i;
                ov.raw_f12_j = oin.raw_f12_j;
                ov.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
                ov.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
                ov.raw_f12_squared_i = oin.raw_f12_squared_i;
                ov.raw_f12_squared_j = oin.raw_f12_squared_j;
                ov.select_i = oin.select_i;
                ov.select_j = oin.select_j;
                ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(n_occ_full, n_vir, n_cabs, n_aux, ov,
                                                            w_arena_vjp.data(), w_arena_vjp.size(),
                                                            &dispatch_ccsd_pair_gemm);
                vw = pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ_full, n_vir, n_cabs,
                                                                    n_aux);
              }
              commit_ordered(p_idx, [&]() {
                const std::size_t pidx = i * n_occ + j;
                cuda_mp2_pairs->pair_energy[pidx] = oout.pair_energy[0];
                cuda_mp2_pairs->g[pidx].assign(oout.g, oout.g + vv);
                cuda_mp2_pairs->inv_gap[pidx].assign(oout.inverse_gap, oout.inverse_gap + vv);
                cuda_mp2_pairs->c_direct[pidx].assign(oout.c_direct, oout.c_direct + vv);
                cuda_mp2_pairs->c_exchange[pidx].assign(oout.c_exchange, oout.c_exchange + vv);
                total_work += pw + vw;
                if (need_mp2_cabs_forces) {
                  add_vec(mp2_f12_cot->bar_fock, ovo->bar_fock);
                  add_vec(mp2_f12_cot->bar_exchange, ovo->bar_exchange);
                  add_occ_slice(mp2_f12_cot->bar_fit_corr, i_full, ovo->bar_fit_i);
                  add_occ_slice(mp2_f12_cot->bar_fit_corr, j_full, ovo->bar_fit_j);
                  add_occ_slice(mp2_f12_cot->bar_raw_coul_corr, j_full, ovo->bar_raw_coulomb_j);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12, i_full, ovo->bar_raw_f12_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12, j_full, ovo->bar_raw_f12_j);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, i_full, ovo->bar_raw_f12_squared_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, j_full, ovo->bar_raw_f12_squared_j);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, i_full,
                                ovo->bar_raw_f12_over_coulomb_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, j_full,
                                ovo->bar_raw_f12_over_coulomb_j);
                  add_occ_slice(mp2_f12_cot->bar_raw_comm, i_full,
                                ovo->bar_raw_double_commutator_i);
                  add_occ_slice(mp2_f12_cot->bar_raw_comm, j_full,
                                ovo->bar_raw_double_commutator_j);
                  add_vec(mp2_f12_cot->bar_metric_f12, ovo->bar_metric_f12);
                  add_vec(mp2_f12_cot->bar_metric_f12_sq, ovo->bar_metric_f12_squared);
                  add_vec(mp2_f12_cot->bar_metric_f12_over_r, ovo->bar_metric_f12_over_coulomb);
                  add_vec(mp2_f12_cot->bar_metric_comm, ovo->bar_metric_double_commutator);
                }
              });
            }
          }
        });
  }
#endif

  {
    F12ProfileScope prof_v("f12_v_block_build", cuda_device_id >= 0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t i_full = active_occ[i];
      std::fill(select_i.begin(), select_i.end(), 0.0);
      select_i[i_full] = 1.0;

      pair_aot::mp2_f12_diag_Inputs din{};
      std::vector<double> g_diag_storage;
      std::vector<double> inv_diag_storage;
      std::vector<double> c_diag_zero;
      const double* g_diag_ptr = nullptr;
      const double* inv_diag_ptr = nullptr;
      const double* c_diag_ptr = nullptr;
      double e_f12_ii = 0.0;
      if (options.enable_f12) {
#if GENERATIVEQC_HAS_CUDA
        if (cuda_mp2_pairs.has_value()) {
          const std::size_t pidx = i * n_occ + i;
          e_f12_ii = cuda_mp2_pairs->pair_energy[pidx];
          mp2_f12_energy += e_f12_ii;
          e_f12_occ[i] += e_f12_ii;
          g_diag_ptr = cuda_mp2_pairs->g[pidx].data();
          inv_diag_ptr = cuda_mp2_pairs->inv_gap[pidx].data();
          c_diag_ptr = cuda_mp2_pairs->c_direct[pidx].data();
        } else
#endif
        {
          din.exchange = exchange_ri.data();
          din.fit_i = state.fit_by_occ[i_full].data();
          din.fock = fock_ri.data();
          din.metric_double_commutator = state.metric_double_commutator.data();
          din.metric_f12 = state.metric_f12.data();
          din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
          din.metric_f12_squared = state.metric_f12_squared.data();
          din.raw_coulomb_i = state.raw_coulomb_by_occ[i_full].data();
          din.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
          din.raw_f12_i = state.raw_f12_by_occ[i_full].data();
          din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
          din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
          din.select_i = select_i.data();

          const auto dout = pair_aot::run_mp2_f12_diag_cpu(n_occ_full, n_vir, n_cabs, n_aux, din,
                                                           pair_arena.data(), pair_arena.size(),
                                                           &dispatch_ccsd_pair_gemm);
          e_f12_ii = dout.pair_energy[0];
          mp2_f12_energy += e_f12_ii;
          e_f12_occ[i] += e_f12_ii;
          total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
          g_diag_ptr = dout.g;
          inv_diag_ptr = dout.inverse_gap;
          c_diag_ptr = dout.c_direct;
        }
      } else {
        g_diag_storage = build_conv_pair_g(i_full, i_full);
        inv_diag_storage.resize(vv);
        for (std::size_t a = 0; a < n_vir; ++a)
          for (std::size_t b = 0; b < n_vir; ++b)
            inv_diag_storage[a * n_vir + b] = 1.0 / (eps_vir[a] + eps_vir[b] - 2.0 * eps_occ[i]);
        c_diag_zero.assign(vv, 0.0);
        g_diag_ptr = g_diag_storage.data();
        inv_diag_ptr = inv_diag_storage.data();
        c_diag_ptr = c_diag_zero.data();
      }

      double e_mp2_ii = 0.0;
      double mp2_c_couple_ii = 0.0;
      std::vector<double> bar_g_ord;
      std::vector<double> bar_g_sub;
      if (compute_forces) {
        bar_g_ord.assign(vv, 0.0);
        bar_g_sub.assign(vv, 0.0);
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ab = a * n_vir + b;
          const double gab = g_diag_ptr[ab];
          const double inv_g = inv_diag_ptr[ab];
          e_mp2_ii -= gab * gab * inv_g;
          const double c_val = 0.5 * c_diag_ptr[ab];
          c_sp[(i * n_occ + i) * vv + ab] = c_val;
          mp2_c_couple_ii += -(2.0 * gab * c_val + c_val * c_val) * inv_g;
          if (compute_forces) {
            bar_g_ord[ab] = -2.0 * gab * inv_g;
            const double bar_gap_ord = gab * gab * inv_g * inv_g;
            mp2_ord_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_ord;
            mp2_ord_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_ord;
            mp2_ord_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bar_gap_ord;

            // Subtract E_MP2_ref = -(g + 1_f12 * c_sp)^2 * inv_g in delta_ccsd_f12b:
            // -E_MP2_ref = +(g + c_eff)^2 * inv_g.
            const double c_eff = ccsd_f12_coupling ? c_val : 0.0;
            const double gc = gab + c_eff;
            bar_g_sub[ab] = 2.0 * gc * inv_g;
            if (ccsd_f12_coupling) {
              bar_c_raw_from_mp2[i * n_occ + i][ab] += gc * inv_g;
            }
            const double bar_gap_sub = -gc * gc * inv_g * inv_g;
            delta_cc_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_sub;
            delta_cc_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_sub;
            delta_cc_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bar_gap_sub;
          }
        }
      }
      mp2_energy += e_mp2_ii;
      e_mp2_occ[i] += e_mp2_ii;
      f12_uncoupled_energy += (e_f12_ii - mp2_c_couple_ii);
      // Copy raw c_direct out of pair_arena BEFORE mp2_f12_diag_vjp reuses pair_arena.
      if (ccsd_f12_coupling) {
        c_raw[i * n_occ + i].assign(c_diag_ptr, c_diag_ptr + vv);
      }

      if (compute_forces) {
        if (need_mp2_cabs_forces) accum_bar_g_pair(i_full, i_full, bar_g_ord, *mp2_ord_cot);
        if (need_delta_cc_forces) accum_bar_g_pair(i_full, i_full, bar_g_sub, *delta_cc_cot);
        if (need_mp2_cabs_forces && options.enable_f12
#if GENERATIVEQC_HAS_CUDA
            && !cuda_mp2_pairs.has_value()
#endif
        ) {
          pair_aot::mp2_f12_diag_vjp_Inputs dv{};
          dv.bar_pair_energy = &bar_one;
          dv.exchange = din.exchange;
          dv.fit_i = din.fit_i;
          dv.fock = din.fock;
          dv.metric_double_commutator = din.metric_double_commutator;
          dv.metric_f12 = din.metric_f12;
          dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
          dv.metric_f12_squared = din.metric_f12_squared;
          dv.raw_coulomb_i = din.raw_coulomb_i;
          dv.raw_double_commutator_i = din.raw_double_commutator_i;
          dv.raw_f12_i = din.raw_f12_i;
          dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
          dv.raw_f12_squared_i = din.raw_f12_squared_i;
          dv.select_i = din.select_i;
          const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(n_occ_full, n_vir, n_cabs, n_aux, dv,
                                                              pair_arena.data(), pair_arena.size(),
                                                              &dispatch_ccsd_pair_gemm);
          total_work +=
              pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
          add_vec(mp2_f12_cot->bar_fock, dvo.bar_fock);
          add_vec(mp2_f12_cot->bar_exchange, dvo.bar_exchange);
          add_occ_slice(mp2_f12_cot->bar_fit_corr, i_full, dvo.bar_fit_i);
          add_occ_slice(mp2_f12_cot->bar_raw_coul_corr, i_full, dvo.bar_raw_coulomb_i);
          add_occ_slice(mp2_f12_cot->bar_raw_f12, i_full, dvo.bar_raw_f12_i);
          add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, i_full, dvo.bar_raw_f12_squared_i);
          add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, i_full, dvo.bar_raw_f12_over_coulomb_i);
          add_occ_slice(mp2_f12_cot->bar_raw_comm, i_full, dvo.bar_raw_double_commutator_i);
          add_vec(mp2_f12_cot->bar_metric_f12, dvo.bar_metric_f12);
          add_vec(mp2_f12_cot->bar_metric_f12_sq, dvo.bar_metric_f12_squared);
          add_vec(mp2_f12_cot->bar_metric_f12_over_r, dvo.bar_metric_f12_over_coulomb);
          add_vec(mp2_f12_cot->bar_metric_comm, dvo.bar_metric_double_commutator);
        }
      }

      if (ccsd_f12_coupling) {
        const auto gem_obs = build_robust_df_pair_matrix(
            n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
            state.fit_by_occ[i_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[i_full],
            state.metric_f12, plan);
        const auto fg_obs = build_robust_df_pair_matrix(
            n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
            state.fit_by_occ[i_full], state.raw_f12_over_coulomb_by_occ[i_full],
            state.raw_f12_over_coulomb_by_occ[i_full], state.metric_f12_over_coulomb, plan);
#if GENERATIVEQC_HAS_CUDA
        if (cuda_v_eval) {
          std::vector<double> v_full;
          cuda_v_eval->eval_full(gem_obs, fg_obs, v_full, total_work);
          auto slice_block = [&](const std::vector<std::size_t>& lidx,
                                 const std::vector<std::size_t>& ridx) {
            std::vector<double> blk(lidx.size() * ridx.size(), 0.0);
            for (std::size_t a = 0; a < lidx.size(); ++a) {
              const std::size_t u = lidx[a];
              for (std::size_t b = 0; b < ridx.size(); ++b) {
                blk[a * ridx.size() + b] = v_full[u * n_mo_full + ridx[b]];
              }
            }
            return blk;
          };
          v_vv_raw[i * n_occ + i] = slice_block(vir_full, vir_full);
          v_vo_raw[i * n_occ + i] = slice_block(vir_full, active_occ);
        } else
#endif
        {
          v_vv_raw[i * n_occ + i] = eval_projected_v_block(gem_obs, fg_obs, vir_full, vir_full);
          v_vo_raw[i * n_occ + i] = eval_projected_v_block(gem_obs, fg_obs, vir_full, active_occ);
        }
        v_ov_raw[i * n_occ + i].assign(n_occ * n_vir, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a)
          for (std::size_t k = 0; k < n_occ; ++k)
            v_ov_raw[i * n_occ + i][k * n_vir + a] = v_vo_raw[i * n_occ + i][a * n_occ + k];
      }

      for (std::size_t j = i + 1; j < n_occ; ++j) {
        const std::size_t j_full = active_occ[j];
        std::fill(select_j.begin(), select_j.end(), 0.0);
        select_j[j_full] = 1.0;

        pair_aot::mp2_f12_offdiag_Inputs oin{};
        std::vector<double> g_off_storage;
        std::vector<double> inv_off_storage;
        std::vector<double> c_off_zero;
        const double* g_off_ptr = nullptr;
        const double* inv_off_ptr = nullptr;
        const double* c_dir_ptr = nullptr;
        const double* c_exc_ptr = nullptr;
        double e_f12_ij = 0.0;
        if (options.enable_f12) {
#if GENERATIVEQC_HAS_CUDA
          if (cuda_mp2_pairs.has_value()) {
            const std::size_t pidx = i * n_occ + j;
            e_f12_ij = cuda_mp2_pairs->pair_energy[pidx];
            mp2_f12_energy += e_f12_ij;
            e_f12_occ[i] += 0.5 * e_f12_ij;
            e_f12_occ[j] += 0.5 * e_f12_ij;
            g_off_ptr = cuda_mp2_pairs->g[pidx].data();
            inv_off_ptr = cuda_mp2_pairs->inv_gap[pidx].data();
            c_dir_ptr = cuda_mp2_pairs->c_direct[pidx].data();
            c_exc_ptr = cuda_mp2_pairs->c_exchange[pidx].data();
          } else
#endif
          {
            oin.exchange = exchange_ri.data();
            oin.fit_i = state.fit_by_occ[i_full].data();
            oin.fit_j = state.fit_by_occ[j_full].data();
            oin.fock = fock_ri.data();
            oin.metric_double_commutator = state.metric_double_commutator.data();
            oin.metric_f12 = state.metric_f12.data();
            oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
            oin.metric_f12_squared = state.metric_f12_squared.data();
            oin.raw_coulomb_j = state.raw_coulomb_by_occ[j_full].data();
            oin.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
            oin.raw_double_commutator_j = state.raw_double_commutator_by_occ[j_full].data();
            oin.raw_f12_i = state.raw_f12_by_occ[i_full].data();
            oin.raw_f12_j = state.raw_f12_by_occ[j_full].data();
            oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
            oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j_full].data();
            oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
            oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j_full].data();
            oin.select_i = select_i.data();
            oin.select_j = select_j.data();

            const auto oout = pair_aot::run_mp2_f12_offdiag_cpu(
                n_occ_full, n_vir, n_cabs, n_aux, oin, pair_arena.data(), pair_arena.size(),
                &dispatch_ccsd_pair_gemm);
            e_f12_ij = oout.pair_energy[0];
            mp2_f12_energy += e_f12_ij;
            e_f12_occ[i] += 0.5 * e_f12_ij;
            e_f12_occ[j] += 0.5 * e_f12_ij;
            total_work +=
                pair_aot::mp2_f12_offdiag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
            g_off_ptr = oout.g;
            inv_off_ptr = oout.inverse_gap;
            c_dir_ptr = oout.c_direct;
            c_exc_ptr = oout.c_exchange;
          }
        } else {
          g_off_storage = build_conv_pair_g(i_full, j_full);
          inv_off_storage.resize(vv);
          for (std::size_t a = 0; a < n_vir; ++a)
            for (std::size_t b = 0; b < n_vir; ++b)
              inv_off_storage[a * n_vir + b] =
                  1.0 / (eps_vir[a] + eps_vir[b] - eps_occ[i] - eps_occ[j]);
          c_off_zero.assign(vv, 0.0);
          g_off_ptr = g_off_storage.data();
          inv_off_ptr = inv_off_storage.data();
          c_dir_ptr = c_off_zero.data();
          c_exc_ptr = c_off_zero.data();
        }

        double e_mp2_ij = 0.0;
        double mp2_c_couple_ij = 0.0;
        if (compute_forces) {
          std::fill(bar_g_ord.begin(), bar_g_ord.end(), 0.0);
          std::fill(bar_g_sub.begin(), bar_g_sub.end(), 0.0);
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ab = a * n_vir + b;
            const std::size_t ba = b * n_vir + a;
            const double gab = g_off_ptr[ab];
            const double gba = g_off_ptr[ba];
            const double inv_g = inv_off_ptr[ab];
            e_mp2_ij -= 2.0 * (2.0 * gab - gba) * gab * inv_g;
            const double cab = 0.375 * c_dir_ptr[ab] + 0.125 * c_exc_ptr[ab];
            const double cba = 0.375 * c_dir_ptr[ba] + 0.125 * c_exc_ptr[ba];
            c_sp[(i * n_occ + j) * vv + ab] = cab;
            c_sp[(j * n_occ + i) * vv + ba] = cab;
            mp2_c_couple_ij -=
                2.0 * ((2.0 * (gab + cab) - (gba + cba)) * (gab + cab) - (2.0 * gab - gba) * gab) *
                inv_g;
            if (compute_forces) {
              bar_g_ord[ab] = -2.0 * (4.0 * gab - 2.0 * gba) * inv_g;
              const double bar_gap_ord = 2.0 * (2.0 * gab - gba) * gab * inv_g * inv_g;
              mp2_ord_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_ord;
              mp2_ord_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_ord;
              mp2_ord_cot->bar_fock[i_full * n_ri + i_full] -= bar_gap_ord;
              mp2_ord_cot->bar_fock[j_full * n_ri + j_full] -= bar_gap_ord;

              // -E_MP2_ref_ij = +2 * (2 * m_ab - m_ba) * m_ab * inv_g where m = g + 1_f12 * c_sp.
              const double mab = gab + (ccsd_f12_coupling ? cab : 0.0);
              const double mba = gba + (ccsd_f12_coupling ? cba : 0.0);
              const double dm = 2.0 * (4.0 * mab - 2.0 * mba) * inv_g;
              bar_g_sub[ab] = dm;
              if (ccsd_f12_coupling) {
                bar_c_raw_from_mp2[i * n_occ + j][ab] += 0.375 * dm;
                bar_c_raw_from_mp2[i * n_occ + j][ba] += 0.125 * dm;
              }
              const double bar_gap_sub = -2.0 * (2.0 * mab - mba) * mab * inv_g * inv_g;
              delta_cc_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_sub;
              delta_cc_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_sub;
              delta_cc_cot->bar_fock[i_full * n_ri + i_full] -= bar_gap_sub;
              delta_cc_cot->bar_fock[j_full * n_ri + j_full] -= bar_gap_sub;
            }
          }
        }
        mp2_energy += e_mp2_ij;
        e_mp2_occ[i] += 0.5 * e_mp2_ij;
        e_mp2_occ[j] += 0.5 * e_mp2_ij;
        f12_uncoupled_energy += (e_f12_ij - mp2_c_couple_ij);
        // Copy raw c_direct out of pair_arena BEFORE mp2_f12_offdiag_vjp reuses pair_arena.
        if (ccsd_f12_coupling) {
          c_raw[i * n_occ + j].assign(c_dir_ptr, c_dir_ptr + vv);
        }

        if (compute_forces) {
          if (need_mp2_cabs_forces) accum_bar_g_pair(i_full, j_full, bar_g_ord, *mp2_ord_cot);
          if (need_delta_cc_forces) accum_bar_g_pair(i_full, j_full, bar_g_sub, *delta_cc_cot);
          if (need_mp2_cabs_forces && options.enable_f12
#if GENERATIVEQC_HAS_CUDA
              && !cuda_mp2_pairs.has_value()
#endif
          ) {
            pair_aot::mp2_f12_offdiag_vjp_Inputs ov_in{};
            ov_in.bar_pair_energy = &bar_one;
            ov_in.exchange = oin.exchange;
            ov_in.fit_i = oin.fit_i;
            ov_in.fit_j = oin.fit_j;
            ov_in.fock = oin.fock;
            ov_in.metric_double_commutator = oin.metric_double_commutator;
            ov_in.metric_f12 = oin.metric_f12;
            ov_in.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
            ov_in.metric_f12_squared = oin.metric_f12_squared;
            ov_in.raw_coulomb_j = oin.raw_coulomb_j;
            ov_in.raw_double_commutator_i = oin.raw_double_commutator_i;
            ov_in.raw_double_commutator_j = oin.raw_double_commutator_j;
            ov_in.raw_f12_i = oin.raw_f12_i;
            ov_in.raw_f12_j = oin.raw_f12_j;
            ov_in.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
            ov_in.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
            ov_in.raw_f12_squared_i = oin.raw_f12_squared_i;
            ov_in.raw_f12_squared_j = oin.raw_f12_squared_j;
            ov_in.select_i = oin.select_i;
            ov_in.select_j = oin.select_j;
            const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
                n_occ_full, n_vir, n_cabs, n_aux, ov_in, pair_arena.data(), pair_arena.size(),
                &dispatch_ccsd_pair_gemm);
            total_work +=
                pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
            add_vec(mp2_f12_cot->bar_fock, ovo.bar_fock);
            add_vec(mp2_f12_cot->bar_exchange, ovo.bar_exchange);
            add_occ_slice(mp2_f12_cot->bar_fit_corr, i_full, ovo.bar_fit_i);
            add_occ_slice(mp2_f12_cot->bar_fit_corr, j_full, ovo.bar_fit_j);
            add_occ_slice(mp2_f12_cot->bar_raw_coul_corr, j_full, ovo.bar_raw_coulomb_j);
            add_occ_slice(mp2_f12_cot->bar_raw_f12, i_full, ovo.bar_raw_f12_i);
            add_occ_slice(mp2_f12_cot->bar_raw_f12, j_full, ovo.bar_raw_f12_j);
            add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, i_full, ovo.bar_raw_f12_squared_i);
            add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, j_full, ovo.bar_raw_f12_squared_j);
            add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, i_full, ovo.bar_raw_f12_over_coulomb_i);
            add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, j_full, ovo.bar_raw_f12_over_coulomb_j);
            add_occ_slice(mp2_f12_cot->bar_raw_comm, i_full, ovo.bar_raw_double_commutator_i);
            add_occ_slice(mp2_f12_cot->bar_raw_comm, j_full, ovo.bar_raw_double_commutator_j);
            add_vec(mp2_f12_cot->bar_metric_f12, ovo.bar_metric_f12);
            add_vec(mp2_f12_cot->bar_metric_f12_sq, ovo.bar_metric_f12_squared);
            add_vec(mp2_f12_cot->bar_metric_f12_over_r, ovo.bar_metric_f12_over_coulomb);
            add_vec(mp2_f12_cot->bar_metric_comm, ovo.bar_metric_double_commutator);
          }
        }

        if (ccsd_f12_coupling) {
          const auto gem_obs = build_robust_df_pair_matrix(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
              state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
              state.metric_f12, plan);
          const auto fg_obs = build_robust_df_pair_matrix(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
              state.fit_by_occ[j_full], state.raw_f12_over_coulomb_by_occ[i_full],
              state.raw_f12_over_coulomb_by_occ[j_full], state.metric_f12_over_coulomb, plan);
#if GENERATIVEQC_HAS_CUDA
          if (cuda_v_eval) {
            std::vector<double> v_full;
            cuda_v_eval->eval_full(gem_obs, fg_obs, v_full, total_work);
            auto slice_block = [&](const std::vector<std::size_t>& lidx,
                                   const std::vector<std::size_t>& ridx) {
              std::vector<double> blk(lidx.size() * ridx.size(), 0.0);
              for (std::size_t a = 0; a < lidx.size(); ++a) {
                const std::size_t u = lidx[a];
                for (std::size_t b = 0; b < ridx.size(); ++b) {
                  blk[a * ridx.size() + b] = v_full[u * n_mo_full + ridx[b]];
                }
              }
              return blk;
            };
            v_vv_raw[i * n_occ + j] = slice_block(vir_full, vir_full);
            v_vo_raw[i * n_occ + j] = slice_block(vir_full, active_occ);
            v_ov_raw[i * n_occ + j] = slice_block(active_occ, vir_full);
          } else
#endif
          {
            v_vv_raw[i * n_occ + j] = eval_projected_v_block(gem_obs, fg_obs, vir_full, vir_full);
            v_vo_raw[i * n_occ + j] = eval_projected_v_block(gem_obs, fg_obs, vir_full, active_occ);
            v_ov_raw[i * n_occ + j] = eval_projected_v_block(gem_obs, fg_obs, active_occ, vir_full);
          }
        }
      }
    }
  }

  // 4. Solve closed-shell DF-RCCSD / DF-CCSD-F12b amplitudes over the active MO space using
  // 100% compiler-owned AOT kernels (`df_rccsd_core_primal`, `generated::df::run_virtual_cpu`,
  // and `cc_pair_generated::run_f12_pair_res_{diag,offdiag}_cpu`).
  const std::size_t ov = n_occ * n_vir;
  const auto df_g =
      build_rccsd_df_integrals(active_occ, n_occ_full, n_vir, n_aux, n_ri, fock_ri, b_mo, plan);
  const auto& b_ov = df_g.b_ov;
  const auto& bare_ovov = df_g.ovov;

#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<detail::RhfCcsdCudaEngine> cuda_engine;
  if (cuda_device_id >= 0) {
    detail::RccsdDfIntegralsView view{};
    view.n_occ = df_g.n_occ;
    view.n_vir = df_g.n_vir;
    view.n_aux = df_g.n_aux;
    view.foo = df_g.foo;
    view.fov = df_g.fov;
    view.fvv = df_g.fvv;
    view.oooo = df_g.oooo;
    view.oovv = df_g.oovv;
    view.ovoo = df_g.ovoo;
    view.ovov = df_g.ovov;
    view.ovvo = df_g.ovvo;
    view.b_oo = df_g.b_oo;
    view.b_ov = df_g.b_ov;
    view.b_vv = df_g.b_vv;
    cuda_engine = std::make_unique<detail::RhfCcsdCudaEngine>(
        cuda_device_id, view, options.mp2_f12.device_memory_budget_bytes);
  }
#else
  (void)cuda_device_id;
#endif
  auto eval_rccsd_res = [&](const std::vector<double>& t1_in, const std::vector<double>& t2_in,
                            double& e_out, std::vector<double>& r1_out,
                            std::vector<double>& r2_out) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      cuda_engine->eval_residuals(t1_in, t2_in, e_out, r1_out, r2_out, total_work);
      return;
    }
#endif
    eval_rccsd_residuals_aot(df_g, t1_in, t2_in, options.ladder_aux_tile, e_out, r1_out, r2_out,
                             total_work);
  };
  auto eval_rccsd_vjp = [&](const std::vector<double>& t1_in, const std::vector<double>& t2_in,
                            double bar_e, std::span<const double> br1, std::span<const double> br2,
                            std::span<double> bt1_out, std::span<double> bt2_out,
                            MolecularF12RiCotangents* cot_ptr) {
    F12ProfileScope profile(cot_ptr ? "rhf_ccsd_param_vjp" : "rhf_ccsd_amp_vjp",
                            cuda_device_id >= 0);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      cuda_engine->eval_residual_vjp(t1_in, t2_in, bar_e, br1, br2, bt1_out, bt2_out, cot_ptr,
                                     active_occ, n_occ_full, n_mo_full, n_ri, plan, total_work);
      return;
    }
#endif
    rccsd_residual_vjp_aot(df_g, t1_in, t2_in, bar_e, br1, br2, bt1_out, bt2_out, cot_ptr,
                           active_occ, n_occ_full, n_mo_full, n_ri, plan, total_work);
  };

  std::vector<double> t1(ov, 0.0);
  std::vector<double> t2(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double denom = (eps_occ[i] + eps_occ[j]) - (eps_vir[a] + eps_vir[b]);
          const double num = bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)] +
                             (ccsd_f12_coupling ? c_sp[(i * n_occ + j) * vv + a * n_vir + b] : 0.0);
          t2[(i * n_occ + j) * vv + a * n_vir + b] = num / denom;
        }
      }
    }
  }
  detail::symmetrize_rhf_doubles(n_occ, n_vir, t2);

  namespace ccpair_aot = generativeqc::f12::cc_pair_generated;
  std::vector<double> cc_pair_arena(
      ccsd_f12_coupling
          ? std::max({ccpair_aot::f12_pair_res_diag_arena_elements(n_occ, n_vir),
                      ccpair_aot::f12_pair_res_offdiag_arena_elements(n_occ, n_vir),
                      ccpair_aot::f12_pair_res_diag_vjp_arena_elements(n_occ, n_vir),
                      ccpair_aot::f12_pair_res_offdiag_vjp_arena_elements(n_occ, n_vir),
                      ccpair_aot::f12b_back_coupling_arena_elements(n_occ, n_vir),
                      ccpair_aot::f12b_back_coupling_vjp_arena_elements(n_occ, n_vir)})
          : 0,
      0.0);
  std::vector<double> act_sel_m(n_occ, 0.0), act_sel_n(n_occ, 0.0);

  detail::DiisGram gram;
  std::vector<std::vector<double>> diis_vecs;
  std::vector<std::vector<double>> diis_errs;

  const double amp_tol = std::min(options.amplitude_tolerance, 1.0e-11);
  const double eng_tol = std::min(options.energy_tolerance, 1.0e-12);
  // The DIIS energy change only monitors conventional CCSD. The F12b
  // back-coupling and triples functional are evaluated after this solve,
  // so certify the full residual too, independent of the tensor size.
  constexpr double kResidualL2Limit = 1.0e-12;

  double prev_cc_e = std::numeric_limits<double>::quiet_NaN();
  double e_cc_conv = 0.0;
  double final_res_norm = 0.0;
  std::size_t iters_done = 0;
  bool converged = false;

  // Optional FP32 auxiliary warm-start before exact FP64 DIIS polishing to full tolerance.
  bool in_fp32_warmup = false;
  std::vector<double> t2_init_backup;
#if GENERATIVEQC_HAS_CUDA
  const bool disable_fp32_ccsd = (std::getenv("GQC_F12_DISABLE_CCSD_FP32") != nullptr &&
                                  std::getenv("GQC_F12_DISABLE_CCSD_FP32")[0] == '1');
  if (!disable_fp32_ccsd && cuda_engine && n_vir >= 32 && df_g.n_aux >= 48) {
    in_fp32_warmup = true;
    t2_init_backup = t2;
  }
#endif
  std::size_t fp32_iters = 0;
  std::size_t fp32_delta_iters = 0;
  std::size_t fp64_iters = 0;
  std::size_t fp32_stall_count = 0;
  double best_fp32_res = std::numeric_limits<double>::infinity();
  std::vector<double> best_fp32_t1, best_fp32_t2;
  constexpr std::size_t kMaxFp32WarmupIters = 36;
  detail::AnchoredDeltaPolicy delta_policy;
  detail::ForwardCcsdRescuePolicy rescue_policy;
  std::vector<double> best_fp64_t1, best_fp64_t2;
#if GENERATIVEQC_HAS_CUDA
  const bool fp32_delta_eligible =
      !disable_fp32_ccsd && static_cast<bool>(cuda_engine) && n_vir >= 32 && df_g.n_aux >= 48;
#else
  const bool fp32_delta_eligible = false;
#endif

  auto rollback_to_best_fp64 = [&]() {
    gram = {};
    diis_vecs.clear();
    diis_errs.clear();
    prev_cc_e = std::numeric_limits<double>::quiet_NaN();
    if (!best_fp64_t1.empty() && !best_fp64_t2.empty()) {
      t1 = best_fp64_t1;
      t2 = best_fp64_t2;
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
    prev_cc_e = std::numeric_limits<double>::quiet_NaN();
    if (rollback) {
      std::fill(t1.begin(), t1.end(), 0.0);
      t2 = t2_init_backup;
    } else if (!best_fp32_t1.empty() && !best_fp32_t2.empty()) {
      t1 = std::move(best_fp32_t1);
      t2 = std::move(best_fp32_t2);
    }
    best_fp32_t1.clear();
    best_fp32_t1.shrink_to_fit();
    best_fp32_t2.clear();
    best_fp32_t2.shrink_to_fit();
    t2_init_backup.clear();
    t2_init_backup.shrink_to_fit();
  };

  // Each conventional evaluation overwrites both residuals before the F12 pair additions.
  for (std::vector<double> r1, r2;
       fp64_iters < rescue_policy.effective_max_iterations(options.max_iterations) ||
       delta_policy.certify_fp64_next;) {
    bool ran_fp32 = false;
    bool ran_fp32_delta = false;
#if GENERATIVEQC_HAS_CUDA
    if (in_fp32_warmup && cuda_engine) {
      F12ProfileScope prof_cc32("ccsd_core_res_fp32", true);
      try {
        ran_fp32 = cuda_engine->eval_residuals_fp32_virtual(t1, t2, e_cc_conv, r1, r2, total_work);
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
      F12ProfileScope prof_cc_delta("ccsd_core_res_fp32_delta", true);
      ran_fp32_delta = delta_policy.run_device_delta(
          [&]() {
            return cuda_engine->eval_residuals_fp32_delta_anchored(t1, t2, e_cc_conv, r1, r2,
                                                                   total_work);
          },
          rollback_to_best_fp64, fp32_iters, fp32_delta_iters);
    }
#endif
    if (!ran_fp32 && !ran_fp32_delta) {
      F12ProfileScope prof_cc("ccsd_core_res", cuda_device_id >= 0);
      detail::symmetrize_rhf_doubles(n_occ, n_vir, t2);
      eval_rccsd_res(t1, t2, e_cc_conv, r1, r2);
    }

    if (ccsd_f12_coupling) {
      F12ProfileScope prof_pr("ccsd_f12_pair_res_cpu");
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
        act_sel_m[i] = 1.0;
        ccpair_aot::f12_pair_res_diag_Inputs din{};
        din.fock_coupling_vv = c_raw[i * n_occ + i].data();
        din.select_m = act_sel_m.data();
        din.t1 = t1.data();
        din.v_ov = v_ov_raw[i * n_occ + i].data();
        din.v_vo = v_vo_raw[i * n_occ + i].data();
        din.v_vv = v_vv_raw[i * n_occ + i].data();
        const auto dout = ccpair_aot::run_f12_pair_res_diag_cpu(
            n_occ, n_vir, din, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
        total_work += ccpair_aot::f12_pair_res_diag_contraction_work(n_occ, n_vir);
        for (std::size_t a = 0; a < n_vir; ++a) r1[i * n_vir + a] += dout.singles_m[a];
        for (std::size_t a = 0; a < n_vir; ++a) {
          r2[(i * n_occ + i) * vv + a * n_vir + a] += dout.doubles_mn[a * n_vir + a];
          for (std::size_t b = a + 1; b < n_vir; ++b) {
            const double dval =
                0.5 * (dout.doubles_mn[a * n_vir + b] + dout.doubles_mn[b * n_vir + a]);
            r2[(i * n_occ + i) * vv + a * n_vir + b] += dval;
            r2[(i * n_occ + i) * vv + b * n_vir + a] += dval;
          }
        }

        for (std::size_t j = i + 1; j < n_occ; ++j) {
          std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
          act_sel_n[j] = 1.0;
          ccpair_aot::f12_pair_res_offdiag_Inputs oin{};
          oin.fock_coupling_vv = c_raw[i * n_occ + j].data();
          oin.select_m = act_sel_m.data();
          oin.select_n = act_sel_n.data();
          oin.t1 = t1.data();
          oin.v_ov = v_ov_raw[i * n_occ + j].data();
          oin.v_vo = v_vo_raw[i * n_occ + j].data();
          oin.v_vv = v_vv_raw[i * n_occ + j].data();
          const auto oout = ccpair_aot::run_f12_pair_res_offdiag_cpu(
              n_occ, n_vir, oin, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
          total_work += ccpair_aot::f12_pair_res_offdiag_contraction_work(n_occ, n_vir);
          for (std::size_t a = 0; a < n_vir; ++a) {
            r1[i * n_vir + a] += oout.singles_m[a];
            r1[j * n_vir + a] += oout.singles_n[a];
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double dval = oout.doubles_mn[a * n_vir + b];
              r2[(i * n_occ + j) * vv + a * n_vir + b] += dval;
              r2[(j * n_occ + i) * vv + b * n_vir + a] += dval;
            }
          }
        }
      }
    }

    double res_sq = 0.0;
    for (double r : r1) res_sq += r * r;
    for (double r : r2) res_sq += r * r;

    const double res_l2 = std::sqrt(res_sq);
    final_res_norm = std::sqrt(res_sq / static_cast<double>(ov + oo * vv));
    const double delta_e = std::isfinite(prev_cc_e) ? std::abs(e_cc_conv - prev_cc_e) : 1.0;
    const bool primal_ready =
        final_res_norm < amp_tol && delta_e < eng_tol && res_l2 < kResidualL2Limit;
    if (ran_fp32 || ran_fp32_delta) {
      ++fp32_iters;
      if (ran_fp32_delta) ++fp32_delta_iters;
    } else {
      ++fp64_iters;
    }
    iters_done = fp32_iters + fp64_iters;

    if (ran_fp32_delta) {
      const auto delta_obs = delta_policy.observe_delta(e_cc_conv, res_l2, primal_ready);
      if (!delta_obs.accepted) {
        if (delta_obs.rollback_to_best) {
          rollback_to_best_fp64();
        }
        continue;
      }
      prev_cc_e = e_cc_conv;
      if (primal_ready) {
        // Certify exact convergence on the very next iteration with full FP64 eval_residuals.
        continue;
      }
    } else if (ran_fp32) {
      prev_cc_e = e_cc_conv;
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
        best_fp32_t1 = t1;
        best_fp32_t2 = t2;
      } else {
        ++fp32_stall_count;
      }
      // Track scale-invariant L2 norm during FP32 warm-start (RMS shrinks as 1/sqrt(O^2 V^2) and
      // would prematurely exit FP32 on large systems like C6H8/CH2O3 at ||r||_2 ~ 1e-3).
      const bool hit_floor = (res_l2 < 5.0e-6) || (res_l2 < 2.0e-4 && fp32_stall_count >= 3) ||
                             (fp32_stall_count >= 5) || (fp32_iters >= kMaxFp32WarmupIters) ||
                             (fp32_iters >= 12 && res_l2 > 10.0 * best_fp32_res);
      if (hit_floor) {
        // Hand the DIIS-extrapolated amplitudes directly to exact FP64 DIIS without a raw
        // undamped Jacobi perturbation that could degrade convergence.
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
      if (fp64_obs.snapshot_best && fp32_delta_eligible && !primal_ready) {
        best_fp64_t1 = t1;
        best_fp64_t2 = t2;
      }
      prev_cc_e = e_cc_conv;
      if (primal_ready) {
        detail::symmetrize_rhf_doubles(n_occ, n_vir, t2);
        const char* diag = std::getenv("GQC_F12_DIAG_FOCK_SKEW");
        if (diag != nullptr && diag[0] == '1') {
          std::fprintf(stderr,
                       "[F12_PB_DIAG RHF] n_occ=%zu n_vir=%zu fp64_iters=%zu "
                       "fp32_iters=%zu primal_l2=%.12e delta_e=%.12e rms=%.12e\n",
                       n_occ, n_vir, fp64_iters, fp32_iters, res_l2, delta_e, final_res_norm);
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

    // Every path from here appends one complete DIIS pair. Reuse the evicted pair even
    // when overshoot rescue subsequently discards the rest of the history.
    std::vector<double> step, state_vec;
    if (diis_vecs.size() == detail::DiisGram::capacity) {
      gram.discard_oldest();
      state_vec = std::move(diis_vecs.front());
      step = std::move(diis_errs.front());
      diis_vecs.erase(diis_vecs.begin());
      diis_errs.erase(diis_errs.begin());
    }
    step.resize(ov + oo * vv);
    double max_abs_dt = 0.0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        const std::size_t ia = i * n_vir + a;
        const double dt = rescue_policy.preconditioned_step(r1[ia], eps_occ[i] - eps_vir[a],
                                                            /*is_doubles=*/false);
        step[ia] = dt;
        (void)core::update_finite_max_abs(max_abs_dt, dt);
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
            const double dt = rescue_policy.preconditioned_step(
                r2[ijab], (eps_occ[i] + eps_occ[j]) - (eps_vir[a] + eps_vir[b]),
                /*is_doubles=*/true);
            step[ov + ijab] = dt;
            (void)core::update_finite_max_abs(max_abs_dt, dt);
          }
        }
      }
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
    for (std::size_t k = 0; k < ov; ++k) t1[k] += step[k];
    for (std::size_t k = 0; k < oo * vv; ++k) t2[k] += step[ov + k];

    state_vec.clear();
    state_vec.reserve(ov + oo * vv);
    state_vec.insert(state_vec.end(), t1.begin(), t1.end());
    state_vec.insert(state_vec.end(), t2.begin(), t2.end());
    diis_vecs.push_back(std::move(state_vec));
    diis_errs.push_back(std::move(step));

    gram.update(diis_errs, diis_errs.size() - 1);
    std::vector<double> diis_weights;
    if (detail::solve_guarded_pulay_diis(
            gram, diis_vecs, diis_errs, rescue_policy.use_guarded_diis(), solve_linear_system,
            diis_weights, detail::ForwardCcsdRescuePolicy::kMaxWeightL1)) {
      std::fill(t1.begin(), t1.end(), 0.0);
      std::fill(t2.begin(), t2.end(), 0.0);
      for (std::size_t p = 0; p < diis_weights.size(); ++p) {
        const double w = diis_weights[p];
        for (std::size_t k = 0; k < ov; ++k) t1[k] += w * diis_vecs[p][k];
        for (std::size_t k = 0; k < oo * vv; ++k) t2[k] += w * diis_vecs[p][ov + k];
      }
    }
  }
  diis_vecs.clear();
  diis_errs.clear();
  best_fp64_t1.clear();
  best_fp64_t1.shrink_to_fit();
  best_fp64_t2.clear();
  best_fp64_t2.shrink_to_fit();
#if GENERATIVEQC_HAS_CUDA
  if (cuda_engine) cuda_engine->release_fp32_cache();
#endif
  if (!converged) {
    throw std::runtime_error("closed-shell DF-CCSD-F12b failed to converge within max_iterations");
  }

  // 5. Final CCSD-F12b correlation energy and direct amplitude/integral gradients via compiler
  // AOT kernels (`df_rccsd_core_rhs`, `f12b_back_coupling`, `f12b_back_coupling_vjp`).
  double e_c_couple = 0.0;
  double e_v_s_couple = 0.0;
  std::vector<double> grad_t1_cc(ov, 0.0);
  std::vector<double> grad_t2_cc(oo * vv, 0.0);
  std::vector<std::vector<double>> bar_c_raw_cc = bar_c_raw_from_mp2;
  std::vector<std::vector<double>> bar_v_vv_raw_cc(oo);
  std::vector<std::vector<double>> bar_v_vo_raw_cc(oo);
  std::vector<std::vector<double>> bar_v_ov_raw_cc(oo);
  if (compute_forces) {
    for (std::size_t i = 0; i < n_occ; ++i)
      for (std::size_t j = i; j < n_occ; ++j) {
        bar_v_vv_raw_cc[i * n_occ + j].assign(vv, 0.0);
        bar_v_vo_raw_cc[i * n_occ + j].assign(n_vir * n_occ, 0.0);
        bar_v_ov_raw_cc[i * n_occ + j].assign(n_occ * n_vir, 0.0);
      }
    const std::vector<double> zero_r1(ov, 0.0), zero_r2(oo * vv, 0.0);
    eval_rccsd_vjp(t1, t2, 1.0, zero_r1, zero_r2, grad_t1_cc, grad_t2_cc, &(*delta_cc_cot));
  }
  if (ccsd_f12_coupling) {
    // Evaluate pair-local F12b back-coupling with o_eff=1 (diagonal) / o_eff=2 (off-diagonal)
    // so both the forward energy and reverse-mode VJP/scatter scale as O(O^2 V^2) instead of
    // O(O^4 V^2) while reusing the exact compiler-owned ccpair_aot kernels.
    std::vector<double> t1_1(n_vir, 0.0), v_ov_1(n_vir, 0.0), v_vo_1(n_vir, 0.0);
    std::vector<double> t1_2(2 * n_vir, 0.0), t2_2(4 * vv, 0.0), v_ov_2(2 * n_vir, 0.0),
        v_vo_2(2 * n_vir, 0.0);
    const std::array<double, 1> bar_bc_1{0.5};
    const std::array<double, 4> bar_bc_2{0.0, 1.25, -0.25, 0.0};
    for (std::size_t i = 0; i < n_occ; ++i) {
      // Diagonal pair (i, i): weight 1/2.
      for (std::size_t ab = 0; ab < vv; ++ab) {
        const double t2v = t2[(i * n_occ + i) * vv + ab];
        const double cv = c_raw[i * n_occ + i][ab];
        e_c_couple += 0.5 * t2v * cv;
        if (compute_forces) {
          bar_c_raw_cc[i * n_occ + i][ab] += 0.5 * t2v;
          grad_t2_cc[(i * n_occ + i) * vv + ab] += 0.5 * cv;
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        t1_1[a] = t1[i * n_vir + a];
        v_ov_1[a] = v_ov_raw[i * n_occ + i][i * n_vir + a];
        v_vo_1[a] = v_vo_raw[i * n_occ + i][a * n_occ + i];
      }
      ccpair_aot::f12b_back_coupling_Inputs bcin{};
      bcin.t1 = t1_1.data();
      bcin.t2 = t2.data() + (i * n_occ + i) * vv;
      bcin.v_ov = v_ov_1.data();
      bcin.v_vo = v_vo_1.data();
      bcin.v_vv = v_vv_raw[i * n_occ + i].data();
      const auto bcout = ccpair_aot::run_f12b_back_coupling_cpu(
          1, n_vir, bcin, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
      total_work += ccpair_aot::f12b_back_coupling_contraction_work(1, n_vir);
      e_v_s_couple += 0.5 * bcout.back_coupling[0];
      if (compute_forces) {
        ccpair_aot::f12b_back_coupling_vjp_Inputs vin{};
        vin.bar_back_coupling = bar_bc_1.data();
        vin.t1 = t1_1.data();
        vin.t2 = t2.data() + (i * n_occ + i) * vv;
        vin.v_ov = v_ov_1.data();
        vin.v_vo = v_vo_1.data();
        vin.v_vv = v_vv_raw[i * n_occ + i].data();
        const auto vout = ccpair_aot::run_f12b_back_coupling_vjp_cpu(
            1, n_vir, vin, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
        total_work += ccpair_aot::f12b_back_coupling_vjp_contraction_work(1, n_vir);
        for (std::size_t a = 0; a < n_vir; ++a) {
          grad_t1_cc[i * n_vir + a] += vout.bar_t1[a];
          bar_v_vo_raw_cc[i * n_occ + i][a * n_occ + i] += vout.bar_v_vo[a];
          bar_v_ov_raw_cc[i * n_occ + i][i * n_vir + a] += vout.bar_v_ov[a];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            grad_t2_cc[(i * n_occ + i) * vv + a * n_vir + b] +=
                0.5 * (vout.bar_t2[a * n_vir + b] + vout.bar_t2[b * n_vir + a]);
          }
        }
        for (std::size_t k = 0; k < vv; ++k) bar_v_vv_raw_cc[i * n_occ + i][k] += vout.bar_v_vv[k];
      }

      for (std::size_t j = i + 1; j < n_occ; ++j) {
        // Off-diagonal unordered pair (i < j): both (i,j) and (j,i) -> weights (5/4, -1/4).
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ab = a * n_vir + b;
            const std::size_t ba = b * n_vir + a;
            const double t2_ab = t2[(i * n_occ + j) * vv + ab];
            const double t2_ba = t2[(i * n_occ + j) * vv + ba];
            const double cv = c_raw[i * n_occ + j][ab];
            const double w_t2 = 1.25 * t2_ab - 0.25 * t2_ba;
            e_c_couple += cv * w_t2;
            if (compute_forces) {
              bar_c_raw_cc[i * n_occ + j][ab] += w_t2;
              const double gval = 0.625 * cv - 0.125 * c_raw[i * n_occ + j][ba];
              grad_t2_cc[(i * n_occ + j) * vv + ab] += gval;
              grad_t2_cc[(j * n_occ + i) * vv + ba] += gval;
            }
          }
        }
        const std::array<std::size_t, 2> loc{i, j};
        for (std::size_t p = 0; p < 2; ++p) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            t1_2[p * n_vir + a] = t1[loc[p] * n_vir + a];
            v_ov_2[p * n_vir + a] = v_ov_raw[i * n_occ + j][loc[p] * n_vir + a];
            v_vo_2[a * 2 + p] = v_vo_raw[i * n_occ + j][a * n_occ + loc[p]];
          }
        }
        std::copy_n(t2.data() + (i * n_occ + j) * vv, vv, t2_2.data() + 1 * vv);
        std::copy_n(t2.data() + (j * n_occ + i) * vv, vv, t2_2.data() + 2 * vv);
        ccpair_aot::f12b_back_coupling_Inputs obcin{};
        obcin.t1 = t1_2.data();
        obcin.t2 = t2_2.data();
        obcin.v_ov = v_ov_2.data();
        obcin.v_vo = v_vo_2.data();
        obcin.v_vv = v_vv_raw[i * n_occ + j].data();
        const auto obcout = ccpair_aot::run_f12b_back_coupling_cpu(
            2, n_vir, obcin, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
        total_work += ccpair_aot::f12b_back_coupling_contraction_work(2, n_vir);
        e_v_s_couple += 1.25 * obcout.back_coupling[1] - 0.25 * obcout.back_coupling[2];
        if (compute_forces) {
          ccpair_aot::f12b_back_coupling_vjp_Inputs vin{};
          vin.bar_back_coupling = bar_bc_2.data();
          vin.t1 = t1_2.data();
          vin.t2 = t2_2.data();
          vin.v_ov = v_ov_2.data();
          vin.v_vo = v_vo_2.data();
          vin.v_vv = v_vv_raw[i * n_occ + j].data();
          const auto vout = ccpair_aot::run_f12b_back_coupling_vjp_cpu(
              2, n_vir, vin, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
          total_work += ccpair_aot::f12b_back_coupling_vjp_contraction_work(2, n_vir);
          for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              grad_t1_cc[loc[p] * n_vir + a] += vout.bar_t1[p * n_vir + a];
              bar_v_vo_raw_cc[i * n_occ + j][a * n_occ + loc[p]] += vout.bar_v_vo[a * 2 + p];
              bar_v_ov_raw_cc[i * n_occ + j][loc[p] * n_vir + a] += vout.bar_v_ov[p * n_vir + a];
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ab = a * n_vir + b;
              const std::size_t ba = b * n_vir + a;
              const double sym = 0.5 * (vout.bar_t2[1 * vv + ab] + vout.bar_t2[2 * vv + ba]);
              grad_t2_cc[(i * n_occ + j) * vv + ab] += sym;
              grad_t2_cc[(j * n_occ + i) * vv + ba] += sym;
            }
          }
          for (std::size_t k = 0; k < vv; ++k)
            bar_v_vv_raw_cc[i * n_occ + j][k] += vout.bar_v_vv[k];
        }
      }
    }
  }
  const double e_cc_f12b = ccsd_f12_coupling
                               ? (e_cc_conv + f12_uncoupled_energy + e_c_couple + e_v_s_couple)
                               : e_cc_conv;
  const double e_mp2_ref = ccsd_f12_coupling ? (mp2_energy + mp2_f12_energy) : mp2_energy;

  // 6. Optional perturbative triples: ConventionalT, TPlus (F12-coupled or conventional
  // amplitudes), or energy-only Köhn (T)-F12 (#3202, #3602).
  // When F12 is disabled, TPlus reduces identically to ConventionalT (no MP2-F12 scaling).
  const F12TriplesModel effective_triples_model =
      (!options.enable_f12 && options.triples_model == F12TriplesModel::TPlus)
          ? F12TriplesModel::ConventionalT
          : options.triples_model;
  const bool run_tplus_scaling =
      (effective_triples_model == F12TriplesModel::TPlus ||
       effective_triples_model == F12TriplesModel::TPlusConventionalAmplitudes);
  F12EffectiveTriplesModel effective_triples_report = F12EffectiveTriplesModel::None;
  if (effective_triples_model == F12TriplesModel::ConventionalT) {
    effective_triples_report = F12EffectiveTriplesModel::ConventionalT;
  } else if (effective_triples_model == F12TriplesModel::TPlus) {
    effective_triples_report = F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes;
  } else if (effective_triples_model == F12TriplesModel::TPlusConventionalAmplitudes) {
    effective_triples_report = F12EffectiveTriplesModel::TPlusConventionalAmplitudes;
  } else if (effective_triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    // When F12 is disabled, the Köhn evaluator falls back to zero-CABS conventional (T).
    effective_triples_report = options.enable_f12 ? F12EffectiveTriplesModel::KohnTf12EnergyOnly
                                                  : F12EffectiveTriplesModel::ConventionalT;
  }
  double e_t_conv = 0.0;
  double e_triples = 0.0;
  double kohn_vir_energy = 0.0;
  double kohn_cabs_energy = 0.0;
  std::string kohn_truncation;
  std::vector<double> tplus_triples_occ_out;
  std::vector<double> tplus_scales_out;
  std::vector<double> grad_t1_t;
  std::vector<double> grad_t2_t;
  std::optional<MolecularF12RiCotangents> triples_cot;
  const auto& b_oo = df_g.b_oo;
  const auto& b_vv = df_g.b_vv;
  std::vector<double> v_ooov_raw;
  if (effective_triples_model != F12TriplesModel::None) {
    F12ProfileScope prof_t("triples_total", cuda_device_id >= 0);
    v_ooov_raw.assign(oo * ov, 0.0);
    tensor::cpu_gemm('T', 'N', oo, ov, n_aux, b_oo.data(), b_ov.data(), v_ooov_raw.data(), 1.0, 0.0,
                     plan);

    if (effective_triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
      // Build single-copy v_vvvo only when energy-only Köhn (T)-F12 is explicitly requested.
      std::vector<double> v_vvvo(vv * n_vir * n_occ, 0.0);
      {
        std::vector<double> b_ov_i(n_aux * n_vir, 0.0);
        std::vector<double> v_slab(n_vir * vv, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t p = 0; p < n_aux; ++p) {
            std::copy_n(b_ov.data() + p * ov + i * n_vir, n_vir, b_ov_i.data() + p * n_vir);
          }
          tensor::cpu_gemm('T', 'N', n_vir, vv, n_aux, b_ov_i.data(), b_vv.data(), v_slab.data(),
                           1.0, 0.0, plan);
          for (std::size_t cc = 0; cc < n_vir; ++cc) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                v_vvvo[((a * n_vir + b) * n_vir + cc) * n_occ + i] =
                    v_slab[(cc * n_vir + a) * n_vir + b];
              }
            }
          }
        }
      }
      // Truncated RHF singlet Köhn (T)-F12 (#3202, #3588 1.3a):
      // Canonicalize the CABS-CABS Fock block so CABS triples denominators are invariant under
      // arbitrary CABS orbital rotations and rigid 3D motions, then assemble both:
      //  (1) virtual-triples F12 coupling (f_virt_cabs * c_tilde -> Delta W_ijk^abc), and
      //  (2) 1-CABS-index excited triples (w_cabs, v_cabs -> E_cabs_ijk using v_vvvo * c_tilde,
      //      v_oooc * t2, v_ooov * c_tilde, and disconnected CABS/OBS singles).
      // Truncation note: omits (xd|ai)*t2, multi-CABS excitations, and X/B/Bh/Z2 intermediates of
      // Köhn's full 33-term extended-SP CCPT-R12; reported explicitly via kohn_tf12_truncation.
      const std::size_t n_cabs_eff = options.enable_f12 ? n_cabs : 0;
      std::vector<double> eps_cabs_canon(n_cabs_eff, 0.0);
      std::vector<double> f_virt_cabs;
      std::vector<double> c_tilde;
      std::vector<double> v_oooc;
      std::vector<double> v_ovoc;
      std::vector<double> t1_cabs;
      KohnTf12CabsTripleProvider cabs_triple_provider;
      if (n_cabs_eff > 0) {
        std::vector<double> f_cc(n_cabs_eff * n_cabs_eff, 0.0);
        for (std::size_t x = 0; x < n_cabs_eff; ++x) {
          for (std::size_t y = 0; y < n_cabs_eff; ++y) {
            f_cc[x * n_cabs_eff + y] = 0.5 * (fock_ri[(n_mo_full + x) * n_ri + (n_mo_full + y)] +
                                              fock_ri[(n_mo_full + y) * n_ri + (n_mo_full + x)]);
          }
        }
        const auto eig_cabs = tensor::cpu_symmetric_eigen(std::move(f_cc), n_cabs_eff, plan);
        eps_cabs_canon = eig_cabs.values;
        const auto& u_c = eig_cabs.vectors;  // [raw_x, canon_x]

        // Build raw CABS intermediates then rotate CABS axis x -> x' by u_c.
        std::vector<double> f_virt_cabs_raw(n_occ * vv * n_cabs_eff, 0.0);
        std::vector<double> c_tilde_raw(oo * n_cabs_eff * n_vir, 0.0);
        std::vector<double> v_oooc_raw(oo * n_occ * n_cabs_eff, 0.0);
        std::vector<double> v_ovoc_raw(ov * n_occ * n_cabs_eff, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t i_full = active_occ[i];
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo_full + (n_occ_full + a)) * n_mo_full +
                                      (n_occ_full + b)] *
                         state.fit_by_occ[i_full][p * n_ri + (n_mo_full + x)];
                }
                f_virt_cabs_raw[((i * n_vir + a) * n_vir + b) * n_cabs_eff + x] = acc;
              }
            }
          }
          for (std::size_t j = 0; j < n_occ; ++j) {
            const std::size_t j_full = active_occ[j];
            const auto f_xv = build_robust_df_pair_matrix(
                n_aux, n_ri, n_cabs_eff, n_mo_full, n_vir, n_occ_full, state.fit_by_occ[i_full],
                state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                state.raw_f12_by_occ[j_full], state.metric_f12, plan);
            const auto f_vx = build_robust_df_pair_matrix(
                n_aux, n_ri, n_vir, n_occ_full, n_cabs_eff, n_mo_full, state.fit_by_occ[i_full],
                state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                state.raw_f12_by_occ[j_full], state.metric_f12, plan);
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double val =
                    (i == j) ? (0.5 * f_xv[x * n_vir + a])
                             : (0.375 * f_xv[x * n_vir + a] + 0.125 * f_vx[a * n_cabs_eff + x]);
                c_tilde_raw[((i * n_occ + j) * n_cabs_eff + x) * n_vir + a] = val;
              }
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              const std::size_t k_full = active_occ[k];
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo_full + i_full) * n_mo_full + j_full] *
                         state.fit_by_occ[k_full][p * n_ri + (n_mo_full + x)];
                }
                v_oooc_raw[((i * n_occ + j) * n_occ + k) * n_cabs_eff + x] = acc;
              }
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t k = 0; k < n_occ; ++k) {
              const std::size_t k_full = active_occ[k];
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo_full + i_full) * n_mo_full + (n_occ_full + a)] *
                         state.fit_by_occ[k_full][p * n_ri + (n_mo_full + x)];
                }
                v_ovoc_raw[((i * n_vir + a) * n_occ + k) * n_cabs_eff + x] = acc;
              }
            }
          }
        }

        // Rotate CABS index into canonical CABS eigenframe.
        f_virt_cabs.assign(n_occ * vv * n_cabs_eff, 0.0);
        c_tilde.assign(oo * n_cabs_eff * n_vir, 0.0);
        v_oooc.assign(oo * n_occ * n_cabs_eff, 0.0);
        v_ovoc.assign(ov * n_occ * n_cabs_eff, 0.0);
        t1_cabs.assign(n_occ * n_cabs_eff, 0.0);
        const std::size_t n_ext_cabs = n_vir + n_cabs_eff;
        for (std::size_t row = 0; row < n_occ * vv; ++row) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += f_virt_cabs_raw[row * n_cabs_eff + x] * u_c[x * n_cabs_eff + xc];
            }
            f_virt_cabs[row * n_cabs_eff + xc] = s;
          }
        }
        for (std::size_t ij = 0; ij < oo; ++ij) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              double s = 0.0;
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                s += c_tilde_raw[(ij * n_cabs_eff + x) * n_vir + a] * u_c[x * n_cabs_eff + xc];
              }
              c_tilde[(ij * n_cabs_eff + xc) * n_vir + a] = s;
            }
          }
        }
        for (std::size_t row = 0; row < oo * n_occ; ++row) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += v_oooc_raw[row * n_cabs_eff + x] * u_c[x * n_cabs_eff + xc];
            }
            v_oooc[row * n_cabs_eff + xc] = s;
          }
        }
        for (std::size_t row = 0; row < ov * n_occ; ++row) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += v_ovoc_raw[row * n_cabs_eff + x] * u_c[x * n_cabs_eff + xc];
            }
            v_ovoc[row * n_cabs_eff + xc] = s;
          }
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t i_full = active_occ[i];
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += cabs.amplitudes[i_full * n_ext_cabs + (n_vir + x)] * u_c[x * n_cabs_eff + xc];
            }
            t1_cabs[i * n_cabs_eff + xc] = s;
          }
        }

        // Stream 1-CABS-index excited triples one occupied triple (i, j, k) at a time with
        // O(n_vir^2 * n_cabs_eff) scratch instead of allocating full O(n_occ^3 * n_vir^2 * n_cabs):
        //   W_{ijk}^{abx} = sum_d [ (bd|ai) c_tilde[jk,x,d] + (ad|bj) c_tilde[ik,x,d] ]
        //                 - sum_l [ (lj|kx) t2[il,a,b] + (li|kx) t2[jl,b,a]
        //                         + (lj|kb) c_tilde[il,x,a] + (li|ka) c_tilde[jl,x,b] ]
        //   V_{ijk}^{abx} = W_{ijk}^{abx} + (ia|jb) t1_cabs[k,x]
        //                 + (ia|kx) t1[j,b] + (jb|kx) t1[i,a].
        cabs_triple_provider = [&](std::size_t i, std::size_t j, std::size_t k,
                                   std::span<double> w_slice, std::span<double> v_slice) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double g_iajb = bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double wv = 0.0;
                for (std::size_t d = 0; d < n_vir; ++d) {
                  wv += v_vvvo[((b * n_vir + d) * n_vir + a) * n_occ + i] *
                        c_tilde[((j * n_occ + k) * n_cabs_eff + x) * n_vir + d];
                  wv += v_vvvo[((a * n_vir + d) * n_vir + b) * n_occ + j] *
                        c_tilde[((i * n_occ + k) * n_cabs_eff + x) * n_vir + d];
                }
                for (std::size_t l = 0; l < n_occ; ++l) {
                  wv -= v_oooc[((l * n_occ + j) * n_occ + k) * n_cabs_eff + x] *
                        t2[(i * n_occ + l) * vv + a * n_vir + b];
                  wv -= v_oooc[((l * n_occ + i) * n_occ + k) * n_cabs_eff + x] *
                        t2[(j * n_occ + l) * vv + b * n_vir + a];
                  wv -= v_ooov_raw[(l * n_occ + j) * ov + (k * n_vir + b)] *
                        c_tilde[((i * n_occ + l) * n_cabs_eff + x) * n_vir + a];
                  wv -= v_ooov_raw[(l * n_occ + i) * ov + (k * n_vir + a)] *
                        c_tilde[((j * n_occ + l) * n_cabs_eff + x) * n_vir + b];
                }
                const double disc =
                    g_iajb * t1_cabs[k * n_cabs_eff + x] +
                    v_ovoc[((i * n_vir + a) * n_occ + k) * n_cabs_eff + x] * t1[j * n_vir + b] +
                    v_ovoc[((j * n_vir + b) * n_occ + k) * n_cabs_eff + x] * t1[i * n_vir + a];
                const std::size_t idx = (a * n_vir + b) * n_cabs_eff + x;
                w_slice[idx] = wv;
                v_slice[idx] = wv + disc;
              }
            }
          }
        };
      }
      const auto kohn = compute_kohn_tf12_energy_cpu(
          n_occ, n_vir, n_cabs_eff, eps_occ, eps_vir, eps_cabs_canon, t1, t2, bare_ovov, v_vvvo,
          v_ooov_raw, f_virt_cabs, c_tilde, {}, {}, true, false, plan, cabs_triple_provider);
      e_t_conv = kohn.conventional_triples_energy;
      e_triples = kohn.total_tf12_energy;
      kohn_vir_energy = kohn.f12_virtual_coupling_energy;
      kohn_cabs_energy = kohn.f12_cabs_triples_energy;
      kohn_truncation = kohn.truncation_name;
      total_work += kohn.contraction_work;
    } else {
      // Compiler-emitted BLAS-backed S3-symmetric RHF (T)/(T+) per-triple primal + VJP
      // (`generated_f12_rhf_triples_cpu.hpp`), evaluated over the ordered triangle i <= j <= k
      // with exact 1/3/6 multiplicity and ZERO full O(O V^3) allocation (#3602 §5.3):
      // per-occupied slabs v_p[a, b, d] = (pa|bd) = (B_ov[:, p, :])^T * B_vv are streamed on demand
      // in O(V^3) scratch and pulled back directly into bar_b_ov / bar_b_vv per occupied index.
      namespace t_aot = generativeqc::cc::rhf_triples_aot;
      const std::size_t vvv = vv * n_vir;
      std::vector<double> vo_oov(oo * ov, 0.0);
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t p = 0; p < n_occ; ++p) {
          for (std::size_t q = 0; q < n_occ; ++q) {
            for (std::size_t c = 0; c < n_vir; ++c) {
              vo_oov[((p * n_occ + q) * n_occ + l) * n_vir + c] =
                  v_ooov_raw[(l * n_occ + p) * ov + (q * n_vir + c)];
            }
          }
        }
      }
      std::vector<double> ovov_oo(oo * vv, 0.0);
      for (std::size_t p = 0; p < n_occ; ++p) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t q = 0; q < n_occ; ++q) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              ovov_oo[((p * n_occ + q) * n_vir + a) * n_vir + b] =
                  bare_ovov[(p * n_vir + a) * ov + (q * n_vir + b)];
            }
          }
        }
      }

      auto build_rhf_ovvv_slab = [&](std::size_t occ_idx, std::vector<double>& b_ov_p,
                                     std::vector<double>& v_slab) {
        for (std::size_t p = 0; p < n_aux; ++p) {
          std::copy_n(b_ov.data() + p * ov + occ_idx * n_vir, n_vir, b_ov_p.data() + p * n_vir);
        }
        tensor::cpu_gemm('T', 'N', n_vir, vv, n_aux, b_ov_p.data(), b_vv.data(), v_slab.data(), 1.0,
                         0.0, plan);
      };

      auto check_rhf_triple_denom = [&](double e_ijk) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t c = 0; c < n_vir; ++c) {
              const double denom = e_ijk - eps_vir[a] - eps_vir[b] - eps_vir[c];
              if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
                throw std::invalid_argument(
                    "singular or non-finite virtual triples energy denominator in ConventionalT");
              }
            }
          }
        }
      };

      std::vector<double> e_t_occ(n_occ, 0.0);
#if GENERATIVEQC_HAS_CUDA
      if (cuda_engine) {
        cuda_engine->eval_triples_primal(eps_occ, eps_vir, t1, t2, ovov_oo, vo_oov, e_t_occ,
                                         e_t_conv, total_work);
      } else
#endif
      {
        std::vector<double> t_arena(t_aot::rhf_triple_primal_arena_elements(n_occ, n_vir), 0.0);
        const std::size_t work_per_triple = t_aot::rhf_triple_primal_contraction_work(n_occ, n_vir);
        std::vector<double> b_ov_i(n_aux * n_vir, 0.0), b_ov_j(n_aux * n_vir, 0.0),
            b_ov_k(n_aux * n_vir, 0.0);
        std::vector<double> v_i(vvv, 0.0), v_j(vvv, 0.0), v_k(vvv, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          build_rhf_ovvv_slab(i, b_ov_i, v_i);
          for (std::size_t j = i; j < n_occ; ++j) {
            if (j != i) build_rhf_ovvv_slab(j, b_ov_j, v_j);
            const double* vj_ptr = (j == i) ? v_i.data() : v_j.data();
            for (std::size_t k = j; k < n_occ; ++k) {
              if (k != j) build_rhf_ovvv_slab(k, b_ov_k, v_k);
              const double* vk_ptr = (k == j) ? vj_ptr : v_k.data();
              const double mult = (i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0);
              const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
              check_rhf_triple_denom(e_ijk);
              t_aot::rhf_triple_primal_Inputs tin{};
              tin.e_ijk = &e_ijk;
              tin.eps_v = eps_vir.data();
              tin.ovov_ij = ovov_oo.data() + (i * n_occ + j) * vv;
              tin.ovov_ik = ovov_oo.data() + (i * n_occ + k) * vv;
              tin.ovov_jk = ovov_oo.data() + (j * n_occ + k) * vv;
              tin.t1_i = t1.data() + i * n_vir;
              tin.t1_j = t1.data() + j * n_vir;
              tin.t1_k = t1.data() + k * n_vir;
              tin.t2_i = t2.data() + i * n_occ * vv;
              tin.t2_j = t2.data() + j * n_occ * vv;
              tin.t2_k = t2.data() + k * n_occ * vv;
              tin.t2_ij = t2.data() + (i * n_occ + j) * vv;
              tin.t2_ik = t2.data() + (i * n_occ + k) * vv;
              tin.t2_ji = t2.data() + (j * n_occ + i) * vv;
              tin.t2_jk = t2.data() + (j * n_occ + k) * vv;
              tin.t2_ki = t2.data() + (k * n_occ + i) * vv;
              tin.t2_kj = t2.data() + (k * n_occ + j) * vv;
              tin.v_i = v_i.data();
              tin.v_j = vj_ptr;
              tin.v_k = vk_ptr;
              tin.vo_ij = vo_oov.data() + (i * n_occ + j) * ov;
              tin.vo_ik = vo_oov.data() + (i * n_occ + k) * ov;
              tin.vo_ji = vo_oov.data() + (j * n_occ + i) * ov;
              tin.vo_jk = vo_oov.data() + (j * n_occ + k) * ov;
              tin.vo_ki = vo_oov.data() + (k * n_occ + i) * ov;
              tin.vo_kj = vo_oov.data() + (k * n_occ + j) * ov;
              const auto tout = t_aot::run_rhf_triple_primal_cpu(
                  n_occ, n_vir, tin, t_arena.data(), t_arena.size(), &dispatch_ccsd_gemm);
              total_work += work_per_triple;
              const double contrib = mult * tout.e_triple[0];
              e_t_conv += contrib;
              e_t_occ[i] += contrib / 3.0;
              e_t_occ[j] += contrib / 3.0;
              e_t_occ[k] += contrib / 3.0;
            }
          }
        }
      }

      TPlusResult tplus_res{};
      tplus_triples_occ_out = e_t_occ;
      if (run_tplus_scaling) {
        tplus_res = compute_tplus_correction_cpu(e_mp2_occ, e_f12_occ, e_t_occ);
        e_triples = tplus_res.energy;
        tplus_scales_out = tplus_res.triples_cotangent;
        total_work += tplus_res.contraction_work;
      } else {
        e_triples = e_t_conv;
        tplus_scales_out.assign(n_occ, 1.0);
      }

      if (compute_forces) {
        grad_t1_t.assign(ov, 0.0);
        grad_t2_t.assign(oo * vv, 0.0);
        triples_cot.emplace(n_occ_full, n_ri, n_aux);
        triples_cot->bar_b_mo_corr.assign(n_aux * n_mo_full * n_mo_full, 0.0);
        if (options.enable_f12) {
          triples_cot->bar_fit_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
          triples_cot->bar_raw_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
        }

        std::vector<double> bar_ovov_oo(oo * vv, 0.0);
        std::vector<double> bar_vo_oov(oo * ov, 0.0);
        std::vector<double> bar_b_ov_t(n_aux * ov, 0.0);
        std::vector<double> bar_b_vv_t(n_aux * vv, 0.0);
        std::vector<double> bar_b_oo_t(n_aux * oo, 0.0);
#if GENERATIVEQC_HAS_CUDA
        if (cuda_engine) {
          std::span<const double> w_span =
              run_tplus_scaling ? std::span<const double>(tplus_res.triples_cotangent)
                                : std::span<const double>{};
          cuda_engine->eval_triples_vjp(eps_occ, eps_vir, t1, t2, ovov_oo, vo_oov, w_span,
                                        active_occ, n_occ_full, n_ri, grad_t1_t, grad_t2_t,
                                        bar_ovov_oo, bar_vo_oov, bar_b_ov_t, bar_b_vv_t,
                                        triples_cot->bar_fock, total_work);
        } else
#endif
        {
          std::vector<double> b_ov_i(n_aux * n_vir, 0.0), b_ov_j(n_aux * n_vir, 0.0),
              b_ov_k(n_aux * n_vir, 0.0);
          std::vector<double> v_i(vvv, 0.0), v_j(vvv, 0.0), v_k(vvv, 0.0);
          std::vector<double> bar_b_ov_p_buf(n_aux * n_vir, 0.0);
          std::vector<double> bar_v_i(vvv, 0.0), bar_v_j(vvv, 0.0), bar_v_k(vvv, 0.0);
          std::vector<double> vjp_arena(t_aot::rhf_triple_vjp_arena_elements(n_occ, n_vir), 0.0);
          const std::size_t vjp_work_per_triple =
              t_aot::rhf_triple_vjp_contraction_work(n_occ, n_vir);
          auto axpy = [](double* dst, const double* src, std::size_t n) {
            for (std::size_t idx = 0; idx < n; ++idx) dst[idx] += src[idx];
          };
          auto pullback_rhf_ovvv_slab = [&](std::size_t occ_idx, const std::vector<double>& b_ov_p,
                                            const std::vector<double>& bar_v_p) {
            if (n_vir == 0 || n_aux == 0) return;
            tensor::cpu_gemm('N', 'T', n_aux, n_vir, vv, b_vv.data(), bar_v_p.data(),
                             bar_b_ov_p_buf.data(), 1.0, 0.0, plan);
            for (std::size_t p = 0; p < n_aux; ++p) {
              double* dst = bar_b_ov_t.data() + p * ov + occ_idx * n_vir;
              const double* src = bar_b_ov_p_buf.data() + p * n_vir;
              for (std::size_t a = 0; a < n_vir; ++a) dst[a] += src[a];
            }
            tensor::cpu_gemm('N', 'N', n_aux, vv, n_vir, b_ov_p.data(), bar_v_p.data(),
                             bar_b_vv_t.data(), 1.0, 1.0, plan);
          };

          for (std::size_t i = 0; i < n_occ; ++i) {
            build_rhf_ovvv_slab(i, b_ov_i, v_i);
            std::fill(bar_v_i.begin(), bar_v_i.end(), 0.0);
            for (std::size_t j = i; j < n_occ; ++j) {
              if (j != i) {
                build_rhf_ovvv_slab(j, b_ov_j, v_j);
                std::fill(bar_v_j.begin(), bar_v_j.end(), 0.0);
              }
              const double* vj_ptr = (j == i) ? v_i.data() : v_j.data();
              double* bvj_ptr = (j == i) ? bar_v_i.data() : bar_v_j.data();
              for (std::size_t k = j; k < n_occ; ++k) {
                if (k != j) {
                  build_rhf_ovvv_slab(k, b_ov_k, v_k);
                  std::fill(bar_v_k.begin(), bar_v_k.end(), 0.0);
                }
                const double* vk_ptr = (k == j) ? vj_ptr : v_k.data();
                double* bvk_ptr = (k == j) ? bvj_ptr : bar_v_k.data();
                const double mult = (i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0);
                const double w_ijk =
                    run_tplus_scaling
                        ? ((tplus_res.triples_cotangent[i] + tplus_res.triples_cotangent[j] +
                            tplus_res.triples_cotangent[k]) /
                           3.0)
                        : 1.0;
                const double bar_e = mult * w_ijk;
                const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
                t_aot::rhf_triple_vjp_Inputs vin{};
                vin.bar_e_triple = &bar_e;
                vin.e_ijk = &e_ijk;
                vin.eps_v = eps_vir.data();
                vin.ovov_ij = ovov_oo.data() + (i * n_occ + j) * vv;
                vin.ovov_ik = ovov_oo.data() + (i * n_occ + k) * vv;
                vin.ovov_jk = ovov_oo.data() + (j * n_occ + k) * vv;
                vin.t1_i = t1.data() + i * n_vir;
                vin.t1_j = t1.data() + j * n_vir;
                vin.t1_k = t1.data() + k * n_vir;
                vin.t2_i = t2.data() + i * n_occ * vv;
                vin.t2_j = t2.data() + j * n_occ * vv;
                vin.t2_k = t2.data() + k * n_occ * vv;
                vin.t2_ij = t2.data() + (i * n_occ + j) * vv;
                vin.t2_ik = t2.data() + (i * n_occ + k) * vv;
                vin.t2_ji = t2.data() + (j * n_occ + i) * vv;
                vin.t2_jk = t2.data() + (j * n_occ + k) * vv;
                vin.t2_ki = t2.data() + (k * n_occ + i) * vv;
                vin.t2_kj = t2.data() + (k * n_occ + j) * vv;
                vin.v_i = v_i.data();
                vin.v_j = vj_ptr;
                vin.v_k = vk_ptr;
                vin.vo_ij = vo_oov.data() + (i * n_occ + j) * ov;
                vin.vo_ik = vo_oov.data() + (i * n_occ + k) * ov;
                vin.vo_ji = vo_oov.data() + (j * n_occ + i) * ov;
                vin.vo_jk = vo_oov.data() + (j * n_occ + k) * ov;
                vin.vo_ki = vo_oov.data() + (k * n_occ + i) * ov;
                vin.vo_kj = vo_oov.data() + (k * n_occ + j) * ov;
                const auto vout = t_aot::run_rhf_triple_vjp_cpu(
                    n_occ, n_vir, vin, vjp_arena.data(), vjp_arena.size(), &dispatch_ccsd_gemm);
                total_work += vjp_work_per_triple;

                const double be = vout.bar_e_ijk[0];
                triples_cot->bar_fock[active_occ[i] * n_ri + active_occ[i]] += be;
                triples_cot->bar_fock[active_occ[j] * n_ri + active_occ[j]] += be;
                triples_cot->bar_fock[active_occ[k] * n_ri + active_occ[k]] += be;
                for (std::size_t a = 0; a < n_vir; ++a) {
                  triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] +=
                      vout.bar_eps_v[a];
                }
                axpy(bar_ovov_oo.data() + (i * n_occ + j) * vv, vout.bar_ovov_ij, vv);
                axpy(bar_ovov_oo.data() + (i * n_occ + k) * vv, vout.bar_ovov_ik, vv);
                axpy(bar_ovov_oo.data() + (j * n_occ + k) * vv, vout.bar_ovov_jk, vv);
                axpy(grad_t1_t.data() + i * n_vir, vout.bar_t1_i, n_vir);
                axpy(grad_t1_t.data() + j * n_vir, vout.bar_t1_j, n_vir);
                axpy(grad_t1_t.data() + k * n_vir, vout.bar_t1_k, n_vir);
                axpy(grad_t2_t.data() + i * n_occ * vv, vout.bar_t2_i, n_occ * vv);
                axpy(grad_t2_t.data() + j * n_occ * vv, vout.bar_t2_j, n_occ * vv);
                axpy(grad_t2_t.data() + k * n_occ * vv, vout.bar_t2_k, n_occ * vv);
                axpy(grad_t2_t.data() + (i * n_occ + j) * vv, vout.bar_t2_ij, vv);
                axpy(grad_t2_t.data() + (i * n_occ + k) * vv, vout.bar_t2_ik, vv);
                axpy(grad_t2_t.data() + (j * n_occ + i) * vv, vout.bar_t2_ji, vv);
                axpy(grad_t2_t.data() + (j * n_occ + k) * vv, vout.bar_t2_jk, vv);
                axpy(grad_t2_t.data() + (k * n_occ + i) * vv, vout.bar_t2_ki, vv);
                axpy(grad_t2_t.data() + (k * n_occ + j) * vv, vout.bar_t2_kj, vv);
                axpy(bar_v_i.data(), vout.bar_v_i, vvv);
                axpy(bvj_ptr, vout.bar_v_j, vvv);
                axpy(bvk_ptr, vout.bar_v_k, vvv);
                axpy(bar_vo_oov.data() + (i * n_occ + j) * ov, vout.bar_vo_ij, ov);
                axpy(bar_vo_oov.data() + (i * n_occ + k) * ov, vout.bar_vo_ik, ov);
                axpy(bar_vo_oov.data() + (j * n_occ + i) * ov, vout.bar_vo_ji, ov);
                axpy(bar_vo_oov.data() + (j * n_occ + k) * ov, vout.bar_vo_jk, ov);
                axpy(bar_vo_oov.data() + (k * n_occ + i) * ov, vout.bar_vo_ki, ov);
                axpy(bar_vo_oov.data() + (k * n_occ + j) * ov, vout.bar_vo_kj, ov);
                if (k != j) pullback_rhf_ovvv_slab(k, b_ov_k, bar_v_k);
              }
              if (j != i) pullback_rhf_ovvv_slab(j, b_ov_j, bar_v_j);
            }
            pullback_rhf_ovvv_slab(i, b_ov_i, bar_v_i);
          }
        }

        // Symmetrize grad_t2_t[i, j, a, b] under (i, a) <-> (j, b) to match RHF T2 symmetry.
        std::vector<double> grad_t2_sym(oo * vv, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                grad_t2_sym[((i * n_occ + j) * n_vir + a) * n_vir + b] =
                    0.5 * (grad_t2_t[((i * n_occ + j) * n_vir + a) * n_vir + b] +
                           grad_t2_t[((j * n_occ + i) * n_vir + b) * n_vir + a]);
              }
            }
          }
        }
        grad_t2_t.swap(grad_t2_sym);

        std::vector<double> bar_ovov_t(ov * ov, 0.0);
        for (std::size_t p = 0; p < n_occ; ++p) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t q = 0; q < n_occ; ++q) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bar_ovov_t[(p * n_vir + a) * ov + (q * n_vir + b)] =
                    bar_ovov_oo[((p * n_occ + q) * n_vir + a) * n_vir + b];
              }
            }
          }
        }
        std::vector<double> bar_v_ooov(oo * ov, 0.0);
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t p = 0; p < n_occ; ++p) {
            for (std::size_t q = 0; q < n_occ; ++q) {
              for (std::size_t c = 0; c < n_vir; ++c) {
                bar_v_ooov[(l * n_occ + p) * ov + (q * n_vir + c)] =
                    bar_vo_oov[((p * n_occ + q) * n_occ + l) * n_vir + c];
              }
            }
          }
        }

        // Pull back bar_ovov_t and bar_v_ooov into triples_cot->bar_b_mo_corr
        // (ovvv cotangents were already streamed directly into bar_b_ov_t / bar_b_vv_t above).
        std::vector<double> sym_ovov_t(ov * ov, 0.0);
        for (std::size_t p = 0; p < ov; ++p) {
          for (std::size_t q = 0; q < ov; ++q) {
            sym_ovov_t[p * ov + q] = bar_ovov_t[p * ov + q] + bar_ovov_t[q * ov + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_aux, ov, ov, b_ov.data(), sym_ovov_t.data(), bar_b_ov_t.data(),
                         1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_aux, oo, ov, b_ov.data(), bar_v_ooov.data(), bar_b_oo_t.data(),
                         1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_aux, ov, oo, b_oo.data(), bar_v_ooov.data(), bar_b_ov_t.data(),
                         1.0, 1.0, plan);
        for (std::size_t p = 0; p < n_aux; ++p) {
          double* dst = triples_cot->bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
          for (std::size_t i = 0; i < n_occ; ++i) {
            const std::size_t i_f = active_occ[i];
            for (std::size_t j = 0; j < n_occ; ++j) {
              dst[i_f * n_mo_full + active_occ[j]] += bar_b_oo_t[(p * n_occ + i) * n_occ + j];
            }
            for (std::size_t a = 0; a < n_vir; ++a) {
              dst[i_f * n_mo_full + (n_occ_full + a)] += bar_b_ov_t[(p * n_occ + i) * n_vir + a];
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              dst[(n_occ_full + a) * n_mo_full + (n_occ_full + b)] +=
                  bar_b_vv_t[(p * n_vir + a) * n_vir + b];
            }
          }
        }

        // For (T+), add orbital-weighted MP2 and F12 pair cotangents via existing AOT pair VJPs!
        if (run_tplus_scaling) {
#if GENERATIVEQC_HAS_CUDA
          if (cuda_device_id >= 0 && !state.needs_compensated_corr_pairs()) {
            const bool need_primal_tp = !cuda_mp2_pairs.has_value();
            const auto cuda_tp_pairs = detail::eval_rhf_mp2_f12_pairs_cuda(
                cuda_device_id, state, fock_ri, exchange_ri, active_occ, tplus_res.f12_cotangent,
                need_primal_tp, true, &(*triples_cot), options.mp2_f12.device_memory_budget_bytes,
                total_work);
            const auto& tp_primal_src = need_primal_tp ? cuda_tp_pairs : *cuda_mp2_pairs;
            std::vector<double> bar_g(vv, 0.0);
            for (std::size_t i = 0; i < n_occ; ++i) {
              const std::size_t i_full = active_occ[i];
              const double w_mp2_ii = tplus_res.mp2_cotangent[i];
              const auto& g_ii = tp_primal_src.g[i * n_occ + i];
              const auto& inv_ii = tp_primal_src.inv_gap[i * n_occ + i];
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const std::size_t ab = a * n_vir + b;
                  const double gab = g_ii[ab];
                  const double inv_g = inv_ii[ab];
                  bar_g[ab] = w_mp2_ii * (-2.0 * gab * inv_g);
                  const double bgap = w_mp2_ii * (gab * gab * inv_g * inv_g);
                  triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bgap;
                  triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bgap;
                  triples_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bgap;
                }
              }
              accum_bar_g_pair(i_full, i_full, bar_g, *triples_cot);

              for (std::size_t j = i + 1; j < n_occ; ++j) {
                const std::size_t j_full = active_occ[j];
                const double w_mp2_ij =
                    0.5 * (tplus_res.mp2_cotangent[i] + tplus_res.mp2_cotangent[j]);
                const auto& g_ij = tp_primal_src.g[i * n_occ + j];
                const auto& inv_ij = tp_primal_src.inv_gap[i * n_occ + j];
                std::fill(bar_g.begin(), bar_g.end(), 0.0);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    const double gab = g_ij[a * n_vir + b];
                    const double gba = g_ij[b * n_vir + a];
                    const double inv_g = inv_ij[a * n_vir + b];
                    bar_g[a * n_vir + b] = w_mp2_ij * (-2.0 * (4.0 * gab - 2.0 * gba) * inv_g);
                    const double bgap = w_mp2_ij * (2.0 * (2.0 * gab - gba) * gab * inv_g * inv_g);
                    triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bgap;
                    triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bgap;
                    triples_cot->bar_fock[i_full * n_ri + i_full] -= bgap;
                    triples_cot->bar_fock[j_full * n_ri + j_full] -= bgap;
                  }
                }
                accum_bar_g_pair(i_full, j_full, bar_g, *triples_cot);
              }
            }
          } else
#endif
          {
            std::vector<std::pair<std::size_t, std::size_t>> tp_jobs;
            tp_jobs.reserve(n_occ * (n_occ + 1) / 2);
            for (std::size_t i = 0; i < n_occ; ++i) {
              tp_jobs.emplace_back(i, i);
              for (std::size_t j = i + 1; j < n_occ; ++j) tp_jobs.emplace_back(i, j);
            }
            tensor::CpuLinalgPlan w_plan = plan;
            w_plan.thread_ownership = tensor::CpuLinalgThreadOwnership::task_parallel;
            w_plan.provider_threads = 1;
            const std::size_t tp_workers =
                (cuda_device_id >= 0 && use_comp_pairs && tp_jobs.size() >= 4)
                    ? std::min<std::size_t>(6, tp_jobs.size())
                    : std::size_t{1};
            const std::size_t arena_sz = pair_arena.size();
            detail::run_ordered_parallel_pairs(
                tp_jobs.size(), tp_workers,
                [&](std::size_t wid, std::size_t nw, auto&& commit_ordered) {
#if GENERATIVEQC_HAS_CUDA
                  ScopedCcsdLinalgPlan w_scoped(nw > 1 ? w_plan : plan, use_comp_pairs, nullptr,
                                                cuda_device_id);
#else
                  ScopedCcsdLinalgPlan w_scoped(nw > 1 ? w_plan : plan, use_comp_pairs);
#endif
                  std::vector<double> w_arena(arena_sz, 0.0);
                  std::vector<double> w_arena_vjp(arena_sz, 0.0);
                  std::vector<double> sel_i(n_occ_full, 0.0), sel_j(n_occ_full, 0.0);
                  std::vector<double> bar_g(vv, 0.0);
                  for (std::size_t p_idx = wid; p_idx < tp_jobs.size(); p_idx += nw) {
                    const std::size_t i = tp_jobs[p_idx].first;
                    const std::size_t j = tp_jobs[p_idx].second;
                    const std::size_t i_full = active_occ[i];
                    std::fill(sel_i.begin(), sel_i.end(), 0.0);
                    sel_i[i_full] = 1.0;
                    if (i == j) {
                      const double w_mp2_ii = tplus_res.mp2_cotangent[i];
                      const double w_f12_ii = tplus_res.f12_cotangent[i];
                      pair_aot::mp2_f12_diag_Inputs din{};
                      din.exchange = exchange_ri.data();
                      din.fit_i = state.fit_by_occ[i_full].data();
                      din.fock = fock_ri.data();
                      din.metric_double_commutator = state.metric_double_commutator.data();
                      din.metric_f12 = state.metric_f12.data();
                      din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
                      din.metric_f12_squared = state.metric_f12_squared.data();
                      din.raw_coulomb_i = state.raw_coulomb_by_occ[i_full].data();
                      din.raw_double_commutator_i =
                          state.raw_double_commutator_by_occ[i_full].data();
                      din.raw_f12_i = state.raw_f12_by_occ[i_full].data();
                      din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
                      din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
                      din.select_i = sel_i.data();
                      const auto dout = pair_aot::run_mp2_f12_diag_cpu(
                          n_occ_full, n_vir, n_cabs, n_aux, din, w_arena.data(), w_arena.size(),
                          &dispatch_ccsd_pair_gemm);
                      pair_aot::mp2_f12_diag_vjp_Inputs dv{};
                      dv.bar_pair_energy = &w_f12_ii;
                      dv.exchange = din.exchange;
                      dv.fit_i = din.fit_i;
                      dv.fock = din.fock;
                      dv.metric_double_commutator = din.metric_double_commutator;
                      dv.metric_f12 = din.metric_f12;
                      dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
                      dv.metric_f12_squared = din.metric_f12_squared;
                      dv.raw_coulomb_i = din.raw_coulomb_i;
                      dv.raw_double_commutator_i = din.raw_double_commutator_i;
                      dv.raw_f12_i = din.raw_f12_i;
                      dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
                      dv.raw_f12_squared_i = din.raw_f12_squared_i;
                      dv.select_i = din.select_i;
                      const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(
                          n_occ_full, n_vir, n_cabs, n_aux, dv, w_arena_vjp.data(),
                          w_arena_vjp.size(), &dispatch_ccsd_pair_gemm);
                      commit_ordered(p_idx, [&]() {
                        std::fill(bar_g.begin(), bar_g.end(), 0.0);
                        for (std::size_t a = 0; a < n_vir; ++a) {
                          for (std::size_t b = 0; b < n_vir; ++b) {
                            const std::size_t ab = a * n_vir + b;
                            const double gab = dout.g[ab];
                            const double inv_g = dout.inverse_gap[ab];
                            bar_g[ab] = w_mp2_ii * (-2.0 * gab * inv_g);
                            const double bgap = w_mp2_ii * (gab * gab * inv_g * inv_g);
                            triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] +=
                                bgap;
                            triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] +=
                                bgap;
                            triples_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bgap;
                          }
                        }
                        accum_bar_g_pair(i_full, i_full, bar_g, *triples_cot);
                        add_vec(triples_cot->bar_fock, dvo.bar_fock);
                        add_vec(triples_cot->bar_exchange, dvo.bar_exchange);
                        add_occ_slice(triples_cot->bar_fit_corr, i_full, dvo.bar_fit_i);
                        add_occ_slice(triples_cot->bar_raw_coul_corr, i_full,
                                      dvo.bar_raw_coulomb_i);
                        add_occ_slice(triples_cot->bar_raw_f12, i_full, dvo.bar_raw_f12_i);
                        add_occ_slice(triples_cot->bar_raw_f12_sq, i_full,
                                      dvo.bar_raw_f12_squared_i);
                        add_occ_slice(triples_cot->bar_raw_f12_over_r, i_full,
                                      dvo.bar_raw_f12_over_coulomb_i);
                        add_occ_slice(triples_cot->bar_raw_comm, i_full,
                                      dvo.bar_raw_double_commutator_i);
                        add_vec(triples_cot->bar_metric_f12, dvo.bar_metric_f12);
                        add_vec(triples_cot->bar_metric_f12_sq, dvo.bar_metric_f12_squared);
                        add_vec(triples_cot->bar_metric_f12_over_r,
                                dvo.bar_metric_f12_over_coulomb);
                        add_vec(triples_cot->bar_metric_comm, dvo.bar_metric_double_commutator);
                      });
                    } else {
                      const std::size_t j_full = active_occ[j];
                      std::fill(sel_j.begin(), sel_j.end(), 0.0);
                      sel_j[j_full] = 1.0;
                      const double w_mp2_ij =
                          0.5 * (tplus_res.mp2_cotangent[i] + tplus_res.mp2_cotangent[j]);
                      const double w_f12_ij =
                          0.5 * (tplus_res.f12_cotangent[i] + tplus_res.f12_cotangent[j]);
                      pair_aot::mp2_f12_offdiag_Inputs oin{};
                      oin.exchange = exchange_ri.data();
                      oin.fit_i = state.fit_by_occ[i_full].data();
                      oin.fit_j = state.fit_by_occ[j_full].data();
                      oin.fock = fock_ri.data();
                      oin.metric_double_commutator = state.metric_double_commutator.data();
                      oin.metric_f12 = state.metric_f12.data();
                      oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
                      oin.metric_f12_squared = state.metric_f12_squared.data();
                      oin.raw_coulomb_j = state.raw_coulomb_by_occ[j_full].data();
                      oin.raw_double_commutator_i =
                          state.raw_double_commutator_by_occ[i_full].data();
                      oin.raw_double_commutator_j =
                          state.raw_double_commutator_by_occ[j_full].data();
                      oin.raw_f12_i = state.raw_f12_by_occ[i_full].data();
                      oin.raw_f12_j = state.raw_f12_by_occ[j_full].data();
                      oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
                      oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j_full].data();
                      oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
                      oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j_full].data();
                      oin.select_i = sel_i.data();
                      oin.select_j = sel_j.data();
                      const auto oout = pair_aot::run_mp2_f12_offdiag_cpu(
                          n_occ_full, n_vir, n_cabs, n_aux, oin, w_arena.data(), w_arena.size(),
                          &dispatch_ccsd_pair_gemm);
                      pair_aot::mp2_f12_offdiag_vjp_Inputs ov_in{};
                      ov_in.bar_pair_energy = &w_f12_ij;
                      ov_in.exchange = oin.exchange;
                      ov_in.fit_i = oin.fit_i;
                      ov_in.fit_j = oin.fit_j;
                      ov_in.fock = oin.fock;
                      ov_in.metric_double_commutator = oin.metric_double_commutator;
                      ov_in.metric_f12 = oin.metric_f12;
                      ov_in.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
                      ov_in.metric_f12_squared = oin.metric_f12_squared;
                      ov_in.raw_coulomb_j = oin.raw_coulomb_j;
                      ov_in.raw_double_commutator_i = oin.raw_double_commutator_i;
                      ov_in.raw_double_commutator_j = oin.raw_double_commutator_j;
                      ov_in.raw_f12_i = oin.raw_f12_i;
                      ov_in.raw_f12_j = oin.raw_f12_j;
                      ov_in.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
                      ov_in.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
                      ov_in.raw_f12_squared_i = oin.raw_f12_squared_i;
                      ov_in.raw_f12_squared_j = oin.raw_f12_squared_j;
                      ov_in.select_i = oin.select_i;
                      ov_in.select_j = oin.select_j;
                      const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
                          n_occ_full, n_vir, n_cabs, n_aux, ov_in, w_arena_vjp.data(),
                          w_arena_vjp.size(), &dispatch_ccsd_pair_gemm);
                      commit_ordered(p_idx, [&]() {
                        std::fill(bar_g.begin(), bar_g.end(), 0.0);
                        for (std::size_t a = 0; a < n_vir; ++a) {
                          for (std::size_t b = 0; b < n_vir; ++b) {
                            const double gab = oout.g[a * n_vir + b];
                            const double gba = oout.g[b * n_vir + a];
                            const double inv_g = oout.inverse_gap[a * n_vir + b];
                            bar_g[a * n_vir + b] =
                                w_mp2_ij * (-2.0 * (4.0 * gab - 2.0 * gba) * inv_g);
                            const double bgap =
                                w_mp2_ij * (2.0 * (2.0 * gab - gba) * gab * inv_g * inv_g);
                            triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] +=
                                bgap;
                            triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] +=
                                bgap;
                            triples_cot->bar_fock[i_full * n_ri + i_full] -= bgap;
                            triples_cot->bar_fock[j_full * n_ri + j_full] -= bgap;
                          }
                        }
                        accum_bar_g_pair(i_full, j_full, bar_g, *triples_cot);
                        add_vec(triples_cot->bar_fock, ovo.bar_fock);
                        add_vec(triples_cot->bar_exchange, ovo.bar_exchange);
                        add_occ_slice(triples_cot->bar_fit_corr, i_full, ovo.bar_fit_i);
                        add_occ_slice(triples_cot->bar_fit_corr, j_full, ovo.bar_fit_j);
                        add_occ_slice(triples_cot->bar_raw_coul_corr, j_full,
                                      ovo.bar_raw_coulomb_j);
                        add_occ_slice(triples_cot->bar_raw_f12, i_full, ovo.bar_raw_f12_i);
                        add_occ_slice(triples_cot->bar_raw_f12, j_full, ovo.bar_raw_f12_j);
                        add_occ_slice(triples_cot->bar_raw_f12_sq, i_full,
                                      ovo.bar_raw_f12_squared_i);
                        add_occ_slice(triples_cot->bar_raw_f12_sq, j_full,
                                      ovo.bar_raw_f12_squared_j);
                        add_occ_slice(triples_cot->bar_raw_f12_over_r, i_full,
                                      ovo.bar_raw_f12_over_coulomb_i);
                        add_occ_slice(triples_cot->bar_raw_f12_over_r, j_full,
                                      ovo.bar_raw_f12_over_coulomb_j);
                        add_occ_slice(triples_cot->bar_raw_comm, i_full,
                                      ovo.bar_raw_double_commutator_i);
                        add_occ_slice(triples_cot->bar_raw_comm, j_full,
                                      ovo.bar_raw_double_commutator_j);
                        add_vec(triples_cot->bar_metric_f12, ovo.bar_metric_f12);
                        add_vec(triples_cot->bar_metric_f12_sq, ovo.bar_metric_f12_squared);
                        add_vec(triples_cot->bar_metric_f12_over_r,
                                ovo.bar_metric_f12_over_coulomb);
                        add_vec(triples_cot->bar_metric_comm, ovo.bar_metric_double_commutator);
                      });
                    }
                  }
                });
          }
        }
      }
    }
  }

  // 7. Amplitude diagnostics & 16-slot telemetry buffer (#3528, #3530).
  double t1_diag = 0.0, d1_diag = 0.0, max_t1 = 0.0, max_t2 = 0.0;
  compute_rhf_amplitude_diagnostics(n_occ, n_vir, t1, t2, plan, t1_diag, d1_diag, max_t1, max_t2);

  MolecularDfCcsdF12Result res;
  res.is_unrestricted = false;
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = options.enable_f12 ? cabs.energy : 0.0;
  res.mp2_ordinary_energy = mp2_energy;
  res.mp2_f12_correction_energy = options.enable_f12 ? mp2_f12_energy : 0.0;
  res.ccsd_conventional_corr_energy = e_cc_conv;
  res.ccsd_f12b_corr_energy = e_cc_f12b;
  res.delta_ccsd_f12b_energy = e_cc_f12b - e_mp2_ref;
  res.conventional_triples_energy = e_t_conv;
  res.triples_energy = e_triples;
  res.effective_triples_model = effective_triples_report;
  res.kohn_tf12_vir_coupling_energy = kohn_vir_energy;
  res.kohn_tf12_cabs_triples_energy = kohn_cabs_energy;
  res.kohn_tf12_truncation = std::move(kohn_truncation);
  if (!tplus_triples_occ_out.empty()) {
    res.tplus_mp2_occ = e_mp2_occ;
    res.tplus_f12_occ = options.enable_f12 ? e_f12_occ : std::vector<double>(n_occ, 0.0);
    res.tplus_triples_occ = std::move(tplus_triples_occ_out);
    res.tplus_scale_factors = std::move(tplus_scales_out);
    res.tplus_mp2_occ_alpha = res.tplus_mp2_occ;
    res.tplus_f12_occ_alpha = res.tplus_f12_occ;
    res.tplus_triples_occ_alpha = res.tplus_triples_occ;
    res.tplus_scale_factors_alpha = res.tplus_scale_factors;
  }
  res.total_energy =
      res.hf_energy + res.cabs_singles_energy + res.ccsd_f12b_corr_energy + res.triples_energy;
  res.n_occ = n_occ_full;
  res.n_vir = n_vir;
  res.n_occ_alpha = n_occ_full;
  res.n_occ_beta = n_occ_full;
  res.n_vir_alpha = n_vir;
  res.n_vir_beta = n_vir;
  res.n_frozen_core = n_frz;
  res.n_frozen_core_alpha = n_frz;
  res.n_frozen_core_beta = n_frz;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_obs_ao = state.n_obs_ao;
  res.ccsd_iterations = iters_done;
  res.final_residual_norm = final_res_norm;
  res.t1_diagnostic = t1_diag;
  res.d1_diagnostic = d1_diag;
  res.max_abs_t1 = max_t1;
  res.max_abs_t2 = max_t2;
  res.triples_telemetry.fill(0.0);
  res.triples_telemetry[10] =
      (compute_forces && effective_triples_model != F12TriplesModel::None) ? 1.0 : 0.0;
  res.triples_telemetry[12] = t1_diag;
  res.triples_telemetry[13] = d1_diag;
  res.triples_telemetry[14] = max_t1;
  res.triples_telemetry[15] = max_t2;
  res.mo_coefficients_obs = state.mo_coefficients_obs;
  res.obs_overlap = state.obs_overlap;
  res.homo_energy = state.homo_energy;
  res.lumo_energy = state.lumo_energy;
  res.stability_restarts = state.stability_restarts;
  res.internal_stability = state.internal_stability;
  res.external_stability = state.external_stability;
  res.frozen_occupied_indices = occ_space.frozen_indices;
  res.has_boundary_shell_gap = occ_space.has_boundary_shell_gap;
  res.boundary_shell_gap_eh = occ_space.boundary_shell_gap_eh;

  // 8. Analytic nuclear forces via F12b Lambda-equations, AOT ladder/V-tile pullbacks, and CPHF!
  // Solve the Lambda linear system in the unitary packed simultaneous-pair-symmetric subspace
  // (t2[i,j,a,b] == t2[j,i,b,a], identical to `src/cc/lambda_response.cpp`) so the compiler-emitted
  // pair-symmetric transpose operator has zero antisymmetric nullspace.
  if (compute_forces) {
    const std::size_t pair_count = (oo * vv + ov) / 2;
    const std::size_t pack_dim = ov + pair_count;
    std::vector<std::size_t> pair_rep(pair_count, 0);
    std::vector<std::size_t> pair_mate(pair_count, 0);
    std::vector<double> pair_sqrt_w(pair_count, 1.0);
    std::vector<double> diag_precond(pack_dim, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        diag_precond[i * n_vir + a] = std::max(std::abs(eps_vir[a] - eps_occ[i]), 1.0e-2);
      }
    }
    {
      std::size_t pos = 0;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t flat = (i * n_occ + j) * vv + a * n_vir + b;
              const std::size_t mate = (j * n_occ + i) * vv + b * n_vir + a;
              if (flat > mate) continue;
              pair_rep[pos] = flat;
              pair_mate[pos] = mate;
              pair_sqrt_w[pos] = (flat == mate) ? 1.0 : std::sqrt(2.0);
              const double gap = eps_vir[a] + eps_vir[b] - eps_occ[i] - eps_occ[j];
              diag_precond[ov + pos] = std::max(std::abs(gap), 1.0e-2);
              ++pos;
            }
          }
        }
      }
    }
    auto unpack_rhf_lambda = [&](std::span<const double> packed, std::vector<double>& l1,
                                 std::vector<double>& l2) {
      l1.resize(ov);
      std::copy_n(packed.data(), ov, l1.data());
      l2.resize(oo * vv);
      detail::host_parallel_for_chunks(pair_count, 32768, [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) {
          const double val = packed[ov + k] / pair_sqrt_w[k];
          l2[pair_rep[k]] = val;
          l2[pair_mate[k]] = val;
        }
      });
    };
    auto pack_rhf_grad = [&](std::span<const double> g1, std::span<const double> g2,
                             std::span<double> packed, double scale = 1.0) {
      for (std::size_t k = 0; k < ov; ++k) packed[k] = scale * g1[k];
      detail::host_parallel_for_chunks(pair_count, 32768, [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) {
          const double sym = 0.5 * (g2[pair_rep[k]] + g2[pair_mate[k]]);
          packed[ov + k] = scale * pair_sqrt_w[k] * sym;
        }
      });
    };

    // Compiler-derived F12 pair residual VJP
    // (`cc_pair_generated::run_f12_pair_res_{diag,offdiag}_vjp_cpu`).
    auto apply_f12_pair_res_vjp = [&](std::span<const double> l1, std::span<const double> l2,
                                      std::span<double>* bt1_out,
                                      std::vector<std::vector<double>>* bar_c_out,
                                      std::vector<std::vector<double>>* bar_v_vv_out,
                                      std::vector<std::vector<double>>* bar_v_vo_out,
                                      std::vector<std::vector<double>>* bar_v_ov_out) {
      if (!ccsd_f12_coupling) return;
      std::vector<double> bar_d_off(vv, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
        act_sel_m[i] = 1.0;
        ccpair_aot::f12_pair_res_diag_vjp_Inputs din{};
        din.bar_doubles_mn = l2.data() + (i * n_occ + i) * vv;
        din.bar_singles_m = l1.data() + i * n_vir;
        din.select_m = act_sel_m.data();
        din.t1 = t1.data();
        din.v_ov = v_ov_raw[i * n_occ + i].data();
        din.v_vo = v_vo_raw[i * n_occ + i].data();
        const auto dout = ccpair_aot::run_f12_pair_res_diag_vjp_cpu(
            n_occ, n_vir, din, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
        total_work += ccpair_aot::f12_pair_res_diag_vjp_contraction_work(n_occ, n_vir);
        if (bt1_out)
          for (std::size_t k = 0; k < ov; ++k) (*bt1_out)[k] += dout.bar_t1[k];
        if (bar_c_out)
          for (std::size_t k = 0; k < vv; ++k)
            (*bar_c_out)[i * n_occ + i][k] += dout.bar_fock_coupling_vv[k];
        if (bar_v_vv_out)
          for (std::size_t k = 0; k < vv; ++k)
            (*bar_v_vv_out)[i * n_occ + i][k] += dout.bar_v_vv[k];
        if (bar_v_vo_out)
          for (std::size_t k = 0; k < n_vir * n_occ; ++k)
            (*bar_v_vo_out)[i * n_occ + i][k] += dout.bar_v_vo[k];
        if (bar_v_ov_out)
          for (std::size_t k = 0; k < n_occ * n_vir; ++k)
            (*bar_v_ov_out)[i * n_occ + i][k] += dout.bar_v_ov[k];

        for (std::size_t j = i + 1; j < n_occ; ++j) {
          std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
          act_sel_n[j] = 1.0;
          for (std::size_t a = 0; a < n_vir; ++a)
            for (std::size_t b = 0; b < n_vir; ++b)
              bar_d_off[a * n_vir + b] = l2[(i * n_occ + j) * vv + a * n_vir + b] +
                                         l2[(j * n_occ + i) * vv + b * n_vir + a];
          ccpair_aot::f12_pair_res_offdiag_vjp_Inputs oin{};
          oin.bar_doubles_mn = bar_d_off.data();
          oin.bar_singles_m = l1.data() + i * n_vir;
          oin.bar_singles_n = l1.data() + j * n_vir;
          oin.select_m = act_sel_m.data();
          oin.select_n = act_sel_n.data();
          oin.t1 = t1.data();
          oin.v_ov = v_ov_raw[i * n_occ + j].data();
          oin.v_vo = v_vo_raw[i * n_occ + j].data();
          const auto oout = ccpair_aot::run_f12_pair_res_offdiag_vjp_cpu(
              n_occ, n_vir, oin, cc_pair_arena.data(), cc_pair_arena.size(), &dispatch_ccsd_gemm);
          total_work += ccpair_aot::f12_pair_res_offdiag_vjp_contraction_work(n_occ, n_vir);
          if (bt1_out)
            for (std::size_t k = 0; k < ov; ++k) (*bt1_out)[k] += oout.bar_t1[k];
          if (bar_c_out)
            for (std::size_t k = 0; k < vv; ++k)
              (*bar_c_out)[i * n_occ + j][k] += oout.bar_fock_coupling_vv[k];
          if (bar_v_vv_out)
            for (std::size_t k = 0; k < vv; ++k)
              (*bar_v_vv_out)[i * n_occ + j][k] += oout.bar_v_vv[k];
          if (bar_v_vo_out)
            for (std::size_t k = 0; k < n_vir * n_occ; ++k)
              (*bar_v_vo_out)[i * n_occ + j][k] += oout.bar_v_vo[k];
          if (bar_v_ov_out)
            for (std::size_t k = 0; k < n_occ * n_vir; ++k)
              (*bar_v_ov_out)[i * n_occ + j][k] += oout.bar_v_ov[k];
        }
      }
    };

    std::vector<double> lam_l1, lam_l2;
    std::vector<double> lam_bt1(ov, 0.0), lam_bt2(oo * vv, 0.0);
    const response::LinearResponseProblem lambda_problem(
        pack_dim, [&](std::span<const double> x, std::span<double> y) {
          unpack_rhf_lambda(x, lam_l1, lam_l2);
          std::fill(lam_bt1.begin(), lam_bt1.end(), 0.0);
          std::span<double> bt1_span(lam_bt1);
          eval_rccsd_vjp(t1, t2, 0.0, lam_l1, lam_l2, bt1_span, lam_bt2, nullptr);
          apply_f12_pair_res_vjp(lam_l1, lam_l2, &bt1_span, nullptr, nullptr, nullptr, nullptr);
          pack_rhf_grad(lam_bt1, lam_bt2, y, 1.0);
        });
    const std::size_t lambda_host_budget_bytes =
        detail::resolve_live_host_solver_budget_bytes(resolve_f12_host_budget_bytes(
            options.mp2_f12.host_budget_mib, options.mp2_f12.host_memory_budget_bytes));

    auto solve_rhf_lambda = [&](std::span<const double> rhs) {
      F12ProfileScope prof_lam("lambda_solve");
#if GENERATIVEQC_HAS_CUDA
      const bool disable_fp32_lambda =
          disable_fp32_ccsd || (std::getenv("GQC_F12_DISABLE_LAMBDA_FP32") != nullptr &&
                                std::getenv("GQC_F12_DISABLE_LAMBDA_FP32")[0] == '1');
      if (cuda_engine && !disable_fp32_lambda && n_vir >= 16 && df_g.n_aux >= 16) {
        struct LambdaCacheGuard {
          detail::RhfCcsdCudaEngine* eng;
          ~LambdaCacheGuard() noexcept {
            if (eng) eng->release_lambda_fp32_cache();
          }
        } guard{cuda_engine.get()};
        auto approx_apply = [&](std::span<const double> x, std::span<double> y) -> bool {
          unpack_rhf_lambda(x, lam_l1, lam_l2);
          std::fill(lam_bt1.begin(), lam_bt1.end(), 0.0);
          std::span<double> bt1_span(lam_bt1);
          bool ok = false;
          {
            F12ProfileScope prof_vjp_f32("rhf_ccsd_amp_vjp_fp32", true);
            ok = cuda_engine->eval_residual_vjp_fp32(t1, t2, lam_l1, lam_l2, bt1_span, lam_bt2,
                                                     total_work, /*reuse_t_cache=*/true);
          }
          if (!ok) return false;
          apply_f12_pair_res_vjp(lam_l1, lam_l2, &bt1_span, nullptr, nullptr, nullptr, nullptr);
          pack_rhf_grad(lam_bt1, lam_bt2, y, 1.0);
          return true;
        };
        return detail::solve_lambda_mixed_precision_ir(lambda_problem, approx_apply, rhs,
                                                       diag_precond, lambda_host_budget_bytes);
      }
#endif
      return detail::solve_lambda_budgeted_diis_or_gmres(lambda_problem, rhs, diag_precond,
                                                         lambda_host_budget_bytes);
    };

    // Helper: pull back raw pair bar_c_raw[i*n_occ+j] (i <= j) into bar_fock + bar_fit_corr +
    // bar_raw_f12 + bar_metric_f12.
    auto pullback_c_raw = [&](const std::vector<std::vector<double>>& bar_c_raw,
                              MolecularF12RiCotangents& cot) {
      if (!ccsd_f12_coupling) return;
      std::vector<double> f_vc(n_vir * n_cabs, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t x = 0; x < n_cabs; ++x) {
          f_vc[a * n_cabs + x] = fock_ri[(n_occ_full + a) * n_ri + (n_mo_full + x)];
        }
      }
      std::vector<double> bar_f_vc(n_vir * n_cabs, 0.0);
      auto pullback_pair_c = [&](std::size_t i_full, std::size_t j_full,
                                 const std::vector<double>& bar_c_dir) {
        const auto gem_vc = build_robust_df_pair_matrix(
            n_aux, n_ri, n_vir, n_occ_full, n_cabs, n_mo_full, state.fit_by_occ[i_full],
            state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
            state.metric_f12, plan);
        const auto gem_cv = build_robust_df_pair_matrix(
            n_aux, n_ri, n_cabs, n_mo_full, n_vir, n_occ_full, state.fit_by_occ[i_full],
            state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
            state.metric_f12, plan);
        std::vector<double> bar_gem_vc(n_vir * n_cabs, 0.0);
        std::vector<double> bar_gem_cv(n_cabs * n_vir, 0.0);
        // c_dir[a, b] = sum_x gem_vc[a, x] * f_vc[b, x] + sum_x f_vc[a, x] * gem_cv[x, b]
        tensor::cpu_gemm('N', 'N', n_vir, n_cabs, n_vir, bar_c_dir.data(), f_vc.data(),
                         bar_gem_vc.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_cabs, n_vir, bar_c_dir.data(), gem_vc.data(),
                         bar_f_vc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_cabs, n_vir, bar_c_dir.data(), gem_cv.data(),
                         bar_f_vc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_cabs, n_vir, n_vir, f_vc.data(), bar_c_dir.data(),
                         bar_gem_cv.data(), 1.0, 0.0, plan);
        pullback_robust_df_pair_matrix(n_aux, n_occ_full, n_ri, i_full, j_full, n_vir, n_occ_full,
                                       n_cabs, n_mo_full, bar_gem_vc, state.fit_by_occ[i_full],
                                       state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                                       state.raw_f12_by_occ[j_full], state.metric_f12,
                                       cot.bar_fit_corr, cot.bar_raw_f12, cot.bar_metric_f12, plan);
        pullback_robust_df_pair_matrix(n_aux, n_occ_full, n_ri, i_full, j_full, n_cabs, n_mo_full,
                                       n_vir, n_occ_full, bar_gem_cv, state.fit_by_occ[i_full],
                                       state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                                       state.raw_f12_by_occ[j_full], state.metric_f12,
                                       cot.bar_fit_corr, cot.bar_raw_f12, cot.bar_metric_f12, plan);
      };
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = i; j < n_occ; ++j) {
          pullback_pair_c(active_occ[i], active_occ[j], bar_c_raw[i * n_occ + j]);
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t x = 0; x < n_cabs; ++x) {
          cot.bar_fock[(n_occ_full + a) * n_ri + (n_mo_full + x)] += bar_f_vc[a * n_cabs + x];
        }
      }
    };

    // Helper: pull back raw pair bar_v_{vv,vo,ov}_raw[i*n_occ+j] via build-time AOT
    // cc_f12_v_tile_vjp (ZERO O(V^4)!).
    auto pullback_v_raw = [&](const std::vector<std::vector<double>>& bar_v_vv,
                              const std::vector<std::vector<double>>& bar_v_vo,
                              const std::vector<std::vector<double>>& bar_v_ov,
                              MolecularF12RiCotangents& cot) {
      if (!ccsd_f12_coupling) return;
      auto pullback_v_block = [&](const std::vector<double>& gem_obs,
                                  const std::vector<std::size_t>& left_idx,
                                  const std::vector<std::size_t>& right_idx,
                                  const std::vector<double>& bar_v_block,
                                  std::vector<double>& bar_gem_obs,
                                  std::vector<double>& bar_fg_obs) {
        const std::size_t nl = left_idx.size();
        const std::size_t nr = right_idx.size();
        for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
          const std::size_t left = std::min(tile_v, nl - a0);
          std::vector<double> fit_left(n_aux * left * n_mo_full, 0.0);
          for (std::size_t p = 0; p < n_aux; ++p) {
            for (std::size_t al = 0; al < left; ++al) {
              std::copy_n(fit_coul_obs.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full,
                          n_mo_full, fit_left.data() + (p * left + al) * n_mo_full);
            }
          }
          for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
            const std::size_t right = std::min(tile_v, nr - b0);
            std::vector<double> raw_right(n_aux * right * n_mo_full, 0.0);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                std::copy_n(raw_coul_obs.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
                            n_mo_full, raw_right.data() + (p * right + bl) * n_mo_full);
              }
            }
            std::vector<double> bar_v_tile(left * right, 0.0);
            for (std::size_t al = 0; al < left; ++al) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                bar_v_tile[al * right + bl] = bar_v_block[(a0 + al) * nr + (b0 + bl)];
              }
            }
            vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
            vin.bar_v = bar_v_tile.data();
            vin.fit_left = fit_left.data();
            vin.geminal_obs = gem_obs.data();
            vin.raw_coulomb_right = raw_right.data();
            const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                n_mo_full, n_aux, left, right, vin, vtile_arena.data(), vtile_arena.size(),
                &dispatch_ccsd_pair_gemm);
            total_work +=
                vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo_full, n_aux, left, right);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t al = 0; al < left; ++al) {
                double* dst =
                    cot.bar_fit_coul_obs.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full;
                const double* src = vout.bar_fit_left + (p * left + al) * n_mo_full;
                for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
              }
              for (std::size_t bl = 0; bl < right; ++bl) {
                double* dst =
                    cot.bar_raw_coul_obs.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full;
                const double* src = vout.bar_raw_coulomb_right + (p * right + bl) * n_mo_full;
                for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
              }
            }
            for (std::size_t k = 0; k < n_mo_full * n_mo_full; ++k) {
              bar_gem_obs[k] += vout.bar_geminal_obs[k];
            }
            for (std::size_t al = 0; al < left; ++al) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                bar_fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]] +=
                    vout.bar_geminal_coulomb[al * right + bl];
              }
            }
          }
        }
      };

      for (std::size_t i = 0; i < n_occ; ++i) {
        const std::size_t i_full = active_occ[i];
        {
          const auto gem_obs = build_robust_df_pair_matrix(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
              state.fit_by_occ[i_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[i_full],
              state.metric_f12, plan);
          std::vector<double> bar_gem_obs(n_mo_full * n_mo_full, 0.0);
          std::vector<double> bar_fg_obs(n_mo_full * n_mo_full, 0.0);
          // For diagonal (i, i), v_ov_raw = v_vo_raw^T, so fold bar_v_ov^T into bvo.
          std::vector<double> bvo = bar_v_vo[i * n_occ + i];
          for (std::size_t a = 0; a < n_vir; ++a)
            for (std::size_t k = 0; k < n_occ; ++k)
              bvo[a * n_occ + k] += bar_v_ov[i * n_occ + i][k * n_vir + a];
#if GENERATIVEQC_HAS_CUDA
          if (cuda_v_eval) {
            std::vector<double> bar_v_full(n_mo_full * n_mo_full, 0.0);
            const auto& bvv = bar_v_vv[i * n_occ + i];
            for (std::size_t a = 0; a < n_vir; ++a)
              for (std::size_t b = 0; b < n_vir; ++b)
                bar_v_full[vir_full[a] * n_mo_full + vir_full[b]] += bvv[a * n_vir + b];
            for (std::size_t a = 0; a < n_vir; ++a)
              for (std::size_t k = 0; k < n_occ; ++k)
                bar_v_full[vir_full[a] * n_mo_full + active_occ[k]] += bvo[a * n_occ + k];
            cuda_v_eval->pullback_full(gem_obs, bar_v_full, bar_gem_obs, bar_fg_obs,
                                       cot.bar_b_mo_corr, cot.bar_b_mo_corr, total_work);
          } else
#endif
          {
            pullback_v_block(gem_obs, vir_full, vir_full, bar_v_vv[i * n_occ + i], bar_gem_obs,
                             bar_fg_obs);
            pullback_v_block(gem_obs, vir_full, active_occ, bvo, bar_gem_obs, bar_fg_obs);
          }
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, i_full, n_mo_full, 0, n_mo_full, 0, bar_gem_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[i_full], state.raw_f12_by_occ[i_full],
              state.raw_f12_by_occ[i_full], state.metric_f12, cot.bar_fit_corr, cot.bar_raw_f12,
              cot.bar_metric_f12, plan);
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, i_full, n_mo_full, 0, n_mo_full, 0, bar_fg_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[i_full],
              state.raw_f12_over_coulomb_by_occ[i_full], state.raw_f12_over_coulomb_by_occ[i_full],
              state.metric_f12_over_coulomb, cot.bar_fit_corr, cot.bar_raw_f12_over_r,
              cot.bar_metric_f12_over_r, plan);
        }
        for (std::size_t j = i + 1; j < n_occ; ++j) {
          const std::size_t j_full = active_occ[j];
          const auto gem_obs = build_robust_df_pair_matrix(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
              state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
              state.metric_f12, plan);
          std::vector<double> bar_gem_obs(n_mo_full * n_mo_full, 0.0);
          std::vector<double> bar_fg_obs(n_mo_full * n_mo_full, 0.0);
#if GENERATIVEQC_HAS_CUDA
          if (cuda_v_eval) {
            std::vector<double> bar_v_full(n_mo_full * n_mo_full, 0.0);
            const auto& bvv = bar_v_vv[i * n_occ + j];
            const auto& bvo = bar_v_vo[i * n_occ + j];
            const auto& bov = bar_v_ov[i * n_occ + j];
            for (std::size_t a = 0; a < n_vir; ++a)
              for (std::size_t b = 0; b < n_vir; ++b)
                bar_v_full[vir_full[a] * n_mo_full + vir_full[b]] += bvv[a * n_vir + b];
            for (std::size_t a = 0; a < n_vir; ++a)
              for (std::size_t k = 0; k < n_occ; ++k)
                bar_v_full[vir_full[a] * n_mo_full + active_occ[k]] += bvo[a * n_occ + k];
            for (std::size_t k = 0; k < n_occ; ++k)
              for (std::size_t b = 0; b < n_vir; ++b)
                bar_v_full[active_occ[k] * n_mo_full + vir_full[b]] += bov[k * n_vir + b];
            cuda_v_eval->pullback_full(gem_obs, bar_v_full, bar_gem_obs, bar_fg_obs,
                                       cot.bar_b_mo_corr, cot.bar_b_mo_corr, total_work);
          } else
#endif
          {
            pullback_v_block(gem_obs, vir_full, vir_full, bar_v_vv[i * n_occ + j], bar_gem_obs,
                             bar_fg_obs);
            pullback_v_block(gem_obs, vir_full, active_occ, bar_v_vo[i * n_occ + j], bar_gem_obs,
                             bar_fg_obs);
            pullback_v_block(gem_obs, active_occ, vir_full, bar_v_ov[i * n_occ + j], bar_gem_obs,
                             bar_fg_obs);
          }
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, j_full, n_mo_full, 0, n_mo_full, 0, bar_gem_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
              state.raw_f12_by_occ[j_full], state.metric_f12, cot.bar_fit_corr, cot.bar_raw_f12,
              cot.bar_metric_f12, plan);
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, j_full, n_mo_full, 0, n_mo_full, 0, bar_fg_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[j_full],
              state.raw_f12_over_coulomb_by_occ[i_full], state.raw_f12_over_coulomb_by_occ[j_full],
              state.metric_f12_over_coulomb, cot.bar_fit_corr, cot.bar_raw_f12_over_r,
              cot.bar_metric_f12_over_r, plan);
        }
      }
#if GENERATIVEQC_HAS_CUDA
      if (cuda_v_eval) {
        cuda_v_eval->flush_bar_b(cot.bar_b_mo_corr, cot.bar_b_mo_corr);
      }
#endif
    };

    // 8a-8c. Solve Lambda equation(s) and pull back to exact Cartesian forces (-dE/dR).
    std::span<double> no_amp_t1{}, no_amp_t2{};
    const std::size_t ncoord = session.ncoord();
    const bool has_triples_grad =
        (effective_triples_model == F12TriplesModel::ConventionalT || run_tplus_scaling);

    if (options.fused_force_weights.has_value()) {
      const auto& fw = *options.fused_force_weights;
      // Reuse delta_cc_cot in-place and release source cotangents immediately so fused mode never
      // allocates an extra OBS-DF/RI cotangent copy beyond the unfused peak.
      MolecularF12RiCotangents fused_cot = std::move(*delta_cc_cot);
      delta_cc_cot.reset();
      scale_ri_cotangents(fused_cot, need_delta_cc_forces ? fw.w_delta_cc : 0.0);

      if (need_mp2_cabs_forces && options.enable_f12) {
        if (fw.w_cabs != 0.0) {
          for (std::size_t k = 0; k < cabs.bar_fock.size(); ++k) {
            fused_cot.bar_fock[k] += fw.w_cabs * cabs.bar_fock[k];
          }
        }
        if (fw.w_mp2_f12 != 0.0) axpy_ri_cotangents(fused_cot, fw.w_mp2_f12, *mp2_f12_cot);
      }
      mp2_f12_cot.reset();
      if (need_mp2_cabs_forces && fw.w_mp2_ord != 0.0) {
        axpy_ri_cotangents(fused_cot, fw.w_mp2_ord, *mp2_ord_cot);
      }
      mp2_ord_cot.reset();
      const bool has_triples_cot = triples_cot.has_value();
      if (has_triples_cot && fw.w_triples != 0.0) {
        axpy_ri_cotangents(fused_cot, fw.w_triples, *triples_cot);
      }
      triples_cot.reset();

      const bool active_cc_lam = need_delta_cc_forces && (fw.w_delta_cc != 0.0);
      const bool active_t_lam = has_triples_grad && has_triples_cot && (fw.w_triples != 0.0);
      if (active_cc_lam || active_t_lam) {
        std::vector<double> rhs_fused(pack_dim, 0.0);
        if (active_cc_lam) {
          std::vector<double> rhs_cc(pack_dim, 0.0);
          pack_rhf_grad(grad_t1_cc, grad_t2_cc, rhs_cc, -fw.w_delta_cc);
          for (std::size_t k = 0; k < pack_dim; ++k) rhs_fused[k] += rhs_cc[k];
        }
        if (active_t_lam) {
          std::vector<double> rhs_t(pack_dim, 0.0);
          pack_rhf_grad(grad_t1_t, grad_t2_t, rhs_t, -fw.w_triples);
          for (std::size_t k = 0; k < pack_dim; ++k) rhs_fused[k] += rhs_t[k];
        }
        const auto lam_res = solve_rhf_lambda(rhs_fused);
        if (!lam_res.converged) {
          throw std::runtime_error(
              std::string("closed-shell fused CCSD-F12b/(T) Lambda solver did not converge: ") +
              lam_res.status_detail);
        }
        std::vector<double> lam_1, lam_2;
        unpack_rhf_lambda(lam_res.solution, lam_1, lam_2);
        eval_rccsd_vjp(t1, t2, 0.0, lam_1, lam_2, no_amp_t1, no_amp_t2, &fused_cot);
        if (ccsd_f12_coupling) {
          std::vector<std::vector<double>> bc(oo), bvv(oo), bvo(oo), bov(oo);
          for (std::size_t i = 0; i < n_occ; ++i)
            for (std::size_t j = i; j < n_occ; ++j) {
              const std::size_t ij = i * n_occ + j;
              bc[ij].assign(vv, 0.0);
              bvv[ij].assign(vv, 0.0);
              bvo[ij].assign(n_vir * n_occ, 0.0);
              bov[ij].assign(n_occ * n_vir, 0.0);
              if (active_cc_lam) {
                for (std::size_t k = 0; k < vv; ++k) {
                  bc[ij][k] = fw.w_delta_cc * bar_c_raw_cc[ij][k];
                  bvv[ij][k] = fw.w_delta_cc * bar_v_vv_raw_cc[ij][k];
                }
                for (std::size_t k = 0; k < n_vir * n_occ; ++k) {
                  bvo[ij][k] = fw.w_delta_cc * bar_v_vo_raw_cc[ij][k];
                  bov[ij][k] = fw.w_delta_cc * bar_v_ov_raw_cc[ij][k];
                }
              }
            }
          apply_f12_pair_res_vjp(lam_1, lam_2, nullptr, &bc, &bvv, &bvo, &bov);
          pullback_c_raw(bc, fused_cot);
          pullback_v_raw(bvv, bvo, bov, fused_cot);
        }
      }

      if (fw.w_hf != 0.0) {
        res.hf_forces = session.hf_forces();
      } else {
        res.hf_forces.assign(ncoord, 0.0);
      }
      const auto fused_corr_forces = is_zero_ri_cotangents(fused_cot)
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
      if (need_delta_cc_forces) {
        std::vector<double> rhs_cc(pack_dim, 0.0);
        pack_rhf_grad(grad_t1_cc, grad_t2_cc, rhs_cc, -1.0);
        const auto lam_cc_res = solve_rhf_lambda(rhs_cc);
        if (!lam_cc_res.converged) {
          throw std::runtime_error(
              std::string("closed-shell CCSD-F12b Lambda solver did not converge: ") +
              lam_cc_res.status_detail);
        }
        std::vector<double> lam_cc_1, lam_cc_2;
        unpack_rhf_lambda(lam_cc_res.solution, lam_cc_1, lam_cc_2);

        // One-shot parameter pullback for delta_ccsd_f12b via compiler AOT VJPs.
        eval_rccsd_vjp(t1, t2, 0.0, lam_cc_1, lam_cc_2, no_amp_t1, no_amp_t2, &(*delta_cc_cot));
        if (ccsd_f12_coupling) {
          apply_f12_pair_res_vjp(lam_cc_1, lam_cc_2, nullptr, &bar_c_raw_cc, &bar_v_vv_raw_cc,
                                 &bar_v_vo_raw_cc, &bar_v_ov_raw_cc);
          pullback_c_raw(bar_c_raw_cc, *delta_cc_cot);
          pullback_v_raw(bar_v_vv_raw_cc, bar_v_vo_raw_cc, bar_v_ov_raw_cc, *delta_cc_cot);
        }
      }

      // 8b. Solve (T)/(T+) Lambda-equations if triples requested: A^T lambda_t = -grad_t_t.
      if (has_triples_grad) {
        std::vector<double> rhs_t(pack_dim, 0.0);
        pack_rhf_grad(grad_t1_t, grad_t2_t, rhs_t, -1.0);
        const auto lam_t_res = solve_rhf_lambda(rhs_t);
        if (!lam_t_res.converged) {
          throw std::runtime_error(
              std::string("closed-shell (T)/(T+) Lambda solver did not converge: ") +
              lam_t_res.status_detail);
        }
        std::vector<double> lam_t_1, lam_t_2;
        unpack_rhf_lambda(lam_t_res.solution, lam_t_1, lam_t_2);
        eval_rccsd_vjp(t1, t2, 0.0, lam_t_1, lam_t_2, no_amp_t1, no_amp_t2, &(*triples_cot));
        if (ccsd_f12_coupling) {
          std::vector<std::vector<double>> bc_t(oo), bvv_t(oo), bvo_t(oo), bov_t(oo);
          for (std::size_t i = 0; i < n_occ; ++i)
            for (std::size_t j = i; j < n_occ; ++j) {
              bc_t[i * n_occ + j].assign(vv, 0.0);
              bvv_t[i * n_occ + j].assign(vv, 0.0);
              bvo_t[i * n_occ + j].assign(n_vir * n_occ, 0.0);
              bov_t[i * n_occ + j].assign(n_occ * n_vir, 0.0);
            }
          apply_f12_pair_res_vjp(lam_t_1, lam_t_2, nullptr, &bc_t, &bvv_t, &bvo_t, &bov_t);
          pullback_c_raw(bc_t, *triples_cot);
          pullback_v_raw(bvv_t, bvo_t, bov_t, *triples_cot);
        }
      }

      // 8c. Pull back each requested component to exact Cartesian forces (-dE/dR).
      res.hf_forces = session.hf_forces();
      if (need_mp2_cabs_forces && options.enable_f12) {
        MolecularF12RiCotangents cabs_cot(n_occ_full, n_ri, n_aux);
        cabs_cot.bar_fock = cabs.bar_fock;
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
  if (cuda_engine) {
    if (compute_forces) {
      res.execution_backends =
          F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                               core::kHybridCudaBackend, core::kHybridCudaBackend};
    } else if (effective_triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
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

}  // namespace

MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options) {
  return compute_molecular_df_ccsd_f12b_impl(obs_system, cabs_system, df_aux_system, options, -1);
}

#if GENERATIVEQC_HAS_CUDA
MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options, int device_id) {
  return compute_molecular_df_ccsd_f12b_impl(obs_system, cabs_system, df_aux_system, options,
                                             device_id);
}
#endif

}  // namespace generativeqc::f12
