#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#ifndef __EMSCRIPTEN__
#include <mutex>
#include <thread>
#endif
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_coulomb_fit_cpu.hpp"
#include "f12/generated_f12_mp2_opp_spin_cpu.hpp"
#include "f12/generated_f12_mp2_same_spin_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_bar_q.hpp"
#include "posthf/f12_cabs_response.hpp"
#include "posthf/f12_canonical_response.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"
#include "runtime/f12_profile.hpp"
#include "tensor/cpu_gemm_compensated.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {
namespace {

struct CompensatedDouble {
  double hi{0.0};
  double lo{0.0};
};

inline void dd_add(CompensatedDouble& acc, double b) noexcept {
  const double s = acc.hi + b;
  const double v = s - acc.hi;
  const double e = (acc.hi - (s - v)) + (b - v);
  const double t = acc.lo + e;
  const double hi = s + t;
  acc.lo = (s - hi) + t;
  acc.hi = hi;
}

inline void dd_fma(CompensatedDouble& acc, double a, double b) noexcept {
  const double p = a * b;
  const double err = std::fma(a, b, -p);
  dd_add(acc, p);
  dd_add(acc, err);
}

tensor::CpuSymmetricEigenResult symmetric_eigen_precise(std::vector<double> matrix, std::size_t n,
                                                        const tensor::CpuLinalgPlan& plan) {
  if (tensor::resolve_cpu_linalg_provider(plan, true) == tensor::CpuLinalgProvider::scalar) {
    double scale = 0.0;
    (void)core::finite_max_abs(matrix, scale);
    if (scale > 0.0 && std::isfinite(scale)) {
      tensor::CpuLinalgPlan scalar_plan = plan;
      scalar_plan.provider = tensor::CpuLinalgProvider::scalar;
      const double cap = std::max(4.0 * std::numeric_limits<double>::epsilon() * scale, 1.0e-300);
      return tensor::cpu_symmetric_eigen(std::move(matrix), n, scalar_plan, cap);
    }
  }
  return tensor::cpu_symmetric_eigen(std::move(matrix), n, plan);
}

thread_local const tensor::CpuLinalgPlan* g_uhf_linalg_plan = nullptr;
thread_local bool g_uhf_use_compensated_gemm = false;
thread_local int g_uhf_cuda_device = -1;

class ScopedUhfLinalgPlan {
 public:
  explicit ScopedUhfLinalgPlan(const tensor::CpuLinalgPlan& plan, bool use_compensated_gemm = false,
                               int cuda_device_id = -1) noexcept
      : previous_(g_uhf_linalg_plan),
        previous_compensated_(g_uhf_use_compensated_gemm),
        previous_cuda_device_(g_uhf_cuda_device) {
    g_uhf_linalg_plan = &plan;
    g_uhf_use_compensated_gemm = use_compensated_gemm;
    g_uhf_cuda_device = cuda_device_id;
  }
  ~ScopedUhfLinalgPlan() noexcept {
    g_uhf_linalg_plan = previous_;
    g_uhf_use_compensated_gemm = previous_compensated_;
    g_uhf_cuda_device = previous_cuda_device_;
  }
  ScopedUhfLinalgPlan(const ScopedUhfLinalgPlan&) = delete;
  ScopedUhfLinalgPlan& operator=(const ScopedUhfLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
  int previous_cuda_device_;
};

// Under ill-conditioned inverse-Cholesky RI metrics (cond(J) ~ 1e10), fitted Coulomb
// amplitudes reach O(1e4..1e5) and robust DF F12 pair contractions cancel O(1e8..1e10)
// down to O(1). Portable double-double accumulation avoids O(1e-10 Ha) uncompensated
// scalar-GEMM rounding noise without affecting normal well-conditioned metrics.
void dispatch_uhf_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                       double alpha, const double* a, std::size_t lda, const double* b,
                       std::size_t ldb, double beta, double* c, std::size_t ldc) {
  if (g_uhf_use_compensated_gemm) {
#if GENERATIVEQC_HAS_CUDA
    if (g_uhf_cuda_device >= 0 && m * n >= 1024 && m * n * k >= 8192) {
      dd_gemm_cuda(g_uhf_cuda_device, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c,
                   ldc);
      return;
    }
#endif
    thread_local std::vector<double> a_buf;
    const double* a_rows = a;
    std::size_t a_stride = lda;
    if (trans_a) {
      a_buf.resize(m * k);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
          a_buf[i * k + p] = a[p * lda + i];
        }
      }
      a_rows = a_buf.data();
      a_stride = k;
    }
    thread_local std::vector<double> b_buf;
    const double* b_rows = b;
    std::size_t b_stride = ldb;
    if (!trans_b) {
      b_buf.resize(n * k);
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t p = 0; p < k; ++p) {
          b_buf[j * k + p] = b[p * ldb + j];
        }
      }
      b_rows = b_buf.data();
      b_stride = k;
    }
    for (std::size_t i = 0; i < m; ++i) {
      const double* ar = a_rows + i * a_stride;
      for (std::size_t j = 0; j < n; ++j) {
        const double* br = b_rows + j * b_stride;
        CompensatedDouble acc{};
        for (std::size_t p = 0; p < k; ++p) {
          dd_fma(acc, ar[p], br[p]);
        }
        const double sum = acc.hi + acc.lo;
        c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * sum;
      }
    }
    return;
  }
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_uhf_linalg_plan != nullptr ? *g_uhf_linalg_plan : default_plan;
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

void validate_matching_atoms_uhf(const core::System& a, const core::System& b, const char* label) {
  if (a.atoms.size() != b.atoms.size() || a.atoms.empty()) {
    throw std::invalid_argument(std::string("OBS and ") + label + " atom count mismatch");
  }
  for (std::size_t i = 0; i < a.atoms.size(); ++i) {
    if (a.atoms[i].atomic_number != b.atoms[i].atomic_number) {
      throw std::invalid_argument(std::string("OBS and ") + label + " atomic number mismatch");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (std::abs(a.atoms[i].position[axis] - b.atoms[i].position[axis]) > 1.0e-12) {
        throw std::invalid_argument(std::string("OBS and ") + label + " geometry mismatch");
      }
    }
  }
}

// Factor an F12 Coulomb metric (#3529): use the shared full-rank RI inverse-Cholesky
// whitener in the default regime (<= 1e-10) and preserve explicit spectral truncation (> 1e-10).
integrals::DensityFittingMetricFactor factor_uhf_f12_coulomb_metric(
    const std::vector<double>& metric, std::size_t naux, double metric_relative_threshold,
    bool retain_eigenpairs, const tensor::CpuLinalgPlan& plan) {
  F12ProfileScope prof("metric_factor_whiten");
  if (metric_relative_threshold <= 1.0e-10) {
    return integrals::factor_density_fitting_metric_ri_whitener(
        metric, naux, metric_relative_threshold, /*retry_relative_threshold=*/1.0e-12,
        /*residual_tolerance=*/2.0e-7, retain_eigenpairs, plan);
  }
  return integrals::factor_density_fitting_metric(metric, naux, metric_relative_threshold);
}

void apply_uhf_coulomb_metric_inverse(const integrals::DensityFittingMetricFactor& factor,
                                      const double* rhs, std::size_t cols, double* out,
                                      double alpha, double beta, const tensor::CpuLinalgPlan& plan,
                                      int cuda_device_id = -1, bool force_dd = false) {
  F12ProfileScope prof(factor.used_inverse_cholesky ? "metric_inv_invchol_dd" : "metric_inv_fp64");
  const std::size_t naux = factor.dimension;
  if (cols == 0 || naux == 0) return;
  // Match the RHF inverse-Cholesky compensated path when cond(J) > 1e7 so
  // W^T (W * rhs) avoids FP64 cancellation on ill-conditioned RI/JKFIT metrics.
  if (factor.used_inverse_cholesky) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_device_id >= 0 && cols >= 64) {
      apply_inv_cholesky_metric_inverse_dd_cuda(
          cuda_device_id, naux, cols, factor.inverse_square_root.data(), rhs, out, alpha, beta);
      return;
    }
#else
    (void)cuda_device_id;
#endif
    const double* w = factor.inverse_square_root.data();
    auto run_col_range = [&](std::size_t col_begin, std::size_t col_end) {
      constexpr std::size_t kScratchBytes = 1ULL * 1024ULL * 1024ULL;
      const std::size_t max_block_cols =
          std::max<std::size_t>(1, kScratchBytes / (naux * sizeof(CompensatedDouble)));
      const std::size_t range_cols = col_end - col_begin;
      std::vector<CompensatedDouble> whitened_blk(naux * std::min(range_cols, max_block_cols));
      for (std::size_t c0 = col_begin; c0 < col_end; c0 += max_block_cols) {
        const std::size_t blk = std::min(max_block_cols, col_end - c0);
        for (std::size_t p = 0; p < naux; ++p) {
          const double* wp = w + p * naux;
          CompensatedDouble* w_row = whitened_blk.data() + p * blk;
          for (std::size_t j = 0; j < blk; ++j) {
            CompensatedDouble acc{};
            const std::size_t c = c0 + j;
            for (std::size_t q = 0; q <= p; ++q) {
              if (wp[q] != 0.0) dd_fma(acc, wp[q], rhs[q * cols + c]);
            }
            w_row[j] = acc;
          }
        }
        for (std::size_t q = 0; q < naux; ++q) {
          double* out_row = out + q * cols + c0;
          for (std::size_t j = 0; j < blk; ++j) {
            CompensatedDouble acc{};
            for (std::size_t p = q; p < naux; ++p) {
              const double wpq = w[p * naux + q];
              if (wpq != 0.0) {
                const auto& wv = whitened_blk[p * blk + j];
                dd_fma(acc, wpq, wv.hi);
                if (wv.lo != 0.0) dd_fma(acc, wpq, wv.lo);
              }
            }
            const double val = alpha * (acc.hi + acc.lo);
            out_row[j] = (beta == 0.0) ? val : (beta * out_row[j] + val);
          }
        }
      }
    };
#ifndef __EMSCRIPTEN__
    const std::size_t hw = std::thread::hardware_concurrency();
    const std::size_t req_t =
        (plan.provider_threads > 1) ? static_cast<std::size_t>(plan.provider_threads) : hw;
    const std::size_t n_threads =
        (req_t > 1 && cols >= 32 && naux >= 32) ? std::min<std::size_t>({cols / 16, req_t, 16}) : 1;
    if (n_threads > 1) {
      std::mutex err_mu;
      std::exception_ptr first_err = nullptr;
      std::vector<std::thread> workers;
      struct JoinOnExit {
        std::vector<std::thread>& pool;
        ~JoinOnExit() noexcept {
          for (auto& th : pool) {
            if (th.joinable()) th.join();
          }
        }
      } join_guard{workers};
      workers.reserve(n_threads - 1);
      const std::size_t chunk = (cols + n_threads - 1) / n_threads;
      for (std::size_t t = 1; t < n_threads; ++t) {
        const std::size_t c0 = t * chunk;
        const std::size_t c1 = std::min(cols, c0 + chunk);
        if (c0 < c1) {
          workers.emplace_back([&, c0, c1] {
            try {
              run_col_range(c0, c1);
            } catch (...) {
              std::lock_guard<std::mutex> lk(err_mu);
              if (!first_err) first_err = std::current_exception();
            }
          });
        }
      }
      try {
        run_col_range(0, std::min(cols, chunk));
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
      for (auto& th : workers) th.join();
      if (first_err) std::rethrow_exception(first_err);
      return;
    }
#endif
    run_col_range(0, cols);
    return;
  }
  if (force_dd || (std::isfinite(factor.condition_number) && factor.condition_number > 1.0e7)) {
    std::vector<double> tmp(naux * cols, 0.0);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_device_id >= 0 && naux * cols >= 1024) {
      dd_gemm_cuda(cuda_device_id, false, false, naux, cols, naux, 1.0,
                   factor.inverse_square_root.data(), naux, rhs, cols, 0.0, tmp.data(), cols);
      dd_gemm_cuda(cuda_device_id, true, false, naux, cols, naux, alpha,
                   factor.inverse_square_root.data(), naux, tmp.data(), cols, beta, out, cols);
      return;
    }
#endif
    tensor::cpu_gemm_compensated(false, false, naux, cols, naux, 1.0,
                                 factor.inverse_square_root.data(), naux, rhs, cols, 0.0,
                                 tmp.data(), cols);
    tensor::cpu_gemm_compensated(true, false, naux, cols, naux, alpha,
                                 factor.inverse_square_root.data(), naux, tmp.data(), cols, beta,
                                 out, cols);
    return;
  }
  if (cols == 1) {
    std::vector<double> whitened(naux, 0.0);
    tensor::cpu_gemv('N', naux, naux, factor.inverse_square_root.data(), rhs, whitened.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemv('T', naux, naux, factor.inverse_square_root.data(), whitened.data(), out,
                     alpha, beta, plan);
    return;
  }
  constexpr std::size_t kScratchBytes = 4ULL * 1024ULL * 1024ULL;
  const std::size_t max_block_cols =
      std::max<std::size_t>(1, kScratchBytes / (naux * sizeof(double)));
  if (cols <= max_block_cols) {
    std::vector<double> whitened(naux * cols, 0.0);
    tensor::cpu_gemm('N', 'N', naux, cols, naux, factor.inverse_square_root.data(), rhs,
                     whitened.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', naux, cols, naux, factor.inverse_square_root.data(), whitened.data(),
                     out, alpha, beta, plan);
    return;
  }
  std::vector<double> rhs_blk(naux * max_block_cols, 0.0);
  std::vector<double> whitened_blk(naux * max_block_cols, 0.0);
  std::vector<double> out_blk(naux * max_block_cols, 0.0);
  for (std::size_t c0 = 0; c0 < cols; c0 += max_block_cols) {
    const std::size_t blk = std::min(max_block_cols, cols - c0);
    for (std::size_t a = 0; a < naux; ++a) {
      std::copy_n(rhs + a * cols + c0, blk, rhs_blk.data() + a * blk);
    }
    tensor::cpu_gemm('N', 'N', naux, blk, naux, factor.inverse_square_root.data(), rhs_blk.data(),
                     whitened_blk.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', naux, blk, naux, factor.inverse_square_root.data(),
                     whitened_blk.data(), out_blk.data(), 1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      double* dst = out + a * cols + c0;
      const double* src = out_blk.data() + a * blk;
      if (beta == 0.0) {
        for (std::size_t j = 0; j < blk; ++j) dst[j] = alpha * src[j];
      } else {
        for (std::size_t j = 0; j < blk; ++j) dst[j] = beta * dst[j] + alpha * src[j];
      }
    }
  }
}

// Portable 106-bit double-double helpers for ill-conditioned UHF CABS / RI-Fock assembly &
// pullback.
inline void uhf_dd_two_sum(double a, double b, double& hi, double& lo) noexcept {
  const double s = a + b;
  const double v = s - a;
  hi = s;
  lo = (a - (s - v)) + (b - v);
}

inline void uhf_dd_add_scalar_to_hilo(const std::vector<double>& a, const std::vector<double>& b_hi,
                                      const std::vector<double>& b_lo, std::vector<double>& out_hi,
                                      std::vector<double>& out_lo) {
  const std::size_t n = a.size();
  out_hi.resize(n);
  out_lo.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0.0, e = 0.0;
    uhf_dd_two_sum(a[i], b_hi[i], s, e);
    const double t = b_lo[i] + e;
    const double hi = s + t;
    out_hi[i] = hi;
    out_lo[i] = (s - hi) + t;
  }
}

void uhf_dd_accum_j_ao_panel(int cuda_device_id, std::size_t n_rows, std::size_t n_cols,
                             const double* ao_mnq, const double* q_hi, const double* q_lo,
                             double* j_hi_io, double* j_lo_io) {
  if (n_rows == 0 || n_cols == 0) return;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0) {
    accum_j_ao_dd_cuda(cuda_device_id, n_rows, n_cols, ao_mnq, q_hi, q_lo, j_hi_io, j_lo_io);
    return;
  }
#else
  (void)cuda_device_id;
#endif
  for (std::size_t r = 0; r < n_rows; ++r) {
    double hi = j_hi_io[r], lo = j_lo_io[r];
    const double* row = ao_mnq + r * n_cols;
    for (std::size_t c = 0; c < n_cols; ++c) {
      const double p1 = row[c] * q_hi[c];
      const double e1 = std::fma(row[c], q_hi[c], -p1) + row[c] * q_lo[c];
      const double s = hi + p1;
      const double v = s - hi;
      const double se = (hi - (s - v)) + (p1 - v);
      const double t = lo + e1 + se;
      hi = s + t;
      lo = t - (hi - s);
    }
    j_hi_io[r] = hi;
    j_lo_io[r] = lo;
  }
}

void uhf_dd_compute_jk_q_hilo(const integrals::DensityFittingMetricFactor& factor,
                              const std::vector<double>& raw_diag, std::vector<double>& q_hi,
                              std::vector<double>& q_lo) {
  const std::size_t naux = factor.dimension;
  q_hi.assign(naux, 0.0);
  q_lo.assign(naux, 0.0);
  if (naux == 0) return;
  const double* w = factor.inverse_square_root.data();
  const bool tri = factor.used_inverse_cholesky;
  std::vector<double> qw_hi(naux, 0.0), qw_lo(naux, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    double hi = 0.0, lo = 0.0;
    const double* wp = w + p * naux;
    const std::size_t q_end = tri ? (p + 1) : naux;
    for (std::size_t q = 0; q < q_end; ++q) {
      const double prod = wp[q] * raw_diag[q];
      const double pe = std::fma(wp[q], raw_diag[q], -prod);
      const double s = hi + prod;
      const double v = s - hi;
      const double se = (hi - (s - v)) + (prod - v);
      const double t = lo + pe + se;
      hi = s + t;
      lo = t - (hi - s);
    }
    qw_hi[p] = hi;
    qw_lo[p] = lo;
  }
  for (std::size_t p = 0; p < naux; ++p) {
    double hi = 0.0, lo = 0.0;
    const std::size_t q_begin = tri ? p : 0;
    for (std::size_t q = q_begin; q < naux; ++q) {
      const double wv = w[q * naux + p];
      const double p1 = wv * qw_hi[q];
      const double e1 = std::fma(wv, qw_hi[q], -p1) + wv * qw_lo[q];
      const double s = hi + p1;
      const double v = s - hi;
      const double se = (hi - (s - v)) + (p1 - v);
      const double t = lo + e1 + se;
      hi = s + t;
      lo = t - (hi - s);
    }
    q_hi[p] = hi;
    q_lo[p] = lo;
  }
}

void uhf_dd_bilateral_transform(int cuda_device_id, bool trans_c, std::size_t n_ao, std::size_t m_l,
                                std::size_t m_r, const double* c_l, const double* c_r,
                                const double* m_hi, const double* m_lo, double beta, double* out) {
  if (n_ao == 0 || m_l == 0 || m_r == 0) return;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0) {
    dd_bilateral_transform_cuda(cuda_device_id, trans_c, n_ao, m_l, m_r, c_l, c_r, m_hi, m_lo, beta,
                                out);
    return;
  }
#else
  (void)cuda_device_id;
#endif
  auto dd_fma = [](double& hi, double& lo, double a, double b) noexcept {
    const double p = a * b;
    const double pe = std::fma(a, b, -p);
    const double s = hi + p;
    const double v = s - hi;
    const double se = (hi - (s - v)) + (p - v);
    const double t = lo + pe + se;
    hi = s + t;
    lo = t - (hi - s);
  };
  auto dd_fma_hilo = [&](double& hi, double& lo, double a, double bhi, double blo) noexcept {
    dd_fma(hi, lo, a, bhi);
    lo = std::fma(a, blo, lo);
    const double nh = hi + lo;
    lo = (hi - nh) + lo;
    hi = nh;
  };
  std::vector<double> t_hi(n_ao * m_r, 0.0), t_lo(n_ao * m_r, 0.0);
  if (!trans_c) {
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const double* mh_row = m_hi + mu * n_ao;
      const double* ml_row = m_lo ? (m_lo + mu * n_ao) : nullptr;
      for (std::size_t q = 0; q < m_r; ++q) {
        double hi = 0.0, lo = 0.0;
        for (std::size_t nu = 0; nu < n_ao; ++nu) {
          const double cv = c_r[nu * m_r + q];
          if (ml_row) {
            dd_fma_hilo(hi, lo, cv, mh_row[nu], ml_row[nu]);
          } else {
            dd_fma(hi, lo, mh_row[nu], cv);
          }
        }
        t_hi[mu * m_r + q] = hi;
        t_lo[mu * m_r + q] = lo;
      }
    }
    for (std::size_t p = 0; p < m_l; ++p) {
      for (std::size_t q = 0; q < m_r; ++q) {
        double hi = 0.0, lo = 0.0;
        for (std::size_t mu = 0; mu < n_ao; ++mu) {
          dd_fma_hilo(hi, lo, c_l[mu * m_l + p], t_hi[mu * m_r + q], t_lo[mu * m_r + q]);
        }
        const double val = hi + lo;
        const std::size_t idx = p * m_r + q;
        out[idx] = (beta == 0.0) ? val : (beta * out[idx] + val);
      }
    }
  } else {
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const double* cl_row = c_l + mu * m_l;
      for (std::size_t q = 0; q < m_r; ++q) {
        double hi = 0.0, lo = 0.0;
        for (std::size_t p = 0; p < m_l; ++p) {
          if (m_lo) {
            dd_fma_hilo(hi, lo, cl_row[p], m_hi[p * m_r + q], m_lo[p * m_r + q]);
          } else {
            dd_fma(hi, lo, cl_row[p], m_hi[p * m_r + q]);
          }
        }
        t_hi[mu * m_r + q] = hi;
        t_lo[mu * m_r + q] = lo;
      }
    }
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const double* th_row = t_hi.data() + mu * m_r;
      const double* tl_row = t_lo.data() + mu * m_r;
      for (std::size_t nu = 0; nu < n_ao; ++nu) {
        const double* cr_row = c_r + nu * m_r;
        double hi = 0.0, lo = 0.0;
        for (std::size_t q = 0; q < m_r; ++q) {
          dd_fma_hilo(hi, lo, cr_row[q], th_row[q], tl_row[q]);
        }
        const double val = hi + lo;
        const std::size_t idx = mu * n_ao + nu;
        out[idx] = (beta == 0.0) ? val : (beta * out[idx] + val);
      }
    }
  }
}

struct UhfDd {
  double hi{0.0};
  double lo{0.0};
};

inline UhfDd uhf_dd_two_sum(double a, double b) noexcept {
  const double s = a + b;
  const double v = s - a;
  return {s, (a - (s - v)) + (b - v)};
}

inline UhfDd uhf_dd_quick_two_sum(double a, double b) noexcept {
  const double s = a + b;
  return {s, b - (s - a)};
}

inline UhfDd uhf_dd_two_prod(double a, double b) noexcept {
  const double p = a * b;
  return {p, std::fma(a, b, -p)};
}

inline UhfDd uhf_dd_add(UhfDd a, UhfDd b) noexcept {
  const UhfDd s = uhf_dd_two_sum(a.hi, b.hi);
  const UhfDd t = uhf_dd_two_sum(a.lo, b.lo);
  const UhfDd c = uhf_dd_quick_two_sum(s.hi, s.lo + t.hi);
  return uhf_dd_quick_two_sum(c.hi, c.lo + t.lo);
}

inline UhfDd uhf_dd_sub(UhfDd a, UhfDd b) noexcept { return uhf_dd_add(a, {-b.hi, -b.lo}); }

inline UhfDd uhf_dd_mul(UhfDd a, UhfDd b) noexcept {
  const UhfDd p = uhf_dd_two_prod(a.hi, b.hi);
  return uhf_dd_quick_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

inline UhfDd uhf_dd_div(UhfDd a, UhfDd b) noexcept {
  const double q1 = a.hi / b.hi;
  const UhfDd r = uhf_dd_sub(a, uhf_dd_mul({q1, 0.0}, b));
  const double q2 = r.hi / b.hi;
  const UhfDd r2 = uhf_dd_sub(r, uhf_dd_mul({q2, 0.0}, b));
  const double q3 = r2.hi / b.hi;
  const UhfDd s = uhf_dd_quick_two_sum(q1, q2);
  return uhf_dd_add(s, {q3, 0.0});
}

inline UhfDd uhf_dd_sqrt(UhfDd a) noexcept {
  if (a.hi <= 0.0) return {0.0, 0.0};
  const double x = std::sqrt(a.hi);
  const UhfDd sq = uhf_dd_two_prod(x, x);
  const UhfDd diff = uhf_dd_sub(a, sq);
  return uhf_dd_quick_two_sum(x, diff.hi / (2.0 * x));
}

void uhf_dd_chain_right(int cuda_device_id, bool trans_b, std::size_t n_ao, std::size_t m_mid,
                        std::size_t n_out, const double* m_hi, const double* m_lo,
                        const double* c_mat, const double* b_mat, double beta, double* out_hi,
                        double* out_lo = nullptr) {
  if (n_ao == 0 || m_mid == 0 || n_out == 0) return;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0) {
    dd_chain_right_cuda(cuda_device_id, trans_b, n_ao, m_mid, n_out, m_hi, m_lo, c_mat, b_mat, beta,
                        out_hi, out_lo);
    return;
  }
#else
  (void)cuda_device_id;
#endif
  auto dd_fma = [](double& hi, double& lo, double a, double b) noexcept {
    const double p = a * b;
    const double pe = std::fma(a, b, -p);
    const double s = hi + p;
    const double v = s - hi;
    const double se = (hi - (s - v)) + (p - v);
    const double t = lo + pe + se;
    hi = s + t;
    lo = t - (hi - s);
  };
  auto dd_fma_hilo = [&](double& hi, double& lo, double a, double bhi, double blo) noexcept {
    dd_fma(hi, lo, a, bhi);
    lo = std::fma(a, blo, lo);
    const double nh = hi + lo;
    lo = (hi - nh) + lo;
    hi = nh;
  };
  std::vector<double> t_hi(n_ao * m_mid, 0.0), t_lo(n_ao * m_mid, 0.0);
  for (std::size_t mu = 0; mu < n_ao; ++mu) {
    const double* mh_row = m_hi + mu * n_ao;
    const double* ml_row = m_lo ? (m_lo + mu * n_ao) : nullptr;
    for (std::size_t p = 0; p < m_mid; ++p) {
      double hi = 0.0, lo = 0.0;
      for (std::size_t nu = 0; nu < n_ao; ++nu) {
        const double cv = c_mat[nu * m_mid + p];
        if (ml_row) {
          dd_fma_hilo(hi, lo, cv, mh_row[nu], ml_row[nu]);
        } else {
          dd_fma(hi, lo, mh_row[nu], cv);
        }
      }
      t_hi[mu * m_mid + p] = hi;
      t_lo[mu * m_mid + p] = lo;
    }
  }
  for (std::size_t mu = 0; mu < n_ao; ++mu) {
    const double* th_row = t_hi.data() + mu * m_mid;
    const double* tl_row = t_lo.data() + mu * m_mid;
    for (std::size_t q = 0; q < n_out; ++q) {
      double hi = 0.0, lo = 0.0;
      for (std::size_t p = 0; p < m_mid; ++p) {
        const double bv = trans_b ? b_mat[q * m_mid + p] : b_mat[p * n_out + q];
        dd_fma_hilo(hi, lo, bv, th_row[p], tl_row[p]);
      }
      const std::size_t idx = mu * n_out + q;
      if (out_lo != nullptr) {
        if (beta == 0.0) {
          out_hi[idx] = hi;
          out_lo[idx] = lo;
        } else {
          const UhfDd sum = uhf_dd_add({beta * out_hi[idx], beta * out_lo[idx]}, {hi, lo});
          out_hi[idx] = sum.hi;
          out_lo[idx] = sum.lo;
        }
      } else {
        const double val = hi + lo;
        out_hi[idx] = (beta == 0.0) ? val : (beta * out_hi[idx] + val);
      }
    }
  }
}

void uhf_dd_gemm_hilo(int cuda_device_id, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                      std::size_t k, double alpha, const double* a_hi, const double* a_lo,
                      std::size_t lda, const double* b_hi, const double* b_lo, std::size_t ldb,
                      double beta, double* c_hi, double* c_lo, std::size_t ldc) {
  if (m == 0 || n == 0) return;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0) {
    dd_gemm_hilo_cuda(cuda_device_id, trans_a, trans_b, m, n, k, alpha, a_hi, a_lo, lda, b_hi, b_lo,
                      ldb, beta, c_hi, c_lo, ldc);
    return;
  }
#else
  (void)cuda_device_id;
#endif
  detail::cabs_gemm_hilo_cpu(trans_a, trans_b, m, n, k, alpha, a_hi, a_lo, lda, b_hi, b_lo, ldb,
                             beta, c_hi, c_lo, ldc);
}

void uhf_dd_compute_exchange_ri(int cuda_device_id,
                                const integrals::DensityFittingMetricFactor& factor,
                                const std::vector<double>& raw_occ, std::size_t n_occ_s,
                                std::size_t n_ri, std::vector<double>& ex_out) {
  ex_out.assign(n_ri * n_ri, 0.0);
  const std::size_t naux = factor.dimension;
  if (n_occ_s == 0 || n_ri == 0 || naux == 0) return;
  const std::size_t cols = n_occ_s * n_ri;
  std::vector<double> b_occ(naux * cols, 0.0);
  if (factor.used_inverse_cholesky) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_device_id >= 0) {
      whiten_triangular_dd_cuda(cuda_device_id, naux, cols, factor.inverse_square_root.data(),
                                raw_occ.data(), /*trans_rhs=*/false, /*upper_transpose=*/false,
                                b_occ.data());
      dd_gram_bt_b_cuda(cuda_device_id, naux * n_occ_s, n_ri, b_occ.data(), ex_out.data());
      return;
    }
#endif
    const double* w_lo = factor.inverse_square_root.data();
    for (std::size_t p = 0; p < naux; ++p) {
      const double* wp = w_lo + p * naux;
      for (std::size_t col = 0; col < cols; ++col) {
        double hi = 0.0, lo = 0.0;
        for (std::size_t q = 0; q <= p; ++q) {
          const double rv = raw_occ[q * cols + col];
          const double p1 = wp[q] * rv;
          const double e1 = std::fma(wp[q], rv, -p1);
          const double s = hi + p1;
          const double v = s - hi;
          const double se = (hi - (s - v)) + (p1 - v);
          const double t = lo + e1 + se;
          hi = s + t;
          lo = t - (hi - s);
        }
        b_occ[p * cols + col] = hi + lo;
      }
    }
    tensor::cpu_gemm_compensated(true, false, n_ri, n_ri, naux * n_occ_s, 1.0, b_occ.data(), n_ri,
                                 b_occ.data(), n_ri, 0.0, ex_out.data(), n_ri);
    return;
  }
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0) {
    dd_gemm_cuda(cuda_device_id, false, false, naux, cols, naux, 1.0,
                 factor.inverse_square_root.data(), naux, raw_occ.data(), cols, 0.0, b_occ.data(),
                 cols);
    dd_gram_bt_b_cuda(cuda_device_id, naux * n_occ_s, n_ri, b_occ.data(), ex_out.data());
    return;
  }
#else
  (void)cuda_device_id;
#endif
  tensor::cpu_gemm_compensated(false, false, naux, cols, naux, 1.0,
                               factor.inverse_square_root.data(), naux, raw_occ.data(), cols, 0.0,
                               b_occ.data(), cols);
  tensor::cpu_gemm_compensated(true, false, n_ri, n_ri, naux * n_occ_s, 1.0, b_occ.data(), n_ri,
                               b_occ.data(), n_ri, 0.0, ex_out.data(), n_ri);
}

double uhf_max_matrix_skew(const std::vector<double>& mat, std::size_t n) noexcept {
  double mx = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      if (!core::update_finite_max_abs(mx, mat[i * n + j] - mat[j * n + i])) {
        return std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
  return mx;
}

bool uhf_diag_fock_skew_enabled() noexcept {
  const char* v = std::getenv("GQC_F12_DIAG_FOCK_SKEW");
  return v != nullptr && v[0] == '1';
}

std::vector<double> uhf_coulomb_metric_inverse_pullback(
    const std::vector<double>& metric, const integrals::DensityFittingMetricFactor& factor,
    const std::vector<double>& bar_j_inv, double metric_relative_threshold,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = factor.dimension;
  if (factor.effective_rank == naux && factor.response_valid) {
    return integrals::density_fitting_full_rank_inverse_response(factor, bar_j_inv, plan);
  }
  std::vector<double> j_inv(naux * naux, 0.0);
  tensor::cpu_gemm('T', 'N', naux, naux, naux, factor.inverse_square_root.data(),
                   factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
  return integrals::density_fitting_metric_response(metric, j_inv, bar_j_inv, naux,
                                                    metric_relative_threshold,
                                                    tensor::SymmetricMatrixFunction::pseudoinverse);
}

std::vector<double> uhf_coulomb_metric_whitener_pullback(
    const std::vector<double>& metric, const integrals::DensityFittingMetricFactor& factor,
    const std::vector<double>& bar_w, double metric_relative_threshold,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = factor.dimension;
  if (factor.effective_rank == naux && factor.response_valid &&
      (factor.used_inverse_cholesky || !factor.eigenvalues.empty())) {
    return integrals::density_fitting_ri_whitener_response(factor, bar_w, plan);
  }
  return integrals::density_fitting_metric_response(metric, factor.inverse_square_root, bar_w, naux,
                                                    metric_relative_threshold,
                                                    tensor::SymmetricMatrixFunction::inverse_sqrt);
}

std::vector<double> uhf_coulomb_metric_cholesky_gram_pullback(
    const integrals::DensityFittingMetricFactor& factor, const std::vector<double>& m_mat,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = factor.dimension;
  std::vector<double> k_mat(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    k_mat[i * n + i] = -0.5 * m_mat[i * n + i];
    for (std::size_t j = 0; j < i; ++j) {
      const double v = -0.5 * m_mat[i * n + j];
      k_mat[i * n + j] = v;
      k_mat[j * n + i] = v;
    }
  }
  std::vector<double> tmp(n * n, 0.0);
  std::vector<double> bar_j(n * n, 0.0);
  tensor::cpu_gemm('T', 'N', n, n, n, factor.inverse_square_root.data(), k_mat.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), factor.inverse_square_root.data(), bar_j.data(),
                   1.0, 0.0, plan);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double s = std::midpoint(bar_j[i * n + j], bar_j[j * n + i]);
      bar_j[i * n + j] = s;
      bar_j[j * n + i] = s;
    }
  }
  return bar_j;
}

struct DfUhfResult {
  double total_energy{0.0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_mo{0};
  std::size_t nbf{0};
  std::size_t naux{0};
  std::size_t iterations{0};
  std::size_t stability_restarts{0};
  double metric_relative_threshold{1.0e-10};
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double homo_energy_alpha{0.0};
  double homo_energy_beta{0.0};
  bool has_spin_resolved_homo{false};
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::vector<double> mo_alpha;    // [nbf, n_mo]
  std::vector<double> mo_beta;     // [nbf, n_mo]
  std::vector<double> eps_alpha;   // [n_mo]
  std::vector<double> eps_beta;    // [n_mo]
  std::vector<double> b_mo_alpha;  // [naux, n_mo, n_mo] whitened JK DF tensor in alpha MO basis
  std::vector<double> b_mo_beta;   // [naux, n_mo, n_mo] whitened JK DF tensor in beta MO basis
  integrals::IntegralData one_e;
  integrals::DensityFittingIntegralData df;
  integrals::DensityFittingMetricFactor metric_factor;
};

bool same_fitted_slater_uhf(const integrals::FittedSlater& a,
                            const integrals::FittedSlater& b) noexcept {
  for (int k = 0; k < 6; ++k) {
    if (a.exponent[k] != b.exponent[k] || a.coefficient[k] != b.coefficient[k]) return false;
  }
  return true;
}

integrals::DensityFittingIntegralData build_coul_df_uhf(int cuda_device_id,
                                                        const core::System& orbital_system,
                                                        const core::System& auxiliary_system,
                                                        bool compute_metric = true,
                                                        bool compute_three_center = true) {
  F12ProfileScope prof("df_2c3c_coul");
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && integrals::supports_df_i_cuda(orbital_system, auxiliary_system)) {
    return integrals::build_density_fitting_integrals_cuda(
        cuda_device_id, orbital_system, auxiliary_system, compute_metric, compute_three_center);
  }
#else
  (void)cuda_device_id;
  (void)compute_metric;
  (void)compute_three_center;
#endif
  return integrals::build_density_fitting_integrals(orbital_system, auxiliary_system, false, 0.0);
}

integrals::DensityFittingIntegralData build_f12_df_uhf(
    int cuda_device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    integrals::GeminalProduct op, const integrals::FittedSlater& left,
    const integrals::FittedSlater& right, bool compute_metric = true,
    bool compute_three_center = true) {
  F12ProfileScope prof("df_2c3c_f12");
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && same_fitted_slater_uhf(left, right) &&
      integrals::supports_df_i_cuda(orbital_system, auxiliary_system)) {
    return integrals::build_f12_density_fitting_integrals_cuda(
        cuda_device_id, orbital_system, auxiliary_system, op, left, compute_metric,
        compute_three_center);
  }
#else
  (void)cuda_device_id;
  (void)compute_metric;
  (void)compute_three_center;
#endif
  return integrals::build_f12_density_fitting_integrals(orbital_system, auxiliary_system, op, left,
                                                        right, false);
}

std::vector<double> contract_coul_df_deriv_uhf(int cuda_device_id,
                                               const core::System& orbital_system,
                                               const core::System& auxiliary_system,
                                               std::span<const double> metric_weights,
                                               std::span<const double> three_center_weights) {
  F12ProfileScope prof("deriv_contract_coul");
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && integrals::supports_df_i_cuda(orbital_system, auxiliary_system)) {
    return integrals::contract_weighted_density_fitting_derivative_cuda(
        cuda_device_id, orbital_system, auxiliary_system, metric_weights, three_center_weights);
  }
#else
  (void)cuda_device_id;
#endif
  std::vector<double> zero_m, zero_3c;
  if (metric_weights.empty()) {
    const std::size_t na = molecule::ao_count(auxiliary_system);
    zero_m.assign(na * na, 0.0);
    metric_weights = zero_m;
  }
  if (three_center_weights.empty()) {
    const std::size_t nb = molecule::ao_count(orbital_system);
    const std::size_t na = molecule::ao_count(auxiliary_system);
    zero_3c.assign(nb * nb * na, 0.0);
    three_center_weights = zero_3c;
  }
  return integrals::contract_weighted_density_fitting_derivative(
      orbital_system, auxiliary_system, metric_weights, three_center_weights);
}

std::vector<double> contract_f12_df_deriv_uhf(
    int cuda_device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    integrals::GeminalProduct op, const integrals::FittedSlater& left,
    const integrals::FittedSlater& right, std::span<const double> metric_weights,
    std::span<const double> three_center_weights) {
  F12ProfileScope prof("deriv_contract_f12");
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && same_fitted_slater_uhf(left, right) &&
      integrals::supports_df_i_cuda(orbital_system, auxiliary_system)) {
    return integrals::contract_weighted_f12_density_fitting_derivative_cuda(
        cuda_device_id, orbital_system, auxiliary_system, op, left, metric_weights,
        three_center_weights);
  }
#else
  (void)cuda_device_id;
#endif
  return integrals::contract_weighted_f12_density_fitting_derivative(
      orbital_system, auxiliary_system, op, left, right, metric_weights, three_center_weights);
}

}  // namespace

scf::DfUhfStabilitySolveResult detail::solve_f12_df_uhf(const core::System& obs_system,
                                                        const core::System& jk_aux_system,
                                                        const MolecularDfMp2F12Options& options,
                                                        int cuda_device_id) {
  scf::DfUhfStabilitySolveOptions scf_opts{};
  scf_opts.metric_relative_threshold = options.metric_relative_threshold;
  scf_opts.scf_energy_tolerance = options.scf_energy_tolerance;
  scf_opts.scf_orthonormal_commutator_tolerance =
      std::min(1.0e-9, std::max(1.0e-12, 0.1 * options.scf_density_tolerance));
  scf_opts.scf_max_iterations = options.scf_max_iterations;
  scf_opts.check_internal_stability = options.enforce_internal_stability;
  scf_opts.follow_instability = options.enforce_internal_stability;
  std::vector<double> zero_beta_density;
  if (!options.initial_density_alpha.empty() && !options.initial_density_beta.empty()) {
    scf_opts.initial_density_alpha = &options.initial_density_alpha;
    scf_opts.initial_density_beta = &options.initial_density_beta;
  } else if (!options.initial_density_alpha.empty() && options.initial_density_beta.empty()) {
    int n_elec = obs_system.electron_count;
    if (n_elec <= 0) {
      int z_sum = 0;
      for (const auto& a : obs_system.atoms) z_sum += (a.atomic_number - a.ecp_core);
      n_elec = z_sum - obs_system.charge;
    }
    const int n_unpaired = static_cast<int>(obs_system.multiplicity) - 1;
    if (n_elec == n_unpaired) {
      // Zero-beta UHF state (e.g. triplet H2): preserve the alpha-only caller seed with a zero
      // beta density matrix instead of silently dropping it.
      zero_beta_density.assign(options.initial_density_alpha.size(), 0.0);
      scf_opts.initial_density_alpha = &options.initial_density_alpha;
      scf_opts.initial_density_beta = &zero_beta_density;
    } else {
      throw std::invalid_argument(
          "DF-UHF initial_density_alpha supplied without initial_density_beta for nonzero beta "
          "occupation");
    }
  } else if (options.initial_density_alpha.empty() && !options.initial_density_beta.empty()) {
    throw std::invalid_argument(
        "DF-UHF initial_density_beta supplied without initial_density_alpha");
  }
  scf_opts.stability = options.stability_options;
  scf_opts.stability.linalg_plan = options.linalg_plan;
  scf_opts.linalg_plan = options.linalg_plan;
  scf_opts.cuda_device_id = cuda_device_id;

  F12ProfileScope prof("df_scf");
  return scf::run_df_uhf_with_stability_cpu(obs_system, jk_aux_system, scf_opts);
}

namespace {

DfUhfResult run_open_shell_df_uhf(const core::System& obs_system, const core::System& df_aux_system,
                                  bool include_derivatives, const MolecularDfMp2F12Options& options,
                                  int cuda_device_id = -1) {
  if (obs_system.multiplicity < 1) {
    throw std::invalid_argument("DF-UHF requires multiplicity >= 1");
  }
  const auto solved = detail::solve_f12_df_uhf(obs_system, df_aux_system, options, cuda_device_id);
  const std::size_t n_occ_alpha = solved.n_occ_a;
  const std::size_t n_occ_beta = solved.n_occ_b;
  const std::size_t n_mo = solved.n_mo;
  const std::size_t nbf = solved.nbf;
  if (n_mo <= n_occ_alpha) {
    throw std::invalid_argument("OBS has insufficient linearly independent orbitals for UHF");
  }
  if (include_derivatives && n_mo < nbf) {
    throw std::runtime_error(
        "DF-UHF analytic forces with discarded OBS overlap modes are unsupported "
        "(retained-subspace rotation contribution would be omitted)");
  }

  integrals::IntegralData one_e;
  if (include_derivatives) {
    F12ProfileScope prof("1e_int_deriv");
    one_e = integrals::build_integrals(obs_system, true, false, cuda_device_id);
  } else {
    one_e.nbf = nbf;
    one_e.overlap = solved.overlap;
  }
  std::size_t naux = 0;
  std::vector<double> b_mo_alpha, b_mo_beta;
  integrals::DensityFittingIntegralData df;
  integrals::DensityFittingMetricFactor metric_factor;
  if (include_derivatives) {
    df = build_coul_df_uhf(cuda_device_id, obs_system, df_aux_system, true, true);
    naux = df.naux;
    metric_factor =
        factor_uhf_f12_coulomb_metric(df.metric, naux, options.metric_relative_threshold,
                                      /*retain_eigenpairs=*/false, options.linalg_plan);
    const std::size_t nbf_sq = nbf * nbf;
    std::vector<double> b_tensor(naux * nbf_sq, 0.0);
    if (metric_factor.used_inverse_cholesky) {
#if GENERATIVEQC_HAS_CUDA
      if (cuda_device_id >= 0 && naux > 0 && nbf_sq > 0) {
        whiten_triangular_dd_cuda(cuda_device_id, naux, nbf_sq,
                                  metric_factor.inverse_square_root.data(), df.three_center.data(),
                                  /*trans_rhs=*/true,
                                  /*upper_transpose=*/false, b_tensor.data());
      } else
#endif
      {
        const double* w = metric_factor.inverse_square_root.data();
        auto run_p = [&](std::size_t tid, std::size_t active) {
          for (std::size_t p = tid; p < naux; p += active) {
            const double* wp = w + p * naux;
            double* dst = b_tensor.data() + p * nbf_sq;
            for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
              const double* tc = df.three_center.data() + mn * naux;
              CompensatedDouble acc{};
              for (std::size_t q = 0; q <= p; ++q) {
                if (wp[q] != 0.0) {
                  dd_fma(acc, wp[q], tc[q]);
                }
              }
              dst[mn] = acc.hi + acc.lo;
            }
          }
        };
#ifndef __EMSCRIPTEN__
        const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        const std::size_t nt =
            (hw > 1 && naux >= 16 && nbf_sq >= 64) ? std::min<std::size_t>({naux, hw, 16}) : 1;
        if (nt > 1) {
          std::mutex err_mu;
          std::exception_ptr first_err = nullptr;
          std::vector<std::thread> pool;
          struct JoinOnExit {
            std::vector<std::thread>& workers;
            ~JoinOnExit() noexcept {
              for (auto& th : workers) {
                if (th.joinable()) th.join();
              }
            }
          } join_guard{pool};
          pool.reserve(nt - 1);
          for (std::size_t t = 1; t < nt; ++t) {
            pool.emplace_back([&, t] {
              try {
                run_p(t, nt);
              } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
              }
            });
          }
          try {
            run_p(0, nt);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
          }
          for (auto& th : pool) th.join();
          if (first_err) std::rethrow_exception(first_err);
        } else
#endif
        {
          run_p(0, 1);
        }
      }
    } else {
      tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, metric_factor.inverse_square_root.data(),
                       df.three_center.data(), b_tensor.data(), 1.0, 0.0, options.linalg_plan);
    }
    b_mo_alpha.assign(naux * n_mo * n_mo, 0.0);
    b_mo_beta.assign(naux * n_mo * n_mo, 0.0);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_device_id >= 0 && naux > 0 && nbf > 0 && n_mo > 0) {
      transform_aux_ao_to_mo_cuda(cuda_device_id, b_tensor.data(), naux, nbf, solved.c_alpha, n_mo,
                                  b_mo_alpha.data());
      transform_aux_ao_to_mo_cuda(cuda_device_id, b_tensor.data(), naux, nbf, solved.c_beta, n_mo,
                                  b_mo_beta.data());
    } else
#endif
    {
      std::vector<double> half(nbf * n_mo, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = b_tensor.data() + p * nbf_sq;
        tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, solved.c_alpha.data(), half.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, solved.c_alpha.data(), half.data(),
                         b_mo_alpha.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
        tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, solved.c_beta.data(), half.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, solved.c_beta.data(), half.data(),
                         b_mo_beta.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
      }
    }
  }

  double homo_e = n_occ_alpha > 0 ? solved.eps_alpha[n_occ_alpha - 1] : 0.0;
  if (n_occ_beta > 0) {
    homo_e = (n_occ_alpha > 0) ? std::max(homo_e, solved.eps_beta[n_occ_beta - 1])
                               : solved.eps_beta[n_occ_beta - 1];
  }
  double lumo_e = (n_occ_alpha < n_mo) ? solved.eps_alpha[n_occ_alpha] : 0.0;
  if (n_occ_beta < n_mo) {
    lumo_e = (n_occ_alpha < n_mo) ? std::min(lumo_e, solved.eps_beta[n_occ_beta])
                                  : solved.eps_beta[n_occ_beta];
  }

  DfUhfResult out;
  out.total_energy = solved.total_energy;
  out.n_occ_alpha = n_occ_alpha;
  out.n_occ_beta = n_occ_beta;
  out.n_mo = n_mo;
  out.nbf = nbf;
  out.naux = naux;
  out.iterations = solved.scf_iterations;
  out.stability_restarts = solved.stability_restarts;
  out.metric_relative_threshold = options.metric_relative_threshold;
  out.homo_energy = homo_e;
  out.lumo_energy = lumo_e;
  out.homo_energy_alpha = n_occ_alpha > 0 ? solved.eps_alpha[n_occ_alpha - 1] : 0.0;
  out.homo_energy_beta = n_occ_beta > 0 ? solved.eps_beta[n_occ_beta - 1] : 0.0;
  out.has_spin_resolved_homo = (n_occ_alpha > 0 && n_occ_beta > 0);
  out.s_squared = solved.s_squared;
  out.spin_contamination = solved.delta_s_squared;
  if (options.enforce_internal_stability) {
    out.internal_stability = solved.stability;
  }
  out.mo_alpha = solved.c_alpha;
  out.mo_beta = solved.c_beta;
  out.eps_alpha = solved.eps_alpha;
  out.eps_beta = solved.eps_beta;
  out.b_mo_alpha = std::move(b_mo_alpha);
  out.b_mo_beta = std::move(b_mo_beta);
  if (include_derivatives) {
    out.one_e = std::move(one_e);
    out.df = std::move(df);
    out.metric_factor = std::move(metric_factor);
  } else {
    out.one_e.nbf = one_e.nbf;
    out.one_e.overlap = std::move(one_e.overlap);
  }
  return out;
}

std::vector<std::vector<double>> transform_occ_ri_three_center_uhf(
    const std::vector<double>& ao_three_center, std::size_t n_ao, std::size_t n_aux,
    const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri, std::size_t n_occ,
    std::size_t n_ri, const tensor::CpuLinalgPlan& plan, int cuda_device_id = -1,
    std::size_t device_budget_bytes = 0, bool compensated_c_ri = false, std::size_t n_occ_ao = 0) {
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && n_occ > 0 && n_ao > 0 && n_aux > 0 && n_ri > 0) {
    std::vector<std::vector<double>> by_occ;
    transform_occ_ri_three_center_cuda(cuda_device_id, ao_three_center.data(), n_ao, n_aux,
                                       c_occ_ri, c_ri, n_occ, n_ri, by_occ, device_budget_bytes,
                                       compensated_c_ri, n_occ_ao);
    return by_occ;
  }
#else
  (void)cuda_device_id;
  (void)device_budget_bytes;
  (void)n_occ_ao;
#endif
  F12ProfileScope prof("ao_to_mo_proj");
  std::vector<std::vector<double>> by_occ(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
  if (n_occ == 0 || n_ao == 0 || n_aux == 0 || n_ri == 0) {
    return by_occ;
  }
  const std::size_t ao_aux = n_ao * n_aux;
  std::vector<double> half(n_occ * ao_aux, 0.0);
  tensor::cpu_gemm('T', 'N', n_occ, ao_aux, n_ao, c_occ_ri.data(), ao_three_center.data(),
                   half.data(), 1.0, 0.0, plan);
  std::vector<double> tmp(n_ri * n_aux, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    if (compensated_c_ri) {
      tensor::cpu_gemm_compensated(true, false, n_ri, n_aux, n_ao, 1.0, c_ri.data(), n_ri,
                                   half.data() + i * ao_aux, n_aux, 0.0, tmp.data(), n_aux);
    } else {
      tensor::cpu_gemm('T', 'N', n_ri, n_aux, n_ao, c_ri.data(), half.data() + i * ao_aux,
                       tmp.data(), 1.0, 0.0, plan);
    }
    double* dst_i = by_occ[i].data();
    for (std::size_t r = 0; r < n_ri; ++r) {
      const double* row_r = tmp.data() + r * n_aux;
      for (std::size_t p = 0; p < n_aux; ++p) {
        dst_i[p * n_ri + r] = row_r[p];
      }
    }
  }
  return by_occ;
}

struct AuxShellTileUhf {
  std::size_t shell_begin{0};
  std::size_t shell_end{0};
  std::size_t row_begin{0};
  std::size_t row_count{0};
};

std::size_t shell_ao_width_uhf(const core::Shell& shell, generativeqc_basis_representation repr) {
  const int l = shell.angular_momentum;
  if (repr == GENERATIVEQC_BASIS_SPHERICAL) {
    return static_cast<std::size_t>(2 * l + 1);
  }
  return static_cast<std::size_t>(((l + 1) * (l + 2)) / 2);
}

std::vector<AuxShellTileUhf> plan_auxiliary_shell_tiles_uhf(
    const core::System& aux_system, std::size_t n_ri_ao, std::size_t panel_allowed_bytes,
    std::size_t resident_mo_bytes, std::size_t total_allowed_bytes, bool enforce_budget,
    std::size_t max_aux_tile_rows, const char* phase_name) {
  if (aux_system.shells.empty()) {
    throw std::invalid_argument("auxiliary system must contain at least one shell");
  }
  std::size_t total_rows = 0;
  std::size_t widest_shell = 0;
  std::vector<std::size_t> widths;
  widths.reserve(aux_system.shells.size());
  for (const auto& shell : aux_system.shells) {
    const std::size_t w = shell_ao_width_uhf(shell, aux_system.basis_representation);
    widths.push_back(w);
    total_rows += w;
    widest_shell = std::max(widest_shell, w);
  }
  const std::size_t bytes_per_row =
      2 * sizeof(double) * n_ri_ao * n_ri_ao;  // AO 3-center panel + staging/pullback copy
  std::size_t row_limit = total_rows;
  if (enforce_budget) {
    const std::size_t min_tile_bytes = bytes_per_row * widest_shell;
    if (min_tile_bytes > panel_allowed_bytes) {
      throw HostBudgetCapacityError(phase_name, resident_mo_bytes + min_tile_bytes,
                                    total_allowed_bytes);
    }
    const std::size_t whole_bytes = bytes_per_row * total_rows;
    if (whole_bytes > panel_allowed_bytes) {
      row_limit =
          std::max(widest_shell, panel_allowed_bytes / std::max<std::size_t>(1, bytes_per_row));
    }
  } else {
    constexpr std::size_t kAutoTileTriggerBytes = sizeof(std::size_t) >= 8
                                                      ? static_cast<std::size_t>(4ULL << 30)
                                                      : (static_cast<std::size_t>(1) << 30);
    constexpr std::size_t kAutoTileTargetBytes = sizeof(std::size_t) >= 8
                                                     ? static_cast<std::size_t>(2ULL << 30)
                                                     : (static_cast<std::size_t>(512) << 20);
    if (bytes_per_row > 0 && total_rows > kAutoTileTriggerBytes / bytes_per_row) {
      row_limit =
          std::max(widest_shell, kAutoTileTargetBytes / std::max<std::size_t>(1, bytes_per_row));
    }
  }
  if (max_aux_tile_rows > 0) {
    row_limit = std::min(row_limit, std::max(widest_shell, max_aux_tile_rows));
  }

  std::vector<AuxShellTileUhf> tiles;
  std::size_t s_begin = 0;
  std::size_t r_begin = 0;
  std::size_t r_accum = 0;
  for (std::size_t s = 0; s < aux_system.shells.size(); ++s) {
    const std::size_t w = widths[s];
    if (r_accum > 0 && r_accum + w > row_limit) {
      tiles.push_back(AuxShellTileUhf{s_begin, s, r_begin, r_accum});
      s_begin = s;
      r_begin += r_accum;
      r_accum = 0;
    }
    r_accum += w;
  }
  if (r_accum > 0) {
    tiles.push_back(AuxShellTileUhf{s_begin, aux_system.shells.size(), r_begin, r_accum});
  }
  return tiles;
}

core::System make_aux_tile_system_uhf(const core::System& aux_system, const AuxShellTileUhf& tile) {
  core::System sub;
  sub.atoms = aux_system.atoms;
  sub.charge = aux_system.charge;
  sub.multiplicity = aux_system.multiplicity;
  sub.electron_count = aux_system.electron_count;
  sub.basis_representation = aux_system.basis_representation;
  sub.shells.assign(aux_system.shells.begin() + static_cast<std::ptrdiff_t>(tile.shell_begin),
                    aux_system.shells.begin() + static_cast<std::ptrdiff_t>(tile.shell_end));
  return sub;
}

core::System make_single_shell_orbital_proxy_uhf(const core::System& obs_system) {
  core::System proxy;
  proxy.atoms = obs_system.atoms;
  proxy.charge = obs_system.charge;
  proxy.multiplicity = obs_system.multiplicity;
  proxy.electron_count = obs_system.electron_count;
  proxy.basis_representation = obs_system.basis_representation;
  proxy.shells.push_back(obs_system.shells.front());
  return proxy;
}

}  // namespace

namespace detail {

struct FullMolecularUhfF12Bundle {
  PreparedMolecularUhfF12State state;
  bool has_derivatives{false};
  bool separate_jk{false};
  std::size_t n_obs_ao{0};
  std::size_t n_cabs_ao{0};
  std::size_t n_ri_ao{0};
  std::size_t n_mo_obs{0};
  std::size_t ncoord{0};
  double metric_relative_threshold{1.0e-10};
  std::vector<AuxShellTileUhf> jk_aux_tiles;
  std::vector<AuxShellTileUhf> corr_aux_tiles;
  tensor::CpuLinalgPlan linalg_plan{};

  core::System obs_system;
  core::System ri_system;
  core::System jk_aux_system;
  core::System df_aux_system;
  integrals::FittedSlater slater{};

  DfUhfResult uhf;
  integrals::IntegralData ri_one_e;
  integrals::DensityFittingIntegralData df_coul_jk;
  integrals::DensityFittingIntegralData df_coul_corr_storage;
  integrals::DensityFittingMetricFactor coul_metric_jk;
  integrals::DensityFittingMetricFactor coul_metric_corr_storage;

  // Shared spin-independent CABS+ frame anchored to C_alpha (since span(C_alpha) == span(C_beta)).
  std::vector<double> s_ox;
  std::optional<detail::AccurateCabsProjector> accurate_cabs;
  std::vector<double> m_proj;
  tensor::CpuSymmetricEigenResult cabs_eig;
  std::vector<std::size_t> kept_cabs;
  std::vector<double> v_cabs;
  std::vector<double> mv;
  std::vector<double> c_ri_alpha;
  std::vector<double> c_ri_beta;
  std::vector<double> c_occ_ri_alpha;
  std::vector<double> c_occ_ri_beta;

  std::vector<double> raw_coulomb_jk_occ_alpha;
  std::vector<double> raw_coulomb_jk_occ_beta;
  std::vector<double> raw_coulomb_corr_occ_alpha;
  std::vector<double> raw_coulomb_corr_occ_beta;
  std::vector<double> jk_total_charge;  // [n_aux_jk] = tr_oo(fit_alpha) + tr_oo(fit_beta)
  // Only for derivatives: J, or the split H+J in the stiff RI frame.
  // The occupied and complementary orbitals share this single AO operator.
  std::vector<double> ri_response_operator;
  std::vector<double> ri_response_operator_lo;
  bool ill_cond_c_ri{false};

  std::vector<double> raw_coul_obs_alpha;
  std::vector<double> b_mo_corr_alpha;
  std::vector<double> fit_coul_obs_alpha;
  std::vector<double> raw_coul_obs_beta;
  std::vector<double> b_mo_corr_beta;
  std::vector<double> fit_coul_obs_beta;
  int cuda_device_id{-1};
  std::size_t device_memory_budget_bytes{0};

  const integrals::DensityFittingIntegralData& df_coul_corr() const noexcept {
    return separate_jk ? df_coul_corr_storage : df_coul_jk;
  }
  const integrals::DensityFittingMetricFactor& coul_metric_corr() const noexcept {
    return separate_jk ? coul_metric_corr_storage : coul_metric_jk;
  }
};

}  // namespace detail

namespace {

using detail::FullMolecularUhfF12Bundle;

void populate_uhf_obs_corr_df(FullMolecularUhfF12Bundle& bundle, const core::System& obs_system,
                              const core::System& df_aux_system,
                              const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_aux = bundle.state.n_aux;
  const std::size_t n_obs_ao = bundle.n_obs_ao;
  const std::size_t n_ri_ao = bundle.n_ri_ao;
  const std::size_t n_mo = bundle.n_mo_obs;
  const auto& df_corr = bundle.df_coul_corr();
  const auto& metric_corr = bundle.coul_metric_corr();
  bundle.raw_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
  bundle.raw_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
  std::vector<double> ao_slice(n_obs_ao * n_obs_ao, 0.0);
  std::vector<double> half(n_obs_ao * n_mo, 0.0);
  auto transform_slice_both = [&](std::size_t aux_idx) {
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo, n_obs_ao, ao_slice.data(),
                     bundle.state.mo_coefficients_obs_alpha.data(), half.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_obs_ao, bundle.state.mo_coefficients_obs_alpha.data(),
                     half.data(), bundle.raw_coul_obs_alpha.data() + aux_idx * n_mo * n_mo, 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo, n_obs_ao, ao_slice.data(),
                     bundle.state.mo_coefficients_obs_beta.data(), half.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_obs_ao, bundle.state.mo_coefficients_obs_beta.data(),
                     half.data(), bundle.raw_coul_obs_beta.data() + aux_idx * n_mo * n_mo, 1.0, 0.0,
                     plan);
  };
  if (!df_corr.three_center.empty()) {
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_device_id >= 0) {
      transform_obs_mo_three_center_cuda(
          bundle.cuda_device_id, df_corr.three_center.data(), n_ri_ao, n_obs_ao, n_aux,
          bundle.state.mo_coefficients_obs_alpha, n_mo, bundle.raw_coul_obs_alpha.data(),
          bundle.device_memory_budget_bytes);
      transform_obs_mo_three_center_cuda(
          bundle.cuda_device_id, df_corr.three_center.data(), n_ri_ao, n_obs_ao, n_aux,
          bundle.state.mo_coefficients_obs_beta, n_mo, bundle.raw_coul_obs_beta.data(),
          bundle.device_memory_budget_bytes);
    } else
#endif
    {
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
            ao_slice[mu * n_obs_ao + nu] = df_corr.three_center[(mu * n_ri_ao + nu) * n_aux + p];
          }
        }
        transform_slice_both(p);
      }
    }
  } else {
    for (const auto& tile : bundle.corr_aux_tiles) {
      const auto sub_aux = make_aux_tile_system_uhf(df_aux_system, tile);
      const auto df_tile =
          build_coul_df_uhf(bundle.cuda_device_id, obs_system, sub_aux, false, true);
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_device_id >= 0) {
        transform_obs_mo_three_center_cuda(
            bundle.cuda_device_id, df_tile.three_center.data(), n_obs_ao, n_obs_ao, tile.row_count,
            bundle.state.mo_coefficients_obs_alpha, n_mo,
            bundle.raw_coul_obs_alpha.data() + tile.row_begin * n_mo * n_mo,
            bundle.device_memory_budget_bytes);
        transform_obs_mo_three_center_cuda(
            bundle.cuda_device_id, df_tile.three_center.data(), n_obs_ao, n_obs_ao, tile.row_count,
            bundle.state.mo_coefficients_obs_beta, n_mo,
            bundle.raw_coul_obs_beta.data() + tile.row_begin * n_mo * n_mo,
            bundle.device_memory_budget_bytes);
      } else
#endif
      {
        for (std::size_t lp = 0; lp < tile.row_count; ++lp) {
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
              ao_slice[mu * n_obs_ao + nu] =
                  df_tile.three_center[(mu * n_obs_ao + nu) * tile.row_count + lp];
            }
          }
          transform_slice_both(tile.row_begin + lp);
        }
      }
    }
  }
  auto finish_spin = [&](const std::vector<double>& raw_in, std::vector<double>& b_out,
                         std::vector<double>& fit_out) {
    const std::size_t obs_mo_sq = n_mo * n_mo;
    b_out.assign(n_aux * obs_mo_sq, 0.0);
    fit_out.assign(n_aux * obs_mo_sq, 0.0);
    if (metric_corr.used_inverse_cholesky && obs_mo_sq > 0 && n_aux > 0) {
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_device_id >= 0) {
        whiten_triangular_dd_cuda(bundle.cuda_device_id, n_aux, obs_mo_sq,
                                  metric_corr.inverse_square_root.data(), raw_in.data(),
                                  /*trans_rhs=*/false, /*upper_transpose=*/false, b_out.data());
        apply_inv_cholesky_metric_inverse_dd_cuda(bundle.cuda_device_id, n_aux, obs_mo_sq,
                                                  metric_corr.inverse_square_root.data(),
                                                  raw_in.data(), fit_out.data(), 1.0, 0.0);
      } else
#endif
      {
        // Preserve double-double precision for W * raw_in and W^T (W * raw_in)
        // when cond(J) > 1e7, matching apply_uhf_coulomb_metric_inverse within a
        // bounded 4 MiB panel buffer.
        const double* w = metric_corr.inverse_square_root.data();
        constexpr std::size_t kScratchBytes = 4ULL * 1024ULL * 1024ULL;
        const std::size_t max_block_cols =
            std::max<std::size_t>(1, kScratchBytes / (n_aux * sizeof(CompensatedDouble)));
        std::vector<CompensatedDouble> whitened_blk(n_aux * std::min(obs_mo_sq, max_block_cols));
        for (std::size_t c0 = 0; c0 < obs_mo_sq; c0 += max_block_cols) {
          const std::size_t blk = std::min(max_block_cols, obs_mo_sq - c0);
          for (std::size_t p = 0; p < n_aux; ++p) {
            const double* wp = w + p * n_aux;
            CompensatedDouble* w_row = whitened_blk.data() + p * blk;
            double* b_row = b_out.data() + p * obs_mo_sq + c0;
            for (std::size_t j = 0; j < blk; ++j) {
              CompensatedDouble acc{};
              const std::size_t c = c0 + j;
              for (std::size_t q = 0; q <= p; ++q) {
                if (wp[q] != 0.0) dd_fma(acc, wp[q], raw_in[q * obs_mo_sq + c]);
              }
              w_row[j] = acc;
              b_row[j] = acc.hi + acc.lo;
            }
          }
          for (std::size_t q = 0; q < n_aux; ++q) {
            double* fit_row = fit_out.data() + q * obs_mo_sq + c0;
            for (std::size_t j = 0; j < blk; ++j) {
              CompensatedDouble acc{};
              for (std::size_t p = q; p < n_aux; ++p) {
                const double wpq = w[p * n_aux + q];
                if (wpq != 0.0) {
                  const auto& wv = whitened_blk[p * blk + j];
                  dd_fma(acc, wpq, wv.hi);
                  if (wv.lo != 0.0) dd_fma(acc, wpq, wv.lo);
                }
              }
              fit_row[j] = acc.hi + acc.lo;
            }
          }
        }
      }
    } else {
      tensor::cpu_gemm('N', 'N', n_aux, obs_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                       raw_in.data(), b_out.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_aux, obs_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                       b_out.data(), fit_out.data(), 1.0, 0.0, plan);
    }
  };
  finish_spin(bundle.raw_coul_obs_alpha, bundle.b_mo_corr_alpha, bundle.fit_coul_obs_alpha);
  finish_spin(bundle.raw_coul_obs_beta, bundle.b_mo_corr_beta, bundle.fit_coul_obs_beta);
}

FullMolecularUhfF12Bundle build_full_molecular_uhf_f12_bundle(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, bool include_derivatives,
    const MolecularDfMp2F12Options& options, bool build_obs_corr_df = false,
    int cuda_device_id = -1) {
  validate_matching_atoms_uhf(obs_system, cabs_system, "CABS");
  validate_matching_atoms_uhf(obs_system, df_aux_system, "DF auxiliary");
  integrals::validate_f12_ecp_assignment(obs_system, cabs_system, df_aux_system);
  const bool separate_jk = (options.df_jk_aux_system != nullptr);
  const core::System& jk_aux_system = separate_jk ? *options.df_jk_aux_system : df_aux_system;
  if (separate_jk) {
    validate_matching_atoms_uhf(obs_system, jk_aux_system, "DF JK auxiliary");
    integrals::validate_f12_ecp_assignment(obs_system, cabs_system, jk_aux_system);
  }
  if (!std::isfinite(options.slater_beta) || options.slater_beta <= 0.0) {
    throw std::invalid_argument("slater_beta must be finite and positive");
  }
  if (!std::isfinite(options.cabs_eigenvalue_threshold) ||
      options.cabs_eigenvalue_threshold < 0.0) {
    throw std::invalid_argument("cabs_eigenvalue_threshold must be finite and non-negative");
  }

  // Resolve effective caller host-RAM budget and fast-reject impossible single-shell budgets
  // before SCF; exact resident MO + auxiliary-shell tile planning runs once CABS+ rank is known.
  const std::size_t effective_host_budget_bytes =
      resolve_f12_host_budget_bytes(options.host_budget_mib, options.host_memory_budget_bytes);
  const std::size_t host_allowed_bytes =
      (effective_host_budget_bytes > 0)
          ? ((effective_host_budget_bytes / 5) * 4 + ((effective_host_budget_bytes % 5) * 4) / 5)
          : 0;
  if (effective_host_budget_bytes > 0) {
    const std::size_t preflight_n_ri_ao =
        molecule::ao_count(obs_system) + molecule::ao_count(cabs_system);
    static_cast<void>(plan_auxiliary_shell_tiles_uhf(
        jk_aux_system, preflight_n_ri_ao, host_allowed_bytes, 0, host_allowed_bytes, true,
        options.max_aux_tile_rows, "f12_uhf_jk_panel"));
    if (separate_jk) {
      static_cast<void>(plan_auxiliary_shell_tiles_uhf(
          df_aux_system, preflight_n_ri_ao, host_allowed_bytes, 0, host_allowed_bytes, true,
          options.max_aux_tile_rows, "f12_uhf_corr_panel"));
    }
  }

  FullMolecularUhfF12Bundle bundle;
  bundle.cuda_device_id = cuda_device_id;
  bundle.device_memory_budget_bytes = options.device_memory_budget_bytes;
  bundle.has_derivatives = include_derivatives;
  bundle.separate_jk = separate_jk;
  bundle.ncoord = obs_system.atoms.size() * 3;
  bundle.metric_relative_threshold = options.metric_relative_threshold;
  bundle.linalg_plan = options.linalg_plan;

  bundle.uhf = run_open_shell_df_uhf(obs_system, jk_aux_system, include_derivatives, options,
                                     cuda_device_id);
  const std::size_t n_obs_ao = bundle.uhf.nbf;
  const std::size_t n_mo_obs = bundle.uhf.n_mo;
  const std::size_t n_occ_a = bundle.uhf.n_occ_alpha;
  const std::size_t n_occ_b = bundle.uhf.n_occ_beta;
  const std::size_t n_vir_a = n_mo_obs - n_occ_a;
  const std::size_t n_vir_b = n_mo_obs - n_occ_b;

  // Build union RI system = OBS shells followed by CABS shells (both are already validated and
  // normalized; do NOT call validate_and_normalize again or contracted shells double-normalize!).
  core::System ri_system = obs_system;
  ri_system.shells.insert(ri_system.shells.end(), cabs_system.shells.begin(),
                          cabs_system.shells.end());

  {
    F12ProfileScope prof("1e_int_deriv");
    bundle.ri_one_e =
        integrals::build_integrals(ri_system, include_derivatives, false, cuda_device_id);
  }
  const std::size_t n_ri_ao = bundle.ri_one_e.nbf;
  if (n_ri_ao <= n_obs_ao && !options.allow_empty_cabs) {
    throw std::invalid_argument("CABS system must contain at least one basis function");
  }
  const std::size_t n_cabs_ao = n_ri_ao - n_obs_ao;
  bundle.n_obs_ao = n_obs_ao;
  bundle.n_cabs_ao = n_cabs_ao;
  bundle.n_ri_ao = n_ri_ao;
  bundle.n_mo_obs = n_mo_obs;

  std::size_t n_cabs = 0;
  std::size_t n_ri = n_mo_obs;
  std::vector<double> c_cabs_top;
  if (n_cabs_ao > 0) {
    // Shared spin-independent CABS+ orthogonalization anchored to C_alpha.
    bundle.s_ox.assign(n_obs_ao * n_cabs_ao, 0.0);
    std::vector<double> s_xx(n_cabs_ao * n_cabs_ao, 0.0);
    for (std::size_t i = 0; i < n_obs_ao; ++i) {
      for (std::size_t j = 0; j < n_cabs_ao; ++j) {
        bundle.s_ox[i * n_cabs_ao + j] = bundle.ri_one_e.overlap[i * n_ri_ao + (n_obs_ao + j)];
      }
    }
    for (std::size_t i = 0; i < n_cabs_ao; ++i) {
      for (std::size_t j = 0; j < n_cabs_ao; ++j) {
        s_xx[i * n_cabs_ao + j] =
            bundle.ri_one_e.overlap[(n_obs_ao + i) * n_ri_ao + (n_obs_ao + j)];
      }
    }
    bundle.m_proj.assign(n_mo_obs * n_cabs_ao, 0.0);
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs_ao, n_obs_ao, bundle.uhf.mo_alpha.data(),
                     bundle.s_ox.data(), bundle.m_proj.data(), 1.0, 0.0, options.linalg_plan);
    std::vector<double> s_perp = s_xx;
    tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs_ao, n_mo_obs, bundle.m_proj.data(),
                     bundle.m_proj.data(), s_perp.data(), -1.0, 1.0, options.linalg_plan);
    for (std::size_t i = 0; i < n_cabs_ao; ++i) {
      for (std::size_t j = i + 1; j < n_cabs_ao; ++j) {
        const double sym = 0.5 * (s_perp[i * n_cabs_ao + j] + s_perp[j * n_cabs_ao + i]);
        s_perp[i * n_cabs_ao + j] = sym;
        s_perp[j * n_cabs_ao + i] = sym;
      }
    }
    bundle.cabs_eig = symmetric_eigen_precise(std::move(s_perp), n_cabs_ao, options.linalg_plan);
    for (std::size_t k = 0; k < n_cabs_ao; ++k) {
      if (bundle.cabs_eig.values[k] > options.cabs_eigenvalue_threshold) {
        bundle.kept_cabs.push_back(k);
      }
    }
    double cabs_min_eig_init = std::numeric_limits<double>::infinity();
    for (std::size_t k : bundle.kept_cabs) {
      cabs_min_eig_init = std::min(cabs_min_eig_init, bundle.cabs_eig.values[k]);
    }
    // A complete OBS span permits an AO-only solve. Do not replace a reduced OBS
    // by the full AO inverse. Keep the established MO path for that case.
    if (n_mo_obs == n_obs_ao &&
        (bundle.kept_cabs.size() != n_cabs_ao || cabs_min_eig_init < 1.0e-6)) {
      const auto gemm = [cuda_device_id](auto... args) {
        uhf_dd_gemm_hilo(cuda_device_id, args...);
      };
      bundle.accurate_cabs.emplace(detail::build_accurate_cabs_projector(
          bundle.ri_one_e.overlap, n_obs_ao, n_cabs_ao, options.cabs_eigenvalue_threshold,
          options.linalg_plan, gemm, symmetric_eigen_precise));
      bundle.kept_cabs = bundle.accurate_cabs->kept_cabs;
      bundle.m_proj = {};
      bundle.s_ox = {};
      bundle.cabs_eig = {};
    } else if (!bundle.kept_cabs.empty() && cabs_min_eig_init < 1.0e-4) {
      bundle.m_proj.assign(n_mo_obs * n_cabs_ao, 0.0);
      std::vector<double> s_perp_dd = s_xx;
#if GENERATIVEQC_HAS_CUDA
      if (cuda_device_id >= 0) {
        dd_gemm_cuda(cuda_device_id, true, false, n_mo_obs, n_cabs_ao, n_obs_ao, 1.0,
                     bundle.uhf.mo_alpha.data(), n_mo_obs, bundle.s_ox.data(), n_cabs_ao, 0.0,
                     bundle.m_proj.data(), n_cabs_ao, /*allow_ozaki_s16=*/false);
        dd_gemm_cuda(cuda_device_id, true, false, n_cabs_ao, n_cabs_ao, n_mo_obs, -1.0,
                     bundle.m_proj.data(), n_cabs_ao, bundle.m_proj.data(), n_cabs_ao, 1.0,
                     s_perp_dd.data(), n_cabs_ao, /*allow_ozaki_s16=*/false);
      } else
#endif
      {
        tensor::cpu_gemm_compensated(true, false, n_mo_obs, n_cabs_ao, n_obs_ao, 1.0,
                                     bundle.uhf.mo_alpha.data(), n_mo_obs, bundle.s_ox.data(),
                                     n_cabs_ao, 0.0, bundle.m_proj.data(), n_cabs_ao);
        tensor::cpu_gemm_compensated(true, false, n_cabs_ao, n_cabs_ao, n_mo_obs, -1.0,
                                     bundle.m_proj.data(), n_cabs_ao, bundle.m_proj.data(),
                                     n_cabs_ao, 1.0, s_perp_dd.data(), n_cabs_ao);
      }
      for (std::size_t i = 0; i < n_cabs_ao; ++i) {
        for (std::size_t j = i + 1; j < n_cabs_ao; ++j) {
          const double sym = 0.5 * (s_perp_dd[i * n_cabs_ao + j] + s_perp_dd[j * n_cabs_ao + i]);
          s_perp_dd[i * n_cabs_ao + j] = sym;
          s_perp_dd[j * n_cabs_ao + i] = sym;
        }
      }
      bundle.cabs_eig =
          symmetric_eigen_precise(std::move(s_perp_dd), n_cabs_ao, options.linalg_plan);
      bundle.kept_cabs.clear();
      for (std::size_t k = 0; k < n_cabs_ao; ++k) {
        if (bundle.cabs_eig.values[k] > options.cabs_eigenvalue_threshold) {
          bundle.kept_cabs.push_back(k);
        }
      }
    }
    n_cabs = bundle.kept_cabs.size();
    if (n_cabs == 0 && !options.allow_empty_cabs) {
      throw std::runtime_error("CABS+ complement has zero linearly independent functions");
    }
    n_ri = n_mo_obs + n_cabs;
  }

  double cabs_min_eig = std::numeric_limits<double>::infinity();
  const auto& eig = bundle.accurate_cabs ? bundle.accurate_cabs->cabs_eig : bundle.cabs_eig;
  for (std::size_t k : bundle.kept_cabs) {
    cabs_min_eig = std::min(cabs_min_eig, eig.values[k]);
  }

  c_cabs_top.assign(n_obs_ao * n_cabs, 0.0);
  if (bundle.accurate_cabs) {
    bundle.v_cabs = bundle.accurate_cabs->v_cabs;
    c_cabs_top = bundle.accurate_cabs->c_cabs_top;
  } else if (n_cabs > 0) {
    bundle.v_cabs.assign(n_cabs_ao * n_cabs, 0.0);
    for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
      for (std::size_t col = 0; col < n_cabs; ++col) {
        const std::size_t k = bundle.kept_cabs[col];
        bundle.v_cabs[mu * n_cabs + col] =
            bundle.cabs_eig.vectors[mu * n_cabs_ao + k] / std::sqrt(bundle.cabs_eig.values[k]);
      }
    }
    bundle.mv.assign(n_mo_obs * n_cabs, 0.0);
    if (cabs_min_eig < 1.0e-4) {
#if GENERATIVEQC_HAS_CUDA
      if (cuda_device_id >= 0) {
        dd_gemm_cuda(cuda_device_id, false, false, n_mo_obs, n_cabs, n_cabs_ao, 1.0,
                     bundle.m_proj.data(), n_cabs_ao, bundle.v_cabs.data(), n_cabs, 0.0,
                     bundle.mv.data(), n_cabs, /*allow_ozaki_s16=*/false);
        dd_gemm_cuda(cuda_device_id, false, false, n_obs_ao, n_cabs, n_mo_obs, -1.0,
                     bundle.uhf.mo_alpha.data(), n_mo_obs, bundle.mv.data(), n_cabs, 0.0,
                     c_cabs_top.data(), n_cabs, /*allow_ozaki_s16=*/false);
      } else
#endif
      {
        tensor::cpu_gemm_compensated(false, false, n_mo_obs, n_cabs, n_cabs_ao, 1.0,
                                     bundle.m_proj.data(), n_cabs_ao, bundle.v_cabs.data(), n_cabs,
                                     0.0, bundle.mv.data(), n_cabs);
        tensor::cpu_gemm_compensated(false, false, n_obs_ao, n_cabs, n_mo_obs, -1.0,
                                     bundle.uhf.mo_alpha.data(), n_mo_obs, bundle.mv.data(), n_cabs,
                                     0.0, c_cabs_top.data(), n_cabs);
      }
    } else {
      tensor::cpu_gemm('N', 'N', n_mo_obs, n_cabs, n_cabs_ao, bundle.m_proj.data(),
                       bundle.v_cabs.data(), bundle.mv.data(), 1.0, 0.0, options.linalg_plan);
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs, n_mo_obs, bundle.uhf.mo_alpha.data(),
                       bundle.mv.data(), c_cabs_top.data(), -1.0, 0.0, options.linalg_plan);
    }
  }

  auto assemble_c_ri = [&](const std::vector<double>& c_obs, std::size_t n_occ_s,
                           std::vector<double>& c_ri_out, std::vector<double>& c_occ_out) {
    c_ri_out.assign(n_ri_ao * n_ri, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t p = 0; p < n_mo_obs; ++p) {
        c_ri_out[mu * n_ri + p] = c_obs[mu * n_mo_obs + p];
      }
      for (std::size_t c = 0; c < n_cabs; ++c) {
        c_ri_out[mu * n_ri + (n_mo_obs + c)] = c_cabs_top[mu * n_cabs + c];
      }
    }
    for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
      for (std::size_t c = 0; c < n_cabs; ++c) {
        c_ri_out[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)] = bundle.v_cabs[mu * n_cabs + c];
      }
    }
    c_occ_out.assign(n_ri_ao * n_occ_s, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        c_occ_out[mu * n_occ_s + i] = c_ri_out[mu * n_ri + i];
      }
    }
  };
  assemble_c_ri(bundle.uhf.mo_alpha, n_occ_a, bundle.c_ri_alpha, bundle.c_occ_ri_alpha);
  assemble_c_ri(bundle.uhf.mo_beta, n_occ_b, bundle.c_ri_beta, bundle.c_occ_ri_beta);

  double c_ri_max_col_norm = 0.0;
  for (const auto* cmat : {&bundle.c_ri_alpha, &bundle.c_ri_beta}) {
    for (std::size_t p = 0; p < n_ri; ++p) {
      double s2 = 0.0;
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        const double v = (*cmat)[mu * n_ri + p];
        s2 += v * v;
      }
      if (!core::update_finite_max_abs(c_ri_max_col_norm, std::sqrt(s2))) {
        throw std::runtime_error("UHF C_RI frame contains non-finite column norm");
      }
    }
  }
  // The AO projector has its own trigger. Keep the established RI guard
  // for both the forward contractions and their adjoints.
  bundle.ill_cond_c_ri =
      bundle.accurate_cabs.has_value() || (cabs_min_eig < 1.0e-4) || (c_ri_max_col_norm > 1.0e2);

  // Transform H_core_ri for alpha and beta, plus cross-overlap S_ab = C_ri_alpha^T S_ri C_ri_beta.
  auto transform_sym = [&](const std::vector<double>& mat_ao, const std::vector<double>& cl,
                           const std::vector<double>& cr) {
    std::vector<double> out(n_ri * n_ri, 0.0);
    if (bundle.ill_cond_c_ri) {
      uhf_dd_bilateral_transform(cuda_device_id, /*trans_c=*/false, n_ri_ao, n_ri, n_ri, cl.data(),
                                 cr.data(), mat_ao.data(), nullptr, 0.0, out.data());
      return out;
    }
    std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, mat_ao.data(), cr.data(), tmp.data(), 1.0,
                     0.0, options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, cl.data(), tmp.data(), out.data(), 1.0, 0.0,
                     options.linalg_plan);
    return out;
  };
  auto& state = bundle.state;
  state.hcore_ri_alpha = transform_sym(bundle.ri_one_e.hcore, bundle.c_ri_alpha, bundle.c_ri_alpha);
  state.hcore_ri_beta = transform_sym(bundle.ri_one_e.hcore, bundle.c_ri_beta, bundle.c_ri_beta);
  state.cross_overlap_ri =
      transform_sym(bundle.ri_one_e.overlap, bundle.c_ri_alpha, bundle.c_ri_beta);

  // Plan whole-shell auxiliary tiles while accounting for resident MO-transformed UHF tensors.
  const std::size_t n_aux_jk_plan = molecule::ao_count(jk_aux_system);
  const std::size_t n_aux_corr_plan =
      separate_jk ? molecule::ao_count(df_aux_system) : n_aux_jk_plan;
  const std::size_t occ_tot = n_occ_a + n_occ_b;
  const std::size_t geminal_count = options.skip_f12_geminals ? 0 : 4;
  // Resident MO tensors retained even under auxiliary-shell tiling:
  //   - JK occupied-left raw & fit: 2 * n_aux_jk * (n_occ_a + n_occ_b) * n_ri
  //   - Corr Coulomb raw/fit/flat + geminals: (3 + geminal_count) * n_aux_corr * (n_occ_a +
  //   n_occ_b) * n_ri
  //   - Optional OBS corr DF (CCSD/(T)): 6 * n_aux_corr * n_mo_obs^2
  std::size_t resident_mo_elems =
      2 * n_aux_jk_plan * occ_tot * n_ri + (3 + geminal_count) * n_aux_corr_plan * occ_tot * n_ri;
  if (build_obs_corr_df) {
    resident_mo_elems += 6 * n_aux_corr_plan * n_mo_obs * n_mo_obs;
  }
  if (include_derivatives) {
    resident_mo_elems += (bundle.ill_cond_c_ri ? 2 : 1) * n_ri_ao * n_ri_ao;
  }
  const std::size_t resident_mo_bytes = resident_mo_elems * sizeof(double);
  std::size_t panel_allowed_bytes = 0;
  if (effective_host_budget_bytes > 0) {
    if (resident_mo_bytes >= host_allowed_bytes) {
      throw HostBudgetCapacityError("f12_uhf_resident_mo", resident_mo_bytes, host_allowed_bytes);
    }
    panel_allowed_bytes = host_allowed_bytes - resident_mo_bytes;
  }
  bundle.jk_aux_tiles = plan_auxiliary_shell_tiles_uhf(
      jk_aux_system, n_ri_ao, panel_allowed_bytes, resident_mo_bytes, host_allowed_bytes,
      effective_host_budget_bytes > 0, options.max_aux_tile_rows, "f12_uhf_jk_panel");
  bundle.corr_aux_tiles =
      separate_jk
          ? plan_auxiliary_shell_tiles_uhf(
                df_aux_system, n_ri_ao, panel_allowed_bytes, resident_mo_bytes, host_allowed_bytes,
                effective_host_budget_bytes > 0, options.max_aux_tile_rows, "f12_uhf_corr_panel")
          : bundle.jk_aux_tiles;

  // Build JK and correlation Coulomb DF integrals on RI space (tiling whole auxiliary shells
  // whenever host_memory_budget_bytes / max_aux_tile_rows triggers multi-tile streaming).
  const core::System proxy_obs = make_single_shell_orbital_proxy_uhf(obs_system);
  const bool tile_jk = bundle.jk_aux_tiles.size() > 1;
  const bool tile_corr = bundle.corr_aux_tiles.size() > 1;
  std::size_t n_aux_jk = 0;

  auto assemble_uhf_focks_from_j = [&](std::vector<double>& j_ao, const std::vector<double>& j_hi,
                                       const std::vector<double>& j_lo, bool has_j_hilo) {
    const double cond_jk = bundle.coul_metric_jk.condition_number;
    const bool dd_k = bundle.coul_metric_jk.used_inverse_cholesky || bundle.ill_cond_c_ri ||
                      (std::isfinite(cond_jk) && cond_jk > 1.0e7);
    std::vector<double> hj_hi, hj_lo;
    if (bundle.ill_cond_c_ri) {
      if (has_j_hilo) {
        uhf_dd_add_scalar_to_hilo(bundle.ri_one_e.hcore, j_hi, j_lo, hj_hi, hj_lo);
      } else {
        std::vector<double> zero_lo(n_ri_ao * n_ri_ao, 0.0);
        uhf_dd_add_scalar_to_hilo(bundle.ri_one_e.hcore, j_ao, zero_lo, hj_hi, hj_lo);
      }
    }
    auto finish_spin = [&](const char* spin_lbl, const std::vector<double>& c_ri_s,
                           const std::vector<double>& hcore_ri, const std::vector<double>& raw_occ,
                           const std::vector<double>& fit_occ, std::size_t n_occ_s,
                           std::vector<double>& fock_out, std::vector<double>& ex_out) {
      ex_out.assign(n_ri * n_ri, 0.0);
      if (n_occ_s > 0) {
        if (dd_k && n_aux_jk > 0) {
          if (bundle.ill_cond_c_ri || (std::isfinite(cond_jk) && cond_jk > 1.0e7)) {
            uhf_dd_compute_exchange_ri(cuda_device_id, bundle.coul_metric_jk, raw_occ, n_occ_s,
                                       n_ri, ex_out);
          } else {
            std::vector<double> b_occ(n_aux_jk * n_occ_s * n_ri, 0.0);
#if GENERATIVEQC_HAS_CUDA
            if (cuda_device_id >= 0) {
              whiten_triangular_dd_cuda(cuda_device_id, n_aux_jk, n_occ_s * n_ri,
                                        bundle.coul_metric_jk.inverse_square_root.data(),
                                        raw_occ.data(), /*trans_rhs=*/false,
                                        /*upper_transpose=*/false, b_occ.data());
              gram_bt_b_cuda(cuda_device_id, n_aux_jk * n_occ_s, n_ri, b_occ.data(), ex_out.data());
            } else
#endif
            {
              uhf_dd_compute_exchange_ri(-1, bundle.coul_metric_jk, raw_occ, n_occ_s, n_ri, ex_out);
            }
          }
        } else {
          tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_aux_jk * n_occ_s, fit_occ.data(), raw_occ.data(),
                           ex_out.data(), 1.0, 0.0, options.linalg_plan);
        }
      }
      fock_out.resize(n_ri * n_ri);
      if (bundle.ill_cond_c_ri) {
        std::vector<double> hj_ri(n_ri * n_ri, 0.0);
        uhf_dd_bilateral_transform(cuda_device_id, /*trans_c=*/false, n_ri_ao, n_ri, n_ri,
                                   c_ri_s.data(), c_ri_s.data(), hj_hi.data(), hj_lo.data(), 0.0,
                                   hj_ri.data());
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
          fock_out[k] = hj_ri[k] - ex_out[k];
        }
        if (uhf_diag_fock_skew_enabled()) {
          std::vector<double> tmp53(n_ri_ao * n_ri, 0.0), h53(n_ri * n_ri, 0.0),
              j53(n_ri * n_ri, 0.0), k53(n_ri * n_ri, 0.0), f53(n_ri * n_ri, 0.0);
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.hcore.data(),
                           c_ri_s.data(), tmp53.data(), 1.0, 0.0, options.linalg_plan);
          tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, c_ri_s.data(), tmp53.data(), h53.data(),
                           1.0, 0.0, options.linalg_plan);
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, j_ao.data(), c_ri_s.data(),
                           tmp53.data(), 1.0, 0.0, options.linalg_plan);
          tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, c_ri_s.data(), tmp53.data(), j53.data(),
                           1.0, 0.0, options.linalg_plan);
          if (n_occ_s > 0) {
            tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_aux_jk * n_occ_s, fit_occ.data(),
                             raw_occ.data(), k53.data(), 1.0, 0.0, options.linalg_plan);
          }
          for (std::size_t k = 0; k < n_ri * n_ri; ++k) f53[k] = h53[k] + j53[k] - k53[k];
          std::fprintf(stderr,
                       "[F12_FOCK_DIAG UHF-%s] n_ri_ao=%zu n_ri=%zu n_aux_jk=%zu cabs_min_eig=%.3e "
                       "c_ri_max_col=%.3e cond_jk=%.3e invchol=%d | "
                       "FP64 skew(H=%.3e J=%.3e K=%.3e F=%.3e) | "
                       "DD106 skew(H=%.3e HJ=%.3e K=%.3e F=%.3e)\n",
                       spin_lbl, n_ri_ao, n_ri, n_aux_jk, cabs_min_eig, c_ri_max_col_norm, cond_jk,
                       bundle.coul_metric_jk.used_inverse_cholesky ? 1 : 0,
                       uhf_max_matrix_skew(h53, n_ri), uhf_max_matrix_skew(j53, n_ri),
                       uhf_max_matrix_skew(k53, n_ri), uhf_max_matrix_skew(f53, n_ri),
                       uhf_max_matrix_skew(hcore_ri, n_ri), uhf_max_matrix_skew(hj_ri, n_ri),
                       uhf_max_matrix_skew(ex_out, n_ri), uhf_max_matrix_skew(fock_out, n_ri));
        }
      } else {
        const auto j_ri_s = transform_sym(j_ao, c_ri_s, c_ri_s);
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
          fock_out[k] = hcore_ri[k] + j_ri_s[k] - ex_out[k];
        }
      }
    };
    finish_spin("A", bundle.c_ri_alpha, state.hcore_ri_alpha, bundle.raw_coulomb_jk_occ_alpha,
                state.fit_occ_alpha, n_occ_a, state.fock_ri_alpha, state.exchange_ri_alpha);
    finish_spin("B", bundle.c_ri_beta, state.hcore_ri_beta, bundle.raw_coulomb_jk_occ_beta,
                state.fit_occ_beta, n_occ_b, state.fock_ri_beta, state.exchange_ri_beta);
    if (include_derivatives) {
      bundle.ri_response_operator = bundle.ill_cond_c_ri ? std::move(hj_hi) : std::move(j_ao);
      bundle.ri_response_operator_lo = std::move(hj_lo);
      detail::project_fock_adjoint(n_ri_ao, bundle.ri_response_operator,
                                   bundle.ri_response_operator_lo);
    }
  };

  if (!tile_jk) {
    bundle.df_coul_jk = build_coul_df_uhf(cuda_device_id, ri_system, jk_aux_system, true, true);
    n_aux_jk = bundle.df_coul_jk.naux;
    bundle.coul_metric_jk = factor_uhf_f12_coulomb_metric(bundle.df_coul_jk.metric, n_aux_jk,
                                                          options.metric_relative_threshold,
                                                          include_derivatives, options.linalg_plan);

    // Occupied-left JK Coulomb integrals [n_aux_jk, n_occ_s, n_ri] without O(Q * N^3) raw_all.
    const auto ta = transform_occ_ri_three_center_uhf(
        bundle.df_coul_jk.three_center, n_ri_ao, n_aux_jk, bundle.c_occ_ri_alpha, bundle.c_ri_alpha,
        n_occ_a, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
        bundle.ill_cond_c_ri, n_obs_ao);
    const auto tb = transform_occ_ri_three_center_uhf(
        bundle.df_coul_jk.three_center, n_ri_ao, n_aux_jk, bundle.c_occ_ri_beta, bundle.c_ri_beta,
        n_occ_b, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
        bundle.ill_cond_c_ri, n_obs_ao);
    bundle.raw_coulomb_jk_occ_alpha.assign(n_aux_jk * n_occ_a * n_ri, 0.0);
    bundle.raw_coulomb_jk_occ_beta.assign(n_aux_jk * n_occ_b * n_ri, 0.0);
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      for (std::size_t i = 0; i < n_occ_a; ++i) {
        std::copy_n(ta[i].data() + a * n_ri, n_ri,
                    bundle.raw_coulomb_jk_occ_alpha.data() + (a * n_occ_a + i) * n_ri);
      }
      for (std::size_t i = 0; i < n_occ_b; ++i) {
        std::copy_n(tb[i].data() + a * n_ri, n_ri,
                    bundle.raw_coulomb_jk_occ_beta.data() + (a * n_occ_b + i) * n_ri);
      }
    }
    state.fit_occ_alpha.assign(n_aux_jk * n_occ_a * n_ri, 0.0);
    state.fit_occ_beta.assign(n_aux_jk * n_occ_b * n_ri, 0.0);
    if (n_occ_a > 0) {
      apply_uhf_coulomb_metric_inverse(bundle.coul_metric_jk,
                                       bundle.raw_coulomb_jk_occ_alpha.data(), n_occ_a * n_ri,
                                       state.fit_occ_alpha.data(), 1.0, 0.0, options.linalg_plan,
                                       cuda_device_id, bundle.ill_cond_c_ri);
    }
    if (n_occ_b > 0) {
      apply_uhf_coulomb_metric_inverse(bundle.coul_metric_jk, bundle.raw_coulomb_jk_occ_beta.data(),
                                       n_occ_b * n_ri, state.fit_occ_beta.data(), 1.0, 0.0,
                                       options.linalg_plan, cuda_device_id, bundle.ill_cond_c_ri);
    }

    bundle.jk_total_charge.assign(n_aux_jk, 0.0);
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      double q = 0.0;
      for (std::size_t i = 0; i < n_occ_a; ++i) {
        q += state.fit_occ_alpha[(a * n_occ_a + i) * n_ri + i];
      }
      for (std::size_t i = 0; i < n_occ_b; ++i) {
        q += state.fit_occ_beta[(a * n_occ_b + i) * n_ri + i];
      }
      bundle.jk_total_charge[a] = q;
    }
    const bool dd_j = bundle.coul_metric_jk.used_inverse_cholesky || bundle.ill_cond_c_ri;
    std::vector<double> j_ao(n_ri_ao * n_ri_ao, 0.0), j_hi, j_lo;
    if (dd_j && n_aux_jk > 0) {
      std::vector<double> q_hi, q_lo;
      std::vector<double> raw_diag(n_aux_jk, 0.0);
      for (std::size_t a = 0; a < n_aux_jk; ++a) {
        double d = 0.0;
        for (std::size_t i = 0; i < n_occ_a; ++i)
          d += bundle.raw_coulomb_jk_occ_alpha[(a * n_occ_a + i) * n_ri + i];
        for (std::size_t i = 0; i < n_occ_b; ++i)
          d += bundle.raw_coulomb_jk_occ_beta[(a * n_occ_b + i) * n_ri + i];
        raw_diag[a] = d;
      }
      uhf_dd_compute_jk_q_hilo(bundle.coul_metric_jk, raw_diag, q_hi, q_lo);
      for (std::size_t a = 0; a < n_aux_jk; ++a) {
        bundle.jk_total_charge[a] = q_hi[a] + q_lo[a];
      }
      j_hi.assign(n_ri_ao * n_ri_ao, 0.0);
      j_lo.assign(n_ri_ao * n_ri_ao, 0.0);
      uhf_dd_accum_j_ao_panel(cuda_device_id, n_ri_ao * n_ri_ao, n_aux_jk,
                              bundle.df_coul_jk.three_center.data(), q_hi.data(), q_lo.data(),
                              j_hi.data(), j_lo.data());
      for (std::size_t r = 0; r < n_ri_ao * n_ri_ao; ++r) j_ao[r] = j_hi[r] + j_lo[r];
    } else {
      tensor::cpu_gemv('N', n_ri_ao * n_ri_ao, n_aux_jk, bundle.df_coul_jk.three_center.data(),
                       bundle.jk_total_charge.data(), j_ao.data(), 1.0, 0.0, options.linalg_plan);
    }
    assemble_uhf_focks_from_j(j_ao, j_hi, j_lo, dd_j && n_aux_jk > 0);
  } else {
    // Tiled JK path: never materialize [n_ri_ao^2, n_aux_jk] or [n_aux_jk, n_ri, n_ri].
    auto metric_only = build_coul_df_uhf(cuda_device_id, proxy_obs, jk_aux_system, true, false);
    n_aux_jk = metric_only.naux;
    bundle.df_coul_jk.nbf = n_ri_ao;
    bundle.df_coul_jk.naux = n_aux_jk;
    bundle.df_coul_jk.metric = std::move(metric_only.metric);
    bundle.coul_metric_jk = factor_uhf_f12_coulomb_metric(bundle.df_coul_jk.metric, n_aux_jk,
                                                          options.metric_relative_threshold,
                                                          include_derivatives, options.linalg_plan);

    bundle.raw_coulomb_jk_occ_alpha.assign(n_aux_jk * n_occ_a * n_ri, 0.0);
    bundle.raw_coulomb_jk_occ_beta.assign(n_aux_jk * n_occ_b * n_ri, 0.0);
    for (const auto& tile : bundle.jk_aux_tiles) {
      const auto sub_aux = make_aux_tile_system_uhf(jk_aux_system, tile);
      const auto df_tile = build_coul_df_uhf(cuda_device_id, ri_system, sub_aux, false, true);
      const auto ta = transform_occ_ri_three_center_uhf(
          df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri_alpha, bundle.c_ri_alpha,
          n_occ_a, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
          bundle.ill_cond_c_ri, n_obs_ao);
      const auto tb = transform_occ_ri_three_center_uhf(
          df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri_beta, bundle.c_ri_beta,
          n_occ_b, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
          bundle.ill_cond_c_ri, n_obs_ao);
      for (std::size_t la = 0; la < tile.row_count; ++la) {
        const std::size_t a = tile.row_begin + la;
        for (std::size_t i = 0; i < n_occ_a; ++i) {
          std::copy_n(ta[i].data() + la * n_ri, n_ri,
                      bundle.raw_coulomb_jk_occ_alpha.data() + (a * n_occ_a + i) * n_ri);
        }
        for (std::size_t i = 0; i < n_occ_b; ++i) {
          std::copy_n(tb[i].data() + la * n_ri, n_ri,
                      bundle.raw_coulomb_jk_occ_beta.data() + (a * n_occ_b + i) * n_ri);
        }
      }
    }
    state.fit_occ_alpha.assign(n_aux_jk * n_occ_a * n_ri, 0.0);
    state.fit_occ_beta.assign(n_aux_jk * n_occ_b * n_ri, 0.0);
    if (n_occ_a > 0) {
      apply_uhf_coulomb_metric_inverse(bundle.coul_metric_jk,
                                       bundle.raw_coulomb_jk_occ_alpha.data(), n_occ_a * n_ri,
                                       state.fit_occ_alpha.data(), 1.0, 0.0, options.linalg_plan,
                                       cuda_device_id, bundle.ill_cond_c_ri);
    }
    if (n_occ_b > 0) {
      apply_uhf_coulomb_metric_inverse(bundle.coul_metric_jk, bundle.raw_coulomb_jk_occ_beta.data(),
                                       n_occ_b * n_ri, state.fit_occ_beta.data(), 1.0, 0.0,
                                       options.linalg_plan, cuda_device_id, bundle.ill_cond_c_ri);
    }
    bundle.jk_total_charge.assign(n_aux_jk, 0.0);
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      double q = 0.0;
      for (std::size_t i = 0; i < n_occ_a; ++i) {
        q += state.fit_occ_alpha[(a * n_occ_a + i) * n_ri + i];
      }
      for (std::size_t i = 0; i < n_occ_b; ++i) {
        q += state.fit_occ_beta[(a * n_occ_b + i) * n_ri + i];
      }
      bundle.jk_total_charge[a] = q;
    }
    // Stream AO Coulomb J_ao = sum_A q_A (mu nu|A) over auxiliary shell tiles, then transform.
    const bool dd_j = bundle.coul_metric_jk.used_inverse_cholesky || bundle.ill_cond_c_ri;
    std::vector<double> j_ao(n_ri_ao * n_ri_ao, 0.0), j_hi, j_lo;
    if (dd_j && n_aux_jk > 0) {
      std::vector<double> q_hi, q_lo;
      std::vector<double> raw_diag(n_aux_jk, 0.0);
      for (std::size_t a = 0; a < n_aux_jk; ++a) {
        double d = 0.0;
        for (std::size_t i = 0; i < n_occ_a; ++i)
          d += bundle.raw_coulomb_jk_occ_alpha[(a * n_occ_a + i) * n_ri + i];
        for (std::size_t i = 0; i < n_occ_b; ++i)
          d += bundle.raw_coulomb_jk_occ_beta[(a * n_occ_b + i) * n_ri + i];
        raw_diag[a] = d;
      }
      uhf_dd_compute_jk_q_hilo(bundle.coul_metric_jk, raw_diag, q_hi, q_lo);
      for (std::size_t a = 0; a < n_aux_jk; ++a) {
        bundle.jk_total_charge[a] = q_hi[a] + q_lo[a];
      }
      j_hi.assign(n_ri_ao * n_ri_ao, 0.0);
      j_lo.assign(n_ri_ao * n_ri_ao, 0.0);
      for (const auto& tile : bundle.jk_aux_tiles) {
        const auto sub_aux = make_aux_tile_system_uhf(jk_aux_system, tile);
        const auto df_tile = build_coul_df_uhf(cuda_device_id, ri_system, sub_aux, false, true);
        uhf_dd_accum_j_ao_panel(cuda_device_id, n_ri_ao * n_ri_ao, tile.row_count,
                                df_tile.three_center.data(), q_hi.data() + tile.row_begin,
                                q_lo.data() + tile.row_begin, j_hi.data(), j_lo.data());
      }
      for (std::size_t r = 0; r < n_ri_ao * n_ri_ao; ++r) j_ao[r] = j_hi[r] + j_lo[r];
    } else {
      for (const auto& tile : bundle.jk_aux_tiles) {
        const auto sub_aux = make_aux_tile_system_uhf(jk_aux_system, tile);
        const auto df_tile = build_coul_df_uhf(cuda_device_id, ri_system, sub_aux, false, true);
        tensor::cpu_gemv('N', n_ri_ao * n_ri_ao, tile.row_count, df_tile.three_center.data(),
                         bundle.jk_total_charge.data() + tile.row_begin, j_ao.data(), 1.0, 1.0,
                         options.linalg_plan);
      }
    }
    assemble_uhf_focks_from_j(j_ao, j_hi, j_lo, dd_j && n_aux_jk > 0);
  }

  // Correlation Coulomb occupied-left raw & fit tensors for alpha and beta.
  std::size_t n_aux = n_aux_jk;
  if (!separate_jk) {
    bundle.raw_coulomb_corr_occ_alpha = bundle.raw_coulomb_jk_occ_alpha;
    bundle.raw_coulomb_corr_occ_beta = bundle.raw_coulomb_jk_occ_beta;
    auto unpack_shared = [&](const std::vector<double>& raw_flat,
                             const std::vector<double>& fit_flat, std::size_t n_occ_s,
                             std::vector<std::vector<double>>& raw_by_occ,
                             std::vector<std::vector<double>>& fit_by_occ) {
      raw_by_occ.assign(n_occ_s, std::vector<double>(n_aux * n_ri, 0.0));
      fit_by_occ.assign(n_occ_s, std::vector<double>(n_aux * n_ri, 0.0));
      for (std::size_t a = 0; a < n_aux; ++a) {
        for (std::size_t i = 0; i < n_occ_s; ++i) {
          std::copy_n(raw_flat.data() + (a * n_occ_s + i) * n_ri, n_ri,
                      raw_by_occ[i].data() + a * n_ri);
          std::copy_n(fit_flat.data() + (a * n_occ_s + i) * n_ri, n_ri,
                      fit_by_occ[i].data() + a * n_ri);
        }
      }
    };
    unpack_shared(bundle.raw_coulomb_jk_occ_alpha, state.fit_occ_alpha, n_occ_a,
                  state.raw_coulomb_by_occ_alpha, state.fit_by_occ_alpha);
    unpack_shared(bundle.raw_coulomb_jk_occ_beta, state.fit_occ_beta, n_occ_b,
                  state.raw_coulomb_by_occ_beta, state.fit_by_occ_beta);
  } else {
    if (!tile_corr) {
      bundle.df_coul_corr_storage =
          build_coul_df_uhf(cuda_device_id, ri_system, df_aux_system, true, true);
      n_aux = bundle.df_coul_corr_storage.naux;
      state.raw_coulomb_by_occ_alpha = transform_occ_ri_three_center_uhf(
          bundle.df_coul_corr_storage.three_center, n_ri_ao, n_aux, bundle.c_occ_ri_alpha,
          bundle.c_ri_alpha, n_occ_a, n_ri, options.linalg_plan, cuda_device_id,
          options.device_memory_budget_bytes, bundle.ill_cond_c_ri, n_obs_ao);
      state.raw_coulomb_by_occ_beta = transform_occ_ri_three_center_uhf(
          bundle.df_coul_corr_storage.three_center, n_ri_ao, n_aux, bundle.c_occ_ri_beta,
          bundle.c_ri_beta, n_occ_b, n_ri, options.linalg_plan, cuda_device_id,
          options.device_memory_budget_bytes, bundle.ill_cond_c_ri, n_obs_ao);
    } else {
      auto metric_only = build_coul_df_uhf(cuda_device_id, proxy_obs, df_aux_system, true, false);
      n_aux = metric_only.naux;
      bundle.df_coul_corr_storage.nbf = n_ri_ao;
      bundle.df_coul_corr_storage.naux = n_aux;
      bundle.df_coul_corr_storage.metric = std::move(metric_only.metric);
      state.raw_coulomb_by_occ_alpha.assign(n_occ_a, std::vector<double>(n_aux * n_ri, 0.0));
      state.raw_coulomb_by_occ_beta.assign(n_occ_b, std::vector<double>(n_aux * n_ri, 0.0));
      for (const auto& tile : bundle.corr_aux_tiles) {
        const auto sub_aux = make_aux_tile_system_uhf(df_aux_system, tile);
        const auto df_tile = build_coul_df_uhf(cuda_device_id, ri_system, sub_aux, false, true);
        const auto ta = transform_occ_ri_three_center_uhf(
            df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri_alpha, bundle.c_ri_alpha,
            n_occ_a, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
            bundle.ill_cond_c_ri, n_obs_ao);
        const auto tb = transform_occ_ri_three_center_uhf(
            df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri_beta, bundle.c_ri_beta,
            n_occ_b, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
            bundle.ill_cond_c_ri, n_obs_ao);
        for (std::size_t i = 0; i < n_occ_a; ++i) {
          std::copy_n(ta[i].data(), tile.row_count * n_ri,
                      state.raw_coulomb_by_occ_alpha[i].data() + tile.row_begin * n_ri);
        }
        for (std::size_t i = 0; i < n_occ_b; ++i) {
          std::copy_n(tb[i].data(), tile.row_count * n_ri,
                      state.raw_coulomb_by_occ_beta[i].data() + tile.row_begin * n_ri);
        }
      }
    }
    bundle.coul_metric_corr_storage = factor_uhf_f12_coulomb_metric(
        bundle.df_coul_corr_storage.metric, n_aux, options.metric_relative_threshold,
        include_derivatives, options.linalg_plan);
    auto finish_corr_spin = [&](std::size_t n_occ_s,
                                const std::vector<std::vector<double>>& raw_by_occ,
                                std::vector<double>& raw_flat_out,
                                std::vector<std::vector<double>>& fit_by_occ) {
      raw_flat_out.assign(n_aux * n_occ_s * n_ri, 0.0);
      fit_by_occ.assign(n_occ_s, std::vector<double>(n_aux * n_ri, 0.0));
      if (n_occ_s == 0) return;
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        apply_uhf_coulomb_metric_inverse(bundle.coul_metric_corr_storage, raw_by_occ[i].data(),
                                         n_ri, fit_by_occ[i].data(), 1.0, 0.0, options.linalg_plan,
                                         cuda_device_id, bundle.ill_cond_c_ri);
        for (std::size_t a = 0; a < n_aux; ++a) {
          std::copy_n(raw_by_occ[i].data() + a * n_ri, n_ri,
                      raw_flat_out.data() + (a * n_occ_s + i) * n_ri);
        }
      }
    };
    finish_corr_spin(n_occ_a, state.raw_coulomb_by_occ_alpha, bundle.raw_coulomb_corr_occ_alpha,
                     state.fit_by_occ_alpha);
    finish_corr_spin(n_occ_b, state.raw_coulomb_by_occ_beta, bundle.raw_coulomb_corr_occ_beta,
                     state.fit_by_occ_beta);
  }
  state.used_inverse_cholesky_whitening = bundle.coul_metric_jk.used_inverse_cholesky ||
                                          bundle.coul_metric_corr().used_inverse_cholesky;
  state.corr_used_inverse_cholesky = bundle.coul_metric_corr().used_inverse_cholesky;
  state.corr_metric_condition_number =
      std::isfinite(bundle.coul_metric_corr().condition_number)
          ? std::max(1.0, bundle.coul_metric_corr().condition_number)
          : 1.0;

  // Build and MO-transform each F12 geminal operator once for both alpha and beta
  // (tiling over whole auxiliary shells whenever tile_corr is active).
  integrals::FittedSlater slater{};
  if (!integrals::make_fitted_slater(
          options.slater_beta, integrals::SlaterFitNormalization::negative_exponential_over_beta,
          slater)) {
    throw std::invalid_argument("failed to construct six-Gaussian Slater geminal fit");
  }
  auto build_geminal = [&](integrals::GeminalProduct op,
                           std::vector<std::vector<double>>& raw_a_out,
                           std::vector<std::vector<double>>& raw_b_out,
                           std::vector<double>& metric_out) {
    if (!tile_corr) {
      auto df_op = build_f12_df_uhf(cuda_device_id, ri_system, df_aux_system, op, slater, slater,
                                    true, true);
      raw_a_out = transform_occ_ri_three_center_uhf(
          df_op.three_center, n_ri_ao, n_aux, bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a,
          n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
          bundle.ill_cond_c_ri, n_obs_ao);
      raw_b_out = transform_occ_ri_three_center_uhf(
          df_op.three_center, n_ri_ao, n_aux, bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b, n_ri,
          options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
          bundle.ill_cond_c_ri, n_obs_ao);
      metric_out = std::move(df_op.metric);
      return;
    }
    auto metric_op =
        build_f12_df_uhf(cuda_device_id, proxy_obs, df_aux_system, op, slater, slater, true, false);
    metric_out = std::move(metric_op.metric);
    raw_a_out.assign(n_occ_a, std::vector<double>(n_aux * n_ri, 0.0));
    raw_b_out.assign(n_occ_b, std::vector<double>(n_aux * n_ri, 0.0));
    for (const auto& tile : bundle.corr_aux_tiles) {
      const auto sub_aux = make_aux_tile_system_uhf(df_aux_system, tile);
      const auto df_tile =
          build_f12_df_uhf(cuda_device_id, ri_system, sub_aux, op, slater, slater, false, true);
      const auto ta = transform_occ_ri_three_center_uhf(
          df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri_alpha, bundle.c_ri_alpha,
          n_occ_a, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
          bundle.ill_cond_c_ri, n_obs_ao);
      const auto tb = transform_occ_ri_three_center_uhf(
          df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri_beta, bundle.c_ri_beta,
          n_occ_b, n_ri, options.linalg_plan, cuda_device_id, options.device_memory_budget_bytes,
          bundle.ill_cond_c_ri, n_obs_ao);
      for (std::size_t i = 0; i < n_occ_a; ++i) {
        std::copy_n(ta[i].data(), tile.row_count * n_ri,
                    raw_a_out[i].data() + tile.row_begin * n_ri);
      }
      for (std::size_t i = 0; i < n_occ_b; ++i) {
        std::copy_n(tb[i].data(), tile.row_count * n_ri,
                    raw_b_out[i].data() + tile.row_begin * n_ri);
      }
    }
  };
  if (!options.skip_f12_geminals) {
    build_geminal(integrals::GeminalProduct::factor, state.raw_f12_by_occ_alpha,
                  state.raw_f12_by_occ_beta, state.metric_f12);
    build_geminal(integrals::GeminalProduct::product, state.raw_f12_squared_by_occ_alpha,
                  state.raw_f12_squared_by_occ_beta, state.metric_f12_squared);
    build_geminal(integrals::GeminalProduct::factor_over_distance,
                  state.raw_f12_over_coulomb_by_occ_alpha, state.raw_f12_over_coulomb_by_occ_beta,
                  state.metric_f12_over_coulomb);
    build_geminal(integrals::GeminalProduct::gradient_product,
                  state.raw_double_commutator_by_occ_alpha, state.raw_double_commutator_by_occ_beta,
                  state.metric_double_commutator);
  }

  state.hf_energy = bundle.uhf.total_energy;
  state.n_occ_alpha = n_occ_a;
  state.n_occ_beta = n_occ_b;
  state.n_vir_alpha = n_vir_a;
  state.n_vir_beta = n_vir_b;
  state.n_mo_obs = n_mo_obs;
  state.n_cabs = n_cabs;
  state.n_ri = n_ri;
  state.n_aux = n_aux;
  state.n_aux_jk = n_aux_jk;
  state.n_obs_ao = n_obs_ao;
  state.scf_iterations = bundle.uhf.iterations;
  state.aux_tile_count_jk = bundle.jk_aux_tiles.size();
  state.aux_tile_count_corr = bundle.corr_aux_tiles.size();
  state.homo_energy = bundle.uhf.homo_energy;
  state.lumo_energy = bundle.uhf.lumo_energy;
  state.homo_energy_alpha = bundle.uhf.homo_energy_alpha;
  state.homo_energy_beta = bundle.uhf.homo_energy_beta;
  state.has_spin_resolved_homo = bundle.uhf.has_spin_resolved_homo;
  state.s_squared = bundle.uhf.s_squared;
  state.spin_contamination = bundle.uhf.spin_contamination;
  state.stability_restarts = bundle.uhf.stability_restarts;
  state.internal_stability = bundle.uhf.internal_stability;
  state.orbital_energies_obs_alpha = bundle.uhf.eps_alpha;
  state.orbital_energies_obs_beta = bundle.uhf.eps_beta;
  state.mo_coefficients_obs_alpha = bundle.uhf.mo_alpha;
  state.mo_coefficients_obs_beta = bundle.uhf.mo_beta;
  state.obs_overlap = bundle.uhf.one_e.overlap;

  if (build_obs_corr_df) {
    populate_uhf_obs_corr_df(bundle, obs_system, df_aux_system, options.linalg_plan);
  }
  if (include_derivatives) {
    bundle.obs_system = obs_system;
    bundle.ri_system = std::move(ri_system);
    bundle.jk_aux_system = jk_aux_system;
    bundle.df_aux_system = df_aux_system;
    bundle.slater = slater;
  } else {
    // Release heavy 3-center DF tensors and one-electron derivatives when forces are not needed,
    // while retaining the compact 2D RI overlap and correlation metric needed by pair-local
    // CABS+ and embedded local fitting (#3621 §2c).
    auto keep_s_ri = std::move(bundle.ri_one_e.overlap);
    bundle.ri_one_e = {};
    bundle.ri_one_e.overlap = std::move(keep_s_ri);
    bundle.df_coul_jk.three_center.clear();
    bundle.df_coul_jk.three_center.shrink_to_fit();
    bundle.df_coul_corr_storage.three_center.clear();
    bundle.df_coul_corr_storage.three_center.shrink_to_fit();
  }
  return bundle;
}

std::vector<double> compute_df_uhf_forces(const DfUhfResult& uhf, const core::System& obs_system,
                                          const core::System& jk_aux_system,
                                          const tensor::CpuLinalgPlan& plan,
                                          int cuda_device_id = -1) {
  const std::size_t nbf = uhf.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = uhf.n_mo;
  const std::size_t naux = uhf.naux;
  const std::size_t ncoord = obs_system.atoms.size() * 3;

  auto make_spin_d_w = [&](const std::vector<double>& c, const std::vector<double>& eps,
                           std::size_t n_occ_s, std::vector<double>& c_occ, std::vector<double>& d,
                           std::vector<double>& w) {
    c_occ.assign(nbf * n_occ_s, 0.0);
    d.assign(nbf_sq, 0.0);
    w.assign(nbf_sq, 0.0);
    if (n_occ_s == 0) return;
    std::vector<double> c_occ_e(nbf * n_occ_s, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        const double v = c[mu * n_mo + i];
        c_occ[mu * n_occ_s + i] = v;
        c_occ_e[mu * n_occ_s + i] = v * eps[i];
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ_e.data(), c_occ.data(), w.data(), 1.0, 0.0,
                     plan);
  };
  std::vector<double> c_occ_a, d_a, w_a, c_occ_b, d_b, w_b;
  make_spin_d_w(uhf.mo_alpha, uhf.eps_alpha, uhf.n_occ_alpha, c_occ_a, d_a, w_a);
  make_spin_d_w(uhf.mo_beta, uhf.eps_beta, uhf.n_occ_beta, c_occ_b, d_b, w_b);
  std::vector<double> d_tot(nbf_sq, 0.0), w_tot(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf_sq; ++k) {
    d_tot[k] = d_a[k] + d_b[k];
    w_tot[k] = w_a[k] + w_b[k];
  }

  std::vector<double> t_tot(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, uhf.df.three_center.data(), d_tot.data(), t_tot.data(), 1.0,
                   0.0, plan);
  std::vector<double> c_tot(naux, 0.0);
  apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_tot.data(), 1, c_tot.data(), 1.0, 0.0,
                                   plan);

  // Build exchange 3c and metric weights: -0.5 K(D_a) - 0.5 K(D_b).
  // When full-rank, assemble w_metric directly from fitted c_tot and f_oo to avoid cond(J)^2
  // rounding amplification on ill-conditioned RI metrics (#3529).
  const bool full_rank_metric =
      (uhf.metric_factor.effective_rank == naux && uhf.metric_factor.response_valid);
  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
    for (std::size_t a = 0; a < naux; ++a) {
      w_3c[mn * naux + a] = c_tot[a] * d_tot[mn];
    }
  }
  std::vector<double> bar_j_inv(naux * naux, 0.0);
  std::vector<double> w_metric(naux * naux, 0.0);
  if (full_rank_metric) {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] = -0.5 * c_tot[a] * c_tot[b];
      }
    }
  } else {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] = 0.5 * t_tot[a] * t_tot[b];
      }
    }
  }

  auto add_spin_exchange = [&](const std::vector<double>& c_occ_s, std::size_t n_occ_s) {
    if (n_occ_s == 0) return;
    const std::size_t oo = n_occ_s * n_occ_s;
    std::vector<double> m_oo(naux * oo, 0.0);
    std::vector<double> ao_slice(nbf_sq, 0.0);
    std::vector<double> half(nbf * n_occ_s, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = uhf.df.three_center[(mu * nbf + nu) * naux + a];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, ao_slice.data(), c_occ_s.data(), half.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_occ_s, n_occ_s, nbf, c_occ_s.data(), half.data(),
                       m_oo.data() + a * oo, 1.0, 0.0, plan);
    }
    std::vector<double> f_oo(naux * oo, 0.0);
    apply_uhf_coulomb_metric_inverse(uhf.metric_factor, m_oo.data(), oo, f_oo.data(), 1.0, 0.0,
                                     plan);
    std::vector<double> k_slice(nbf_sq, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, n_occ_s, c_occ_s.data(), f_oo.data() + a * oo,
                       half.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, half.data(), c_occ_s.data(), k_slice.data(),
                       1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
          w_3c[(mu * nbf + nu) * naux + a] -= k_sym;
        }
      }
    }
    if (full_rank_metric) {
      tensor::cpu_gemm('N', 'T', naux, naux, oo, f_oo.data(), f_oo.data(), w_metric.data(), 0.5,
                       1.0, plan);
    } else {
      tensor::cpu_gemm('N', 'T', naux, naux, oo, m_oo.data(), m_oo.data(), bar_j_inv.data(), -0.5,
                       1.0, plan);
    }
  };
  add_spin_exchange(c_occ_a, uhf.n_occ_alpha);
  add_spin_exchange(c_occ_b, uhf.n_occ_beta);

  if (!full_rank_metric) {
    w_metric = uhf_coulomb_metric_inverse_pullback(uhf.df.metric, uhf.metric_factor, bar_j_inv,
                                                   uhf.metric_relative_threshold, plan);
  }
  const auto df_grad =
      contract_coul_df_deriv_uhf(cuda_device_id, obs_system, jk_aux_system, w_metric, w_3c);

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = uhf.one_e.nuclear_repulsion_derivative[coord] + df_grad[coord];
    const double* dh = uhf.one_e.hcore_derivative.data() + coord * nbf_sq;
    const double* ds = uhf.one_e.overlap_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += d_tot[mn] * dh[mn] - w_tot[mn] * ds[mn];
    }
    forces[coord] = -g;
  }
  return forces;
}

// Block-structured UHF CPHF vo-block Fock response operator:
// For symmetric pure-vo/ov perturbation matrices X_sigma (zeros on oo and vv),
// evaluates only the vo blocks of G_alpha(Xa, Xb) and G_beta(Xa, Xb):
//   J_vo_s(a, i) = sum_A B_vo_s[A](a, i) * (2*<B_vo_a[A], Xa> + 2*<B_vo_b[A], Xb>)
//   K_vo_s(a, i) = -sum_A [ B_vo_s[A] * (X_s^T * B_vo_s[A]) + (B_vv_s[A] * X_s) * B_oo_s[A] ]
// reducing per-GMRES-iteration work from 4*naux*n_mo^3 to naux*sum_s(v_s^2*o_s + 3*v_s*o_s^2).
struct UhfVoFockResponseWorkspace {
  std::size_t n_occ[2]{0, 0};
  std::size_t n_vir[2]{0, 0};
  std::size_t naux{0};
  std::vector<double> b_oo[2];
  std::vector<double> b_vo[2];
  std::vector<double> b_vv[2];
  mutable std::vector<double> q_aux;
  mutable std::vector<double> u_oo;
  mutable std::vector<double> w_vo;

  UhfVoFockResponseWorkspace(const DfUhfResult& uhf, std::size_t n_occ_a, std::size_t n_occ_b)
      : n_occ{n_occ_a, n_occ_b},
        n_vir{uhf.n_mo - n_occ_a, uhf.n_mo - n_occ_b},
        naux(uhf.naux),
        q_aux(naux, 0.0),
        u_oo(std::max(n_occ_a * n_occ_a, n_occ_b * n_occ_b), 0.0),
        w_vo(std::max(n_vir[0] * n_occ_a, n_vir[1] * n_occ_b), 0.0) {
    const std::size_t n_mo = uhf.n_mo;
    const std::size_t n_mo_sq = n_mo * n_mo;
    const std::vector<double>* src[2] = {&uhf.b_mo_alpha, &uhf.b_mo_beta};
    for (int s = 0; s < 2; ++s) {
      const std::size_t no = n_occ[s];
      const std::size_t nv = n_vir[s];
      b_oo[s].resize(naux * no * no);
      b_vo[s].resize(naux * nv * no);
      b_vv[s].resize(naux * nv * nv);
      for (std::size_t q = 0; q < naux; ++q) {
        const double* bq = src[s]->data() + q * n_mo_sq;
        double* oo = b_oo[s].data() + q * no * no;
        double* vo = b_vo[s].data() + q * nv * no;
        double* vv = b_vv[s].data() + q * nv * nv;
        for (std::size_t i = 0; i < no; ++i) {
          std::copy_n(bq + i * n_mo, no, oo + i * no);
        }
        for (std::size_t a = 0; a < nv; ++a) {
          const double* row = bq + (no + a) * n_mo;
          std::copy_n(row, no, vo + a * no);
          std::copy_n(row + no, nv, vv + a * nv);
        }
      }
    }
  }

  void apply(std::span<const double> x, std::span<double> y, const DfUhfResult& uhf,
             const tensor::CpuLinalgPlan& plan) const {
    const std::size_t ov[2] = {n_vir[0] * n_occ[0], n_vir[1] * n_occ[1]};
    const double* x_ptr[2] = {x.data(), x.data() + ov[0]};
    double* y_ptr[2] = {y.data(), y.data() + ov[0]};
    const std::vector<double>* eps[2] = {&uhf.eps_alpha, &uhf.eps_beta};

    // Diagonal orbital-energy gap term: (eps_a - eps_i) * x_{a,i}.
    for (int s = 0; s < 2; ++s) {
      const std::size_t no = n_occ[s];
      const std::size_t nv = n_vir[s];
      for (std::size_t a = 0; a < nv; ++a) {
        const double ea = (*eps[s])[no + a];
        for (std::size_t i = 0; i < no; ++i) {
          y_ptr[s][a * no + i] = (ea - (*eps[s])[i]) * x_ptr[s][a * no + i];
        }
      }
    }

    // Shared Coulomb response across alpha and beta.
    std::fill(q_aux.begin(), q_aux.end(), 0.0);
    for (int s = 0; s < 2; ++s) {
      if (ov[s] > 0 && naux > 0) {
        tensor::cpu_gemv('N', naux, ov[s], b_vo[s].data(), x_ptr[s], q_aux.data(), 2.0,
                         s == 0 ? 0.0 : 1.0, plan);
      }
    }
    for (int s = 0; s < 2; ++s) {
      if (ov[s] > 0 && naux > 0) {
        tensor::cpu_gemv('T', naux, ov[s], b_vo[s].data(), q_aux.data(), y_ptr[s], 1.0, 1.0, plan);
      }
    }

    // Spin-diagonal exchange response.
    for (int s = 0; s < 2; ++s) {
      const std::size_t no = n_occ[s];
      const std::size_t nv = n_vir[s];
      if (no == 0 || nv == 0) continue;
      for (std::size_t q = 0; q < naux; ++q) {
        const double* oo = b_oo[s].data() + q * no * no;
        const double* vo = b_vo[s].data() + q * nv * no;
        const double* vv = b_vv[s].data() + q * nv * nv;
        // Term 1: -B_vo * (X^T * B_vo)
        tensor::cpu_gemm('T', 'N', no, no, nv, x_ptr[s], vo, u_oo.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nv, no, no, vo, u_oo.data(), y_ptr[s], -1.0, 1.0, plan);
        // Term 2: -(B_vv * X) * B_oo
        tensor::cpu_gemm('N', 'N', nv, no, nv, vv, x_ptr[s], w_vo.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nv, no, no, w_vo.data(), oo, y_ptr[s], -1.0, 1.0, plan);
      }
    }
  }
};

// UHF 2-electron Fock response in canonical alpha/beta OBS MO frames:
//   G_alpha(Xa, Xb) = J(Xa + Xb) - K(Xa),  G_beta(Xa, Xb) = J(Xa + Xb) - K(Xb).
std::pair<std::vector<double>, std::vector<double>> apply_uhf_fock_response_mo(
    const DfUhfResult& uhf, const std::vector<double>& xa_mo, const std::vector<double>& xb_mo,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_mo = uhf.n_mo;
  const std::size_t n_mo_sq = n_mo * n_mo;
  const std::size_t naux = uhf.naux;
  std::vector<double> ga_mo(n_mo_sq, 0.0);
  std::vector<double> gb_mo(n_mo_sq, 0.0);
  // Shared Coulomb charge q_A = Tr(B_alpha[A] Xa) + Tr(B_beta[A] Xb).
  std::vector<double> q_aux(naux, 0.0);
  tensor::cpu_gemv('N', naux, n_mo_sq, uhf.b_mo_alpha.data(), xa_mo.data(), q_aux.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('N', naux, n_mo_sq, uhf.b_mo_beta.data(), xb_mo.data(), q_aux.data(), 1.0, 1.0,
                   plan);
  tensor::cpu_gemv('T', naux, n_mo_sq, uhf.b_mo_alpha.data(), q_aux.data(), ga_mo.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('T', naux, n_mo_sq, uhf.b_mo_beta.data(), q_aux.data(), gb_mo.data(), 1.0, 0.0,
                   plan);
  // Spin-diagonal exchange: -sum_A B_sigma[A] X_sigma B_sigma[A].
  std::vector<double> bp(n_mo_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double* ba = uhf.b_mo_alpha.data() + a * n_mo_sq;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, ba, xa_mo.data(), bp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp.data(), ba, ga_mo.data(), -1.0, 1.0, plan);
    const double* bb = uhf.b_mo_beta.data() + a * n_mo_sq;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bb, xb_mo.data(), bp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp.data(), bb, gb_mo.data(), -1.0, 1.0, plan);
  }
  return {std::move(ga_mo), std::move(gb_mo)};
}

// Contract symmetric AO relaxation densities (pa_ao, pb_ao) with skeleton UHF Fock derivative:
//   Tr((Pa + Pb) dH) + Tr((Pa + Pb) dJ(Da + Db)) - Tr(Pa dK(Da)) - Tr(Pb dK(Db)).
void accumulate_uhf_skeleton_fock_gradient(const DfUhfResult& uhf, const core::System& obs_system,
                                           const core::System& jk_aux_system,
                                           const std::vector<double>& pa_ao,
                                           const std::vector<double>& pb_ao,
                                           const tensor::CpuLinalgPlan& plan,
                                           std::vector<double>& grad, int cuda_device_id = -1) {
  const std::size_t nbf = uhf.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = uhf.n_mo;
  const std::size_t naux = uhf.naux;
  const std::size_t ncoord = grad.size();

  auto build_c_d = [&](const std::vector<double>& c, std::size_t n_occ_s,
                       std::vector<double>& c_occ, std::vector<double>& d) {
    c_occ.assign(nbf * n_occ_s, 0.0);
    d.assign(nbf_sq, 0.0);
    if (n_occ_s == 0) return;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        c_occ[mu * n_occ_s + i] = c[mu * n_mo + i];
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
  };
  std::vector<double> c_occ_a, d_a, c_occ_b, d_b;
  build_c_d(uhf.mo_alpha, uhf.n_occ_alpha, c_occ_a, d_a);
  build_c_d(uhf.mo_beta, uhf.n_occ_beta, c_occ_b, d_b);
  std::vector<double> d_tot(nbf_sq, 0.0), p_tot(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf_sq; ++k) {
    d_tot[k] = d_a[k] + d_b[k];
    p_tot[k] = pa_ao[k] + pb_ao[k];
  }

  std::vector<double> t_d(naux, 0.0), t_p(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, uhf.df.three_center.data(), d_tot.data(), t_d.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemv('T', nbf_sq, naux, uhf.df.three_center.data(), p_tot.data(), t_p.data(), 1.0,
                   0.0, plan);
  std::vector<double> c_d(naux, 0.0), c_p(naux, 0.0);
  apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_d.data(), 1, c_d.data(), 1.0, 0.0, plan);
  apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_p.data(), 1, c_p.data(), 1.0, 0.0, plan);

  const bool full_rank_metric =
      (uhf.metric_factor.effective_rank == naux && uhf.metric_factor.response_valid);
  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
    for (std::size_t a = 0; a < naux; ++a) {
      w_3c[mn * naux + a] = c_d[a] * p_tot[mn] + c_p[a] * d_tot[mn];
    }
  }
  std::vector<double> bar_j_inv(naux * naux, 0.0);
  std::vector<double> w_metric(naux * naux, 0.0);
  if (full_rank_metric) {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] = -0.5 * (c_p[a] * c_d[b] + c_d[a] * c_p[b]);
      }
    }
  } else {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] = t_p[a] * t_d[b];
      }
    }
  }

  auto add_spin_k = [&](const std::vector<double>& c_occ_s, std::size_t n_occ_s,
                        const std::vector<double>& p_ao_s) {
    if (n_occ_s == 0) return;
    std::vector<double> t_occ(naux * nbf * n_occ_s, 0.0);
    std::vector<double> ao_slice(nbf_sq, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = uhf.df.three_center[(mu * nbf + nu) * naux + a];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, ao_slice.data(), c_occ_s.data(),
                       t_occ.data() + a * nbf * n_occ_s, 1.0, 0.0, plan);
    }
    std::vector<double> f_occ(naux * nbf * n_occ_s, 0.0);
    apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_occ.data(), nbf * n_occ_s, f_occ.data(),
                                     1.0, 0.0, plan);
    std::vector<double> pf_occ(naux * nbf * n_occ_s, 0.0);
    std::vector<double> pt_occ(naux * nbf * n_occ_s, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, p_ao_s.data(), f_occ.data() + a * nbf * n_occ_s,
                       pf_occ.data() + a * nbf * n_occ_s, 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, p_ao_s.data(), t_occ.data() + a * nbf * n_occ_s,
                       pt_occ.data() + a * nbf * n_occ_s, 1.0, 0.0, plan);
    }
    std::vector<double> k_slice(nbf_sq, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, pf_occ.data() + a * nbf * n_occ_s,
                       c_occ_s.data(), k_slice.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
          w_3c[(mu * nbf + nu) * naux + a] -= 2.0 * k_sym;
        }
      }
    }
    if (full_rank_metric) {
      std::vector<double> f_p_occ(naux * nbf * n_occ_s, 0.0);
      apply_uhf_coulomb_metric_inverse(uhf.metric_factor, pt_occ.data(), nbf * n_occ_s,
                                       f_p_occ.data(), 1.0, 0.0, plan);
      std::vector<double> ex_w(naux * naux, 0.0);
      tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ_s, f_p_occ.data(), f_occ.data(),
                       ex_w.data(), 1.0, 0.0, plan);
      for (std::size_t a = 0; a < naux; ++a) {
        for (std::size_t b = 0; b < naux; ++b) {
          w_metric[a * naux + b] += 0.5 * (ex_w[a * naux + b] + ex_w[b * naux + a]);
        }
      }
    } else {
      tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ_s, pt_occ.data(), t_occ.data(),
                       bar_j_inv.data(), -1.0, 1.0, plan);
    }
  };
  add_spin_k(c_occ_a, uhf.n_occ_alpha, pa_ao);
  add_spin_k(c_occ_b, uhf.n_occ_beta, pb_ao);

  if (!full_rank_metric) {
    w_metric = uhf_coulomb_metric_inverse_pullback(uhf.df.metric, uhf.metric_factor, bar_j_inv,
                                                   uhf.metric_relative_threshold, plan);
  }
  const auto df_grad =
      contract_coul_df_deriv_uhf(cuda_device_id, obs_system, jk_aux_system, w_metric, w_3c);

  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = df_grad[coord];
    const double* dh = uhf.one_e.hcore_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += p_tot[mn] * dh[mn];
    }
    grad[coord] += g;
  }
}

std::vector<double> pullback_uhf_ri_cotangents_to_forces(
    const FullMolecularUhfF12Bundle& bundle, const MolecularF12UhfRiCotangents& cot,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc,
    detail::CabsObjective objective = detail::CabsObjective::invariant_subspace) {
  F12ProfileScope prof("pullback_total");
  const auto& st = bundle.state;
  const std::size_t n_occ_a = st.n_occ_alpha;
  const std::size_t n_occ_b = st.n_occ_beta;
  const std::size_t n_vir_a = st.n_vir_alpha;
  const std::size_t n_vir_b = st.n_vir_beta;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_ri_sq = n_ri * n_ri;
  const std::size_t n_aux = st.n_aux;
  const std::size_t n_aux_jk = st.n_aux_jk;
  const std::size_t n_obs_ao = bundle.n_obs_ao;
  const std::size_t n_cabs_ao = bundle.n_cabs_ao;
  const std::size_t n_ri_ao = bundle.n_ri_ao;
  const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
  const std::size_t n_mo_obs = bundle.n_mo_obs;
  const std::size_t ncoord = bundle.ncoord;

  const bool use_compensated = bundle.state.used_inverse_cholesky_whitening || bundle.ill_cond_c_ri;
  ScopedUhfLinalgPlan scoped_plan(plan, use_compensated, bundle.cuda_device_id);
  namespace fit_aot = generativeqc::f12::coulomb_fit_aot;

  auto any_nonzero = [](const std::vector<double>& v) {
    return std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; });
  };

  // Step 1: Pull back UHF extended DF Fock & exchange (exact VJP of F_s = H_s + J(Da+Db) - K(Ds)).
  const core::System proxy_obs = make_single_shell_orbital_proxy_uhf(bundle.obs_system);
  const std::size_t proxy_nbf = molecule::ao_count(proxy_obs);
  const std::size_t proxy_nbf_sq = proxy_nbf * proxy_nbf;
  const bool tile_jk = bundle.jk_aux_tiles.size() > 1;
  const bool tile_corr = bundle.corr_aux_tiles.size() > 1;

  std::vector<double> bar_hcore_a = cot.bar_fock_alpha;
  std::vector<double> bar_hcore_b = cot.bar_fock_beta;
  std::vector<double> bar_fit_jk_a(n_aux_jk * n_occ_a * n_ri, 0.0);
  std::vector<double> bar_fit_jk_b(n_aux_jk * n_occ_b * n_ri, 0.0);
  std::vector<double> bar_raw_jk_occ_a(n_aux_jk * n_occ_a * n_ri, 0.0);
  std::vector<double> bar_raw_jk_occ_b(n_aux_jk * n_occ_b * n_ri, 0.0);
  std::vector<double> bar_fock_ao;
  const bool has_bar_fock = any_nonzero(cot.bar_fock_alpha) || any_nonzero(cot.bar_fock_beta);

  std::vector<double> bar_q(n_aux_jk, 0.0);
  if (has_bar_fock) {
    bar_fock_ao.assign(n_ri_ao_sq, 0.0);
    if (bundle.ill_cond_c_ri) {
      if (any_nonzero(cot.bar_fock_alpha)) {
        uhf_dd_bilateral_transform(bundle.cuda_device_id, /*trans_c=*/true, n_ri_ao, n_ri, n_ri,
                                   bundle.c_ri_alpha.data(), bundle.c_ri_alpha.data(),
                                   cot.bar_fock_alpha.data(), nullptr, 1.0, bar_fock_ao.data());
      }
      if (any_nonzero(cot.bar_fock_beta)) {
        uhf_dd_bilateral_transform(bundle.cuda_device_id, /*trans_c=*/true, n_ri_ao, n_ri, n_ri,
                                   bundle.c_ri_beta.data(), bundle.c_ri_beta.data(),
                                   cot.bar_fock_beta.data(), nullptr, 1.0, bar_fock_ao.data());
      }
    } else {
      std::vector<double> tmp_ao(n_ri_ao * n_ri, 0.0);
      if (any_nonzero(cot.bar_fock_alpha)) {
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, bundle.c_ri_alpha.data(),
                         cot.bar_fock_alpha.data(), tmp_ao.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp_ao.data(), bundle.c_ri_alpha.data(),
                         bar_fock_ao.data(), 1.0, 1.0, plan);
      }
      if (any_nonzero(cot.bar_fock_beta)) {
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, bundle.c_ri_beta.data(),
                         cot.bar_fock_beta.data(), tmp_ao.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp_ao.data(), bundle.c_ri_beta.data(),
                         bar_fock_ao.data(), 1.0, 1.0, plan);
      }
    }
    auto accum_bar_q_panel = [&](const double* ao_mnq, std::size_t col_off, std::size_t ncols) {
      if (bundle.ill_cond_c_ri) {
        detail::compute_compensated_bar_q_cpu(n_ri_ao_sq, ncols, ao_mnq, bar_fock_ao.data(),
                                              bar_q.data() + col_off);
      } else {
        tensor::cpu_gemv('T', n_ri_ao_sq, ncols, ao_mnq, bar_fock_ao.data(), bar_q.data() + col_off,
                         1.0, 0.0, plan);
      }
    };
    if (!tile_jk) {
      accum_bar_q_panel(bundle.df_coul_jk.three_center.data(), 0, n_aux_jk);
    } else {
      for (const auto& tile : bundle.jk_aux_tiles) {
        const auto sub_aux = make_aux_tile_system_uhf(bundle.jk_aux_system, tile);
        const auto df_tile =
            build_coul_df_uhf(bundle.cuda_device_id, bundle.ri_system, sub_aux, false, true);
        accum_bar_q_panel(df_tile.three_center.data(), tile.row_begin, tile.row_count);
      }
    }
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      const double bqa = bar_q[a];
      for (std::size_t i = 0; i < n_occ_a; ++i) {
        bar_fit_jk_a[(a * n_occ_a + i) * n_ri + i] += bqa;
      }
      for (std::size_t i = 0; i < n_occ_b; ++i) {
        bar_fit_jk_b[(a * n_occ_b + i) * n_ri + i] += bqa;
      }
    }
  }

  auto pullback_spin_exchange =
      [&](const std::vector<double>& bar_f, const std::vector<double>& bar_ex,
          const std::vector<double>& raw_occ, const std::vector<double>& fit_occ,
          std::size_t n_occ_s, std::vector<double>& bar_fit_out, std::vector<double>& bar_raw_out) {
        if (n_occ_s == 0) return;
        std::vector<double> bar_k(n_ri_sq, 0.0);
        for (std::size_t k = 0; k < n_ri_sq; ++k) {
          bar_k[k] = bar_ex[k] - bar_f[k];
        }
        const std::size_t ao_dim = n_aux_jk * n_occ_s;
        if (bundle.ill_cond_c_ri) {
#if GENERATIVEQC_HAS_CUDA
          if (bundle.cuda_device_id >= 0) {
            dd_gemm_cuda(bundle.cuda_device_id, false, true, ao_dim, n_ri, n_ri, 1.0,
                         raw_occ.data(), n_ri, bar_k.data(), n_ri, 1.0, bar_fit_out.data(), n_ri);
            dd_gemm_cuda(bundle.cuda_device_id, false, false, ao_dim, n_ri, n_ri, 1.0,
                         fit_occ.data(), n_ri, bar_k.data(), n_ri, 1.0, bar_raw_out.data(), n_ri);
          } else
#endif
          {
            tensor::cpu_gemm_compensated(false, true, ao_dim, n_ri, n_ri, 1.0, raw_occ.data(), n_ri,
                                         bar_k.data(), n_ri, 1.0, bar_fit_out.data(), n_ri);
            tensor::cpu_gemm_compensated(false, false, ao_dim, n_ri, n_ri, 1.0, fit_occ.data(),
                                         n_ri, bar_k.data(), n_ri, 1.0, bar_raw_out.data(), n_ri);
          }
        } else {
          tensor::cpu_gemm('N', 'T', ao_dim, n_ri, n_ri, raw_occ.data(), bar_k.data(),
                           bar_fit_out.data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'N', ao_dim, n_ri, n_ri, fit_occ.data(), bar_k.data(),
                           bar_raw_out.data(), 1.0, 1.0, plan);
        }
      };
  pullback_spin_exchange(cot.bar_fock_alpha, cot.bar_exchange_alpha,
                         bundle.raw_coulomb_jk_occ_alpha, st.fit_occ_alpha, n_occ_a, bar_fit_jk_a,
                         bar_raw_jk_occ_a);
  pullback_spin_exchange(cot.bar_fock_beta, cot.bar_exchange_beta, bundle.raw_coulomb_jk_occ_beta,
                         st.fit_occ_beta, n_occ_b, bar_fit_jk_b, bar_raw_jk_occ_b);

  // Step 2: Pull back JK and correlation Coulomb fits (cutoff-aware metric response).
  auto pullback_coulomb_fit_spin = [&](const integrals::DensityFittingIntegralData& df_coul,
                                       const integrals::DensityFittingMetricFactor& metric_factor,
                                       const std::vector<double>& bar_fit,
                                       const std::vector<double>& raw_coul, std::size_t n_a,
                                       std::size_t n_occ_s, std::vector<double>& bar_metric_acc,
                                       std::vector<double>& bar_raw_acc,
                                       bool /*scatter_into_full_ri*/) {
    if (n_occ_s == 0 || !any_nonzero(bar_fit)) return;
    const std::size_t pairs = n_occ_s * n_ri;
    std::vector<double> fit_arena(fit_aot::coulomb_fit_response_arena_elements(n_a, pairs), 0.0);
    fit_aot::coulomb_fit_response_Inputs cf_in{};
    cf_in.fit_bar = bar_fit.data();
    cf_in.metric_whitener = metric_factor.inverse_square_root.data();
    cf_in.three_center = raw_coul.data();
    const auto cf_out = fit_aot::run_coulomb_fit_response_cpu(n_a, pairs, cf_in, fit_arena.data(),
                                                              fit_arena.size(), &dispatch_uhf_gemm);
    work_acc += fit_aot::coulomb_fit_response_contraction_work(n_a, pairs);
    if (metric_factor.effective_rank < n_a) {
      std::vector<double> j_inv(n_a * n_a, 0.0);
      tensor::cpu_gemm('T', 'N', n_a, n_a, n_a, metric_factor.inverse_square_root.data(),
                       metric_factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
      std::vector<double> bar_j_inv(n_a * n_a, 0.0);
      tensor::cpu_gemm('N', 'T', n_a, n_a, pairs, bar_fit.data(), raw_coul.data(), bar_j_inv.data(),
                       1.0, 0.0, plan);
      const auto dm = integrals::density_fitting_metric_response(
          df_coul.metric, j_inv, bar_j_inv, n_a, bundle.metric_relative_threshold,
          tensor::SymmetricMatrixFunction::pseudoinverse);
      for (std::size_t k = 0; k < bar_metric_acc.size(); ++k) bar_metric_acc[k] += dm[k];
    } else {
      for (std::size_t k = 0; k < bar_metric_acc.size(); ++k) {
        bar_metric_acc[k] += cf_out.metric_bar[k];
      }
    }
    for (std::size_t k = 0; k < bar_raw_acc.size(); ++k) {
      bar_raw_acc[k] += cf_out.three_center_bar[k];
    }
  };

  std::vector<double> bar_metric_jk(n_aux_jk * n_aux_jk, 0.0);
  pullback_coulomb_fit_spin(bundle.df_coul_jk, bundle.coul_metric_jk, bar_fit_jk_a,
                            bundle.raw_coulomb_jk_occ_alpha, n_aux_jk, n_occ_a, bar_metric_jk,
                            bar_raw_jk_occ_a, false);
  pullback_coulomb_fit_spin(bundle.df_coul_jk, bundle.coul_metric_jk, bar_fit_jk_b,
                            bundle.raw_coulomb_jk_occ_beta, n_aux_jk, n_occ_b, bar_metric_jk,
                            bar_raw_jk_occ_b, false);

  std::vector<double> bar_raw_coul_corr_a = cot.bar_raw_coul_corr_alpha;
  std::vector<double> bar_raw_coul_corr_b = cot.bar_raw_coul_corr_beta;
  std::vector<double> bar_metric_corr(n_aux * n_aux, 0.0);
  pullback_coulomb_fit_spin(bundle.df_coul_corr(), bundle.coul_metric_corr(),
                            cot.bar_fit_corr_alpha, bundle.raw_coulomb_corr_occ_alpha, n_aux,
                            n_occ_a, bar_metric_corr, bar_raw_coul_corr_a, false);
  pullback_coulomb_fit_spin(bundle.df_coul_corr(), bundle.coul_metric_corr(), cot.bar_fit_corr_beta,
                            bundle.raw_coulomb_corr_occ_beta, n_aux, n_occ_b, bar_metric_corr,
                            bar_raw_coul_corr_b, false);

  // Step 3: Pull back MO integral cotangents to AO nuclear derivatives and bar_c_ri_{alpha,beta}.
  std::vector<double> grad(ncoord, 0.0);
  std::vector<double> bar_c_ri_a(n_ri_ao * n_ri, 0.0);
  std::vector<double> bar_c_ri_b(n_ri_ao * n_ri, 0.0);
  std::vector<double> bar_c_ri_a_lo(bundle.ill_cond_c_ri ? (n_ri_ao * n_ri) : 0, 0.0);
  std::vector<double> bar_c_ri_b_lo(bundle.ill_cond_c_ri ? (n_ri_ao * n_ri) : 0, 0.0);

  // 3a. H_core_ri_{alpha,beta} = C_ri_s^T H_ao C_ri_s. (Under ill_cond_c_ri, bar_c_ri_s +=
  //     (H_ao + J_ao) * C_ri_s * bar_sym is fused in 106-bit DD in step 3b below.)
  if (bundle.ill_cond_c_ri) {
    if (has_bar_fock) {
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        const double* dh = bundle.ri_one_e.hcore_derivative.data() + coord * n_ri_ao_sq;
        double hi = 0.0, lo = 0.0;
        for (std::size_t k = 0; k < n_ri_ao_sq; ++k) {
          const double p1 = bar_fock_ao[k] * dh[k];
          const double e1 = std::fma(bar_fock_ao[k], dh[k], -p1);
          const double s = hi + p1;
          const double v = s - hi;
          const double se = (hi - (s - v)) + (p1 - v);
          const double t = lo + e1 + se;
          hi = s + t;
          lo = t - (hi - s);
        }
        grad[coord] += hi + lo;
      }
    }
  } else {
    auto pullback_hcore_spin = [&](const std::vector<double>& bar_h,
                                   const std::vector<double>& c_ri,
                                   std::vector<double>& bar_c_ri_out) {
      if (!any_nonzero(bar_h)) return;
      std::vector<double> bar_sym(n_ri_sq, 0.0);
      for (std::size_t p = 0; p < n_ri; ++p) {
        for (std::size_t q = 0; q < n_ri; ++q) {
          bar_sym[p * n_ri + q] = bar_h[p * n_ri + q] + bar_h[q * n_ri + p];
        }
      }
      std::vector<double> h_c(n_ri_ao * n_ri, 0.0);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.hcore.data(), c_ri.data(),
                       h_c.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, h_c.data(), bar_sym.data(),
                       bar_c_ri_out.data(), 1.0, 1.0, plan);
      std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
      std::vector<double> bar_h_ao(n_ri_ao_sq, 0.0);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, c_ri.data(), bar_h.data(), tmp.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), c_ri.data(), bar_h_ao.data(),
                       1.0, 0.0, plan);
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        const double* dh = bundle.ri_one_e.hcore_derivative.data() + coord * n_ri_ao_sq;
        double acc = 0.0;
        for (std::size_t k = 0; k < n_ri_ao_sq; ++k) acc += bar_h_ao[k] * dh[k];
        grad[coord] += acc;
      }
    };
    pullback_hcore_spin(bar_hcore_a, bundle.c_ri_alpha, bar_c_ri_a);
    pullback_hcore_spin(bar_hcore_b, bundle.c_ri_beta, bar_c_ri_b);
  }

  // 3a'. Cross-overlap S_ab = C_ri_alpha^T S_ri C_ri_beta pullback.
  if (any_nonzero(cot.bar_cross_overlap)) {
    std::vector<double> bar_s_ao(n_ri_ao_sq, 0.0);
    if (bundle.ill_cond_c_ri) {
      uhf_dd_chain_right(bundle.cuda_device_id, /*trans_b=*/true, n_ri_ao, n_ri, n_ri,
                         bundle.ri_one_e.overlap.data(), nullptr, bundle.c_ri_beta.data(),
                         cot.bar_cross_overlap.data(), 1.0, bar_c_ri_a.data(),
                         bar_c_ri_a_lo.data());
      uhf_dd_chain_right(bundle.cuda_device_id, /*trans_b=*/false, n_ri_ao, n_ri, n_ri,
                         bundle.ri_one_e.overlap.data(), nullptr, bundle.c_ri_alpha.data(),
                         cot.bar_cross_overlap.data(), 1.0, bar_c_ri_b.data(),
                         bar_c_ri_b_lo.data());
      uhf_dd_bilateral_transform(bundle.cuda_device_id, /*trans_c=*/true, n_ri_ao, n_ri, n_ri,
                                 bundle.c_ri_alpha.data(), bundle.c_ri_beta.data(),
                                 cot.bar_cross_overlap.data(), nullptr, 0.0, bar_s_ao.data());
    } else {
      std::vector<double> sc_b(n_ri_ao * n_ri, 0.0);
      std::vector<double> sc_a(n_ri_ao * n_ri, 0.0);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.overlap.data(),
                       bundle.c_ri_beta.data(), sc_b.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri, n_ri, sc_b.data(), cot.bar_cross_overlap.data(),
                       bar_c_ri_a.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.overlap.data(),
                       bundle.c_ri_alpha.data(), sc_a.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, sc_a.data(), cot.bar_cross_overlap.data(),
                       bar_c_ri_b.data(), 1.0, 1.0, plan);
      std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, bundle.c_ri_alpha.data(),
                       cot.bar_cross_overlap.data(), tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), bundle.c_ri_beta.data(),
                       bar_s_ao.data(), 1.0, 0.0, plan);
    }
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) acc += bar_s_ao[k] * ds[k];
      grad[coord] += acc;
    }
  }

  // Helper to accumulate occupied-left 3c pullback over an auxiliary row range [row_begin,
  // row_begin+row_count) in O(row_count * n_occ_s * n_ri_ao^2) (CUDA cuBLAS when available, exact
  // O(Q * O * N^2) CPU fallback).
  auto accum_occ_3c_spin_tile =
      [&](const std::vector<double>& bar_t_occ, const std::vector<double>& ao_three_center,
          std::size_t row_begin, std::size_t row_count, const std::vector<double>& c_occ_ri,
          const std::vector<double>& c_ri, std::size_t n_occ_s, std::vector<double>& bar_c_ri_out,
          std::vector<double>& bar_3c_ao_acc) {
        if (n_occ_s == 0 || row_count == 0 || !any_nonzero(bar_t_occ)) return;
        std::vector<double>* lo_ptr =
            bundle.ill_cond_c_ri
                ? ((&bar_c_ri_out == &bar_c_ri_a) ? &bar_c_ri_a_lo : &bar_c_ri_b_lo)
                : nullptr;
#if GENERATIVEQC_HAS_CUDA
        if (bundle.cuda_device_id >= 0) {
          pullback_occ_ri_three_center_cuda(
              bundle.cuda_device_id, bar_t_occ.data(), ao_three_center.data(), n_ri_ao, row_begin,
              row_count, c_occ_ri, c_ri, n_occ_s, n_ri, bar_c_ri_out, bar_3c_ao_acc,
              bundle.device_memory_budget_bytes, bundle.ill_cond_c_ri, lo_ptr, n_obs_ao);
          return;
        }
#endif
        std::vector<double> ao_slice(n_ri_ao_sq, 0.0);
        std::vector<double> w_occ_ao(n_occ_s * n_ri_ao, 0.0);
        std::vector<double> ao_c_occ(n_ri_ao * n_occ_s, 0.0);
        std::vector<double> bar_c_occ_add(n_ri_ao * n_occ_s, 0.0);
        std::vector<double> bar_ao_slice(n_ri_ao_sq, 0.0);
        for (std::size_t la = 0; la < row_count; ++la) {
          const std::size_t a = row_begin + la;
          const double* bt = bar_t_occ.data() + a * n_occ_s * n_ri;
          for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
              ao_slice[mu * n_ri_ao + nu] = ao_three_center[(mu * n_ri_ao + nu) * row_count + la];
            }
          }
          if (bundle.ill_cond_c_ri) {
            tensor::cpu_gemm_compensated(false, true, n_occ_s, n_ri_ao, n_ri, 1.0, bt, n_ri,
                                         c_ri.data(), n_ri, 0.0, w_occ_ao.data(), n_ri_ao);
          } else {
            tensor::cpu_gemm('N', 'T', n_occ_s, n_ri_ao, n_ri, bt, c_ri.data(), w_occ_ao.data(),
                             1.0, 0.0, plan);
          }
          tensor::cpu_gemm('N', 'T', n_ri_ao, n_occ_s, n_ri_ao, ao_slice.data(), w_occ_ao.data(),
                           bar_c_occ_add.data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
            for (std::size_t i = 0; i < n_occ_s; ++i) {
              if (lo_ptr != nullptr) {
                const std::size_t idx = mu * n_ri + i;
                const UhfDd sum = uhf_dd_add({bar_c_ri_out[idx], (*lo_ptr)[idx]},
                                             {bar_c_occ_add[mu * n_occ_s + i], 0.0});
                bar_c_ri_out[idx] = sum.hi;
                (*lo_ptr)[idx] = sum.lo;
              } else {
                bar_c_ri_out[mu * n_ri + i] += bar_c_occ_add[mu * n_occ_s + i];
              }
            }
          }
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_occ_s, n_ri_ao, ao_slice.data(), c_occ_ri.data(),
                           ao_c_occ.data(), 1.0, 0.0, plan);
          if (lo_ptr != nullptr) {
            uhf_dd_gemm_hilo(-1, false, false, n_ri_ao, n_ri, n_occ_s, 1.0, ao_c_occ.data(),
                             nullptr, n_occ_s, bt, nullptr, n_ri, 1.0, bar_c_ri_out.data(),
                             lo_ptr->data(), n_ri);
          } else {
            tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_occ_s, ao_c_occ.data(), bt,
                             bar_c_ri_out.data(), 1.0, 1.0, plan);
          }
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri_ao, n_occ_s, c_occ_ri.data(), w_occ_ao.data(),
                           bar_ao_slice.data(), 1.0, 0.0, plan);
          for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
            bar_3c_ao_acc[mn * row_count + la] += bar_ao_slice[mn];
          }
        }
      };

  // 3b. JK Coulomb pullback: rank-1 J_ao (O(Q * N^2)) + occupied-left K (O(Q * O * N^2)).
  const bool has_jk_occ = any_nonzero(bar_raw_jk_occ_a) || any_nonzero(bar_raw_jk_occ_b);
  if (any_nonzero(bar_metric_jk) || has_bar_fock || has_jk_occ) {
    if (!tile_jk) {
      std::vector<double> bar_3c_ao(n_ri_ao_sq * n_aux_jk, 0.0);
      if (has_bar_fock) {
        for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
          const double bf = bar_fock_ao[mn];
          double* row = bar_3c_ao.data() + mn * n_aux_jk;
          for (std::size_t a = 0; a < n_aux_jk; ++a) {
            row[a] += bundle.jk_total_charge[a] * bf;
          }
        }
      }
      accum_occ_3c_spin_tile(bar_raw_jk_occ_a, bundle.df_coul_jk.three_center, 0, n_aux_jk,
                             bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a, bar_c_ri_a,
                             bar_3c_ao);
      accum_occ_3c_spin_tile(bar_raw_jk_occ_b, bundle.df_coul_jk.three_center, 0, n_aux_jk,
                             bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b, bar_c_ri_b,
                             bar_3c_ao);
      const auto df_grad = contract_coul_df_deriv_uhf(
          bundle.cuda_device_id, bundle.ri_system, bundle.jk_aux_system, bar_metric_jk, bar_3c_ao);
      for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += df_grad[coord];
    } else {
      if (any_nonzero(bar_metric_jk)) {
        const auto m_grad = contract_coul_df_deriv_uhf(bundle.cuda_device_id, proxy_obs,
                                                       bundle.jk_aux_system, bar_metric_jk, {});
        for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += m_grad[coord];
      }
      if (has_bar_fock || has_jk_occ) {
        for (const auto& tile : bundle.jk_aux_tiles) {
          const auto sub_aux = make_aux_tile_system_uhf(bundle.jk_aux_system, tile);
          const auto df_tile =
              build_coul_df_uhf(bundle.cuda_device_id, bundle.ri_system, sub_aux, false, true);
          std::vector<double> bar_3c_ao_tile(n_ri_ao_sq * tile.row_count, 0.0);
          if (has_bar_fock) {
            for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
              const double bf = bar_fock_ao[mn];
              for (std::size_t la = 0; la < tile.row_count; ++la) {
                bar_3c_ao_tile[mn * tile.row_count + la] +=
                    bundle.jk_total_charge[tile.row_begin + la] * bf;
              }
            }
          }
          accum_occ_3c_spin_tile(bar_raw_jk_occ_a, df_tile.three_center, tile.row_begin,
                                 tile.row_count, bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a,
                                 bar_c_ri_a, bar_3c_ao_tile);
          accum_occ_3c_spin_tile(bar_raw_jk_occ_b, df_tile.three_center, tile.row_begin,
                                 tile.row_count, bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b,
                                 bar_c_ri_b, bar_3c_ao_tile);
          const auto t_grad = contract_coul_df_deriv_uhf(bundle.cuda_device_id, bundle.ri_system,
                                                         sub_aux, {}, bar_3c_ao_tile);
          for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += t_grad[coord];
        }
      }
    }
    if (has_bar_fock) {
      auto add_j_c_ri = [&](const std::vector<double>& bar_f, const std::vector<double>& c_ri,
                            std::vector<double>& bar_c_ri_out) {
        if (!any_nonzero(bar_f)) return;
        std::vector<double> bar_sym(n_ri_sq, 0.0);
        for (std::size_t p = 0; p < n_ri; ++p) {
          for (std::size_t q = 0; q < n_ri; ++q) {
            bar_sym[p * n_ri + q] = bar_f[p * n_ri + q] + bar_f[q * n_ri + p];
          }
        }
        if (bundle.ill_cond_c_ri) {
          double* lo_out =
              (&bar_c_ri_out == &bar_c_ri_a) ? bar_c_ri_a_lo.data() : bar_c_ri_b_lo.data();
          uhf_dd_chain_right(bundle.cuda_device_id, /*trans_b=*/false, n_ri_ao, n_ri, n_ri,
                             bundle.ri_response_operator.data(),
                             bundle.ri_response_operator_lo.data(), c_ri.data(), bar_sym.data(),
                             1.0, bar_c_ri_out.data(), lo_out);
        } else {
          std::vector<double> j_c(n_ri_ao * n_ri, 0.0);
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_response_operator.data(),
                           c_ri.data(), j_c.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, j_c.data(), bar_sym.data(),
                           bar_c_ri_out.data(), 1.0, 1.0, plan);
        }
      };
      add_j_c_ri(cot.bar_fock_alpha, bundle.c_ri_alpha, bar_c_ri_a);
      add_j_c_ri(cot.bar_fock_beta, bundle.c_ri_beta, bar_c_ri_b);
    }
  }

  // 3c. Correlation Coulomb (RI occupied + optional OBS UCCSD/(T)/V_sp DF tensors).
  const std::size_t obs_mo_sq = n_mo_obs * n_mo_obs;
  auto reduce_obs_corr_spin = [&](const std::vector<double>& bar_b,
                                  const std::vector<double>& bar_fit,
                                  const std::vector<double>& bar_raw,
                                  const std::vector<double>& raw_obs_ref,
                                  const std::vector<double>& b_obs_ref,
                                  const std::vector<double>& fit_obs_ref) {
    std::vector<double> total_bar_raw;
    const bool hb = !bar_b.empty() && any_nonzero(bar_b);
    const bool hf = !bar_fit.empty() && any_nonzero(bar_fit);
    const bool hr = !bar_raw.empty() && any_nonzero(bar_raw);
    if (!hb && !hf && !hr) return total_bar_raw;
    if (raw_obs_ref.size() != n_aux * obs_mo_sq) {
      throw std::logic_error("UHF OBS correlation DF pullback requested without OBS DF tensors");
    }
    total_bar_raw.assign(n_aux * obs_mo_sq, 0.0);
    if (hr) {
      for (std::size_t k = 0; k < total_bar_raw.size(); ++k) total_bar_raw[k] += bar_raw[k];
    }
    const auto& metric_corr = bundle.coul_metric_corr();
    if (hb) {
      tensor::cpu_gemm('T', 'N', n_aux, obs_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                       bar_b.data(), total_bar_raw.data(), 1.0, 1.0, plan);
      std::vector<double> dm;
      if (metric_corr.used_inverse_cholesky) {
        std::vector<double> m_mat(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_b.data(), b_obs_ref.data(),
                         m_mat.data(), 1.0, 0.0, plan);
        dm = uhf_coulomb_metric_cholesky_gram_pullback(metric_corr, m_mat, plan);
      } else {
        std::vector<double> bar_w(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_b.data(), raw_obs_ref.data(),
                         bar_w.data(), 1.0, 0.0, plan);
        dm = uhf_coulomb_metric_whitener_pullback(bundle.df_coul_corr().metric, metric_corr, bar_w,
                                                  bundle.metric_relative_threshold, plan);
      }
      for (std::size_t k = 0; k < bar_metric_corr.size(); ++k) bar_metric_corr[k] += dm[k];
    }
    if (hf) {
      if (metric_corr.effective_rank == n_aux && metric_corr.response_valid) {
        std::vector<double> bar_raw_fit(n_aux * obs_mo_sq, 0.0);
        apply_uhf_coulomb_metric_inverse(metric_corr, bar_fit.data(), obs_mo_sq, bar_raw_fit.data(),
                                         1.0, 0.0, plan);
        for (std::size_t k = 0; k < total_bar_raw.size(); ++k) {
          total_bar_raw[k] += bar_raw_fit[k];
        }
        std::vector<double> w_fit(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_raw_fit.data(), fit_obs_ref.data(),
                         w_fit.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_aux; ++a) {
          for (std::size_t b = 0; b < n_aux; ++b) {
            bar_metric_corr[a * n_aux + b] -= 0.5 * (w_fit[a * n_aux + b] + w_fit[b * n_aux + a]);
          }
        }
      } else {
        apply_uhf_coulomb_metric_inverse(metric_corr, bar_fit.data(), obs_mo_sq,
                                         total_bar_raw.data(), 1.0, 1.0, plan);
        std::vector<double> bar_j_inv(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_fit.data(), raw_obs_ref.data(),
                         bar_j_inv.data(), 1.0, 0.0, plan);
        const auto dm =
            uhf_coulomb_metric_inverse_pullback(bundle.df_coul_corr().metric, metric_corr,
                                                bar_j_inv, bundle.metric_relative_threshold, plan);
        for (std::size_t k = 0; k < bar_metric_corr.size(); ++k) bar_metric_corr[k] += dm[k];
      }
    }
    return total_bar_raw;
  };
  const auto bar_raw_obs_a = reduce_obs_corr_spin(
      cot.bar_b_mo_corr_alpha, cot.bar_fit_coul_obs_alpha, cot.bar_raw_coul_obs_alpha,
      bundle.raw_coul_obs_alpha, bundle.b_mo_corr_alpha, bundle.fit_coul_obs_alpha);
  const auto bar_raw_obs_b = reduce_obs_corr_spin(
      cot.bar_b_mo_corr_beta, cot.bar_fit_coul_obs_beta, cot.bar_raw_coul_obs_beta,
      bundle.raw_coul_obs_beta, bundle.b_mo_corr_beta, bundle.fit_coul_obs_beta);

  if (!cot.bar_metric_corr_extra.empty()) {
    if (cot.bar_metric_corr_extra.size() != n_aux * n_aux) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_metric_corr_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
      bar_metric_corr[k] += cot.bar_metric_corr_extra[k];
    }
  }

  auto accum_obs_3c_spin_tile =
      [&](const std::vector<double>& bar_raw_obs, const std::vector<double>& ao_3c,
          std::size_t row_begin, std::size_t row_count, const std::vector<double>& c_obs,
          std::vector<double>& bar_c_ri_out, std::vector<double>& bar_3c_ao_acc) {
        if (bar_raw_obs.empty()) return;
#if GENERATIVEQC_HAS_CUDA
        if (bundle.cuda_device_id >= 0) {
          pullback_obs_mo_three_center_cuda(bundle.cuda_device_id, bar_raw_obs.data(), ao_3c.data(),
                                            n_ri_ao, n_obs_ao, row_begin, row_count, c_obs,
                                            n_mo_obs, n_ri, bar_c_ri_out, bar_3c_ao_acc,
                                            bundle.device_memory_budget_bytes);
          return;
        }
#endif
        std::vector<double> ao_obs(n_obs_ao * n_obs_ao, 0.0);
        std::vector<double> ao_c(n_obs_ao * n_mo_obs, 0.0);
        std::vector<double> bar_sym(obs_mo_sq, 0.0);
        std::vector<double> bar_c_add(n_obs_ao * n_mo_obs, 0.0);
        std::vector<double> tmp_mo_ao(n_obs_ao * n_mo_obs, 0.0);
        std::vector<double> bar_ao_obs(n_obs_ao * n_obs_ao, 0.0);
        for (std::size_t la = 0; la < row_count; ++la) {
          const std::size_t a = row_begin + la;
          const double* bm = bar_raw_obs.data() + a * obs_mo_sq;
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
              ao_obs[mu * n_obs_ao + nu] = ao_3c[(mu * n_ri_ao + nu) * row_count + la];
            }
          }
          for (std::size_t p = 0; p < n_mo_obs; ++p) {
            for (std::size_t q = 0; q < n_mo_obs; ++q) {
              bar_sym[p * n_mo_obs + q] = bm[p * n_mo_obs + q] + bm[q * n_mo_obs + p];
            }
          }
          tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_obs_ao, ao_obs.data(), c_obs.data(),
                           ao_c.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, ao_c.data(), bar_sym.data(),
                           bar_c_add.data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            for (std::size_t p = 0; p < n_mo_obs; ++p) {
              bar_c_ri_out[mu * n_ri + p] += bar_c_add[mu * n_mo_obs + p];
            }
          }
          tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, c_obs.data(), bm,
                           tmp_mo_ao.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp_mo_ao.data(), c_obs.data(),
                           bar_ao_obs.data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
              bar_3c_ao_acc[(mu * n_ri_ao + nu) * row_count + la] += bar_ao_obs[mu * n_obs_ao + nu];
            }
          }
        }
      };

  const bool has_corr_3c = any_nonzero(bar_raw_coul_corr_a) || any_nonzero(bar_raw_coul_corr_b) ||
                           !bar_raw_obs_a.empty() || !bar_raw_obs_b.empty();
  if (any_nonzero(bar_metric_corr) || has_corr_3c) {
    if (!tile_corr) {
      std::vector<double> bar_3c_ao(n_ri_ao_sq * n_aux, 0.0);
      accum_occ_3c_spin_tile(bar_raw_coul_corr_a, bundle.df_coul_corr().three_center, 0, n_aux,
                             bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a, bar_c_ri_a,
                             bar_3c_ao);
      accum_occ_3c_spin_tile(bar_raw_coul_corr_b, bundle.df_coul_corr().three_center, 0, n_aux,
                             bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b, bar_c_ri_b,
                             bar_3c_ao);
      accum_obs_3c_spin_tile(bar_raw_obs_a, bundle.df_coul_corr().three_center, 0, n_aux,
                             bundle.uhf.mo_alpha, bar_c_ri_a, bar_3c_ao);
      accum_obs_3c_spin_tile(bar_raw_obs_b, bundle.df_coul_corr().three_center, 0, n_aux,
                             bundle.uhf.mo_beta, bar_c_ri_b, bar_3c_ao);
      const auto df_grad =
          contract_coul_df_deriv_uhf(bundle.cuda_device_id, bundle.ri_system, bundle.df_aux_system,
                                     bar_metric_corr, bar_3c_ao);
      for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += df_grad[coord];
    } else {
      if (any_nonzero(bar_metric_corr)) {
        const auto m_grad = contract_coul_df_deriv_uhf(bundle.cuda_device_id, proxy_obs,
                                                       bundle.df_aux_system, bar_metric_corr, {});
        for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += m_grad[coord];
      }
      if (has_corr_3c) {
        for (const auto& tile : bundle.corr_aux_tiles) {
          const auto sub_aux = make_aux_tile_system_uhf(bundle.df_aux_system, tile);
          const auto df_tile =
              build_coul_df_uhf(bundle.cuda_device_id, bundle.ri_system, sub_aux, false, true);
          std::vector<double> bar_3c_ao_tile(n_ri_ao_sq * tile.row_count, 0.0);
          accum_occ_3c_spin_tile(bar_raw_coul_corr_a, df_tile.three_center, tile.row_begin,
                                 tile.row_count, bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a,
                                 bar_c_ri_a, bar_3c_ao_tile);
          accum_occ_3c_spin_tile(bar_raw_coul_corr_b, df_tile.three_center, tile.row_begin,
                                 tile.row_count, bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b,
                                 bar_c_ri_b, bar_3c_ao_tile);
          accum_obs_3c_spin_tile(bar_raw_obs_a, df_tile.three_center, tile.row_begin,
                                 tile.row_count, bundle.uhf.mo_alpha, bar_c_ri_a, bar_3c_ao_tile);
          accum_obs_3c_spin_tile(bar_raw_obs_b, df_tile.three_center, tile.row_begin,
                                 tile.row_count, bundle.uhf.mo_beta, bar_c_ri_b, bar_3c_ao_tile);
          const auto t_grad = contract_coul_df_deriv_uhf(bundle.cuda_device_id, bundle.ri_system,
                                                         sub_aux, {}, bar_3c_ao_tile);
          for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += t_grad[coord];
        }
      }
    }
  }

  // 3d. F12 geminal operators (one at a time, summing alpha and beta AO 3c weights; tiled when
  // active).
  auto pullback_geminal = [&](integrals::GeminalProduct op, const std::vector<double>& bar_a,
                              const std::vector<double>& bar_b,
                              const std::vector<double>& bar_metric) {
    const bool has_3c = any_nonzero(bar_a) || any_nonzero(bar_b);
    const bool has_metric = any_nonzero(bar_metric);
    if (!has_3c && !has_metric) return;
    if (!tile_corr) {
      std::vector<double> bar_3c_ao;
      if (has_3c) {
        bar_3c_ao.assign(n_ri_ao_sq * n_aux, 0.0);
        auto df_val =
            build_f12_df_uhf(bundle.cuda_device_id, bundle.ri_system, bundle.df_aux_system, op,
                             bundle.slater, bundle.slater, false, true);
        accum_occ_3c_spin_tile(bar_a, df_val.three_center, 0, n_aux, bundle.c_occ_ri_alpha,
                               bundle.c_ri_alpha, n_occ_a, bar_c_ri_a, bar_3c_ao);
        accum_occ_3c_spin_tile(bar_b, df_val.three_center, 0, n_aux, bundle.c_occ_ri_beta,
                               bundle.c_ri_beta, n_occ_b, bar_c_ri_b, bar_3c_ao);
      }
      const auto df_grad = contract_f12_df_deriv_uhf(
          bundle.cuda_device_id, bundle.ri_system, bundle.df_aux_system, op, bundle.slater,
          bundle.slater,
          has_metric ? std::span<const double>(bar_metric) : std::span<const double>{},
          has_3c ? std::span<const double>(bar_3c_ao) : std::span<const double>{});
      for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += df_grad[coord];
      return;
    }
    if (has_metric) {
      const auto m_grad = contract_f12_df_deriv_uhf(
          bundle.cuda_device_id, proxy_obs, bundle.df_aux_system, op, bundle.slater, bundle.slater,
          std::span<const double>(bar_metric), std::span<const double>{});
      for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += m_grad[coord];
    }
    if (has_3c) {
      for (const auto& tile : bundle.corr_aux_tiles) {
        const auto sub_aux = make_aux_tile_system_uhf(bundle.df_aux_system, tile);
        const auto df_tile = build_f12_df_uhf(bundle.cuda_device_id, bundle.ri_system, sub_aux, op,
                                              bundle.slater, bundle.slater, false, true);
        std::vector<double> bar_3c_ao_tile(n_ri_ao_sq * tile.row_count, 0.0);
        accum_occ_3c_spin_tile(bar_a, df_tile.three_center, tile.row_begin, tile.row_count,
                               bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a, bar_c_ri_a,
                               bar_3c_ao_tile);
        accum_occ_3c_spin_tile(bar_b, df_tile.three_center, tile.row_begin, tile.row_count,
                               bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b, bar_c_ri_b,
                               bar_3c_ao_tile);
        const auto t_grad = contract_f12_df_deriv_uhf(
            bundle.cuda_device_id, bundle.ri_system, sub_aux, op, bundle.slater, bundle.slater,
            std::span<const double>{}, std::span<const double>(bar_3c_ao_tile));
        for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += t_grad[coord];
      }
    }
  };
  pullback_geminal(integrals::GeminalProduct::factor, cot.bar_raw_f12_alpha, cot.bar_raw_f12_beta,
                   cot.bar_metric_f12);
  pullback_geminal(integrals::GeminalProduct::product, cot.bar_raw_f12_sq_alpha,
                   cot.bar_raw_f12_sq_beta, cot.bar_metric_f12_sq);
  pullback_geminal(integrals::GeminalProduct::factor_over_distance, cot.bar_raw_f12_over_r_alpha,
                   cot.bar_raw_f12_over_r_beta, cot.bar_metric_f12_over_r);
  pullback_geminal(integrals::GeminalProduct::gradient_product, cot.bar_raw_comm_alpha,
                   cot.bar_raw_comm_beta, cot.bar_metric_comm);

  if (!cot.bar_c_ri_alpha_extra.empty()) {
    if (cot.bar_c_ri_alpha_extra.size() != n_ri_ao * n_ri) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_ri_alpha_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_ri_ao * n_ri; ++k) bar_c_ri_a[k] += cot.bar_c_ri_alpha_extra[k];
  }
  if (!cot.bar_c_ri_beta_extra.empty()) {
    if (cot.bar_c_ri_beta_extra.size() != n_ri_ao * n_ri) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_ri_beta_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_ri_ao * n_ri; ++k) bar_c_ri_b[k] += cot.bar_c_ri_beta_extra[k];
  }
  if (!cot.bar_s_ri_ao_extra.empty()) {
    if (cot.bar_s_ri_ao_extra.size() != n_ri_ao_sq) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_s_ri_ao_extra has unexpected size");
    }
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) acc += cot.bar_s_ri_ao_extra[k] * ds[k];
      grad[coord] += acc;
    }
  }

  // Step 4: Shared CABS+ frame pullback (combining CABS column cotangents from alpha and beta).
  std::vector<double> bar_c_obs_a(n_obs_ao * n_mo_obs, 0.0);
  std::vector<double> bar_c_obs_a_lo(bundle.ill_cond_c_ri ? (n_obs_ao * n_mo_obs) : 0, 0.0);
  std::vector<double> bar_c_obs_b(n_obs_ao * n_mo_obs, 0.0);
  std::vector<double> bar_c_obs_b_lo(bundle.ill_cond_c_ri ? (n_obs_ao * n_mo_obs) : 0, 0.0);
  std::vector<double> bar_c_top(n_obs_ao * n_cabs, 0.0);
  std::vector<double> bar_c_top_lo(bundle.ill_cond_c_ri ? (n_obs_ao * n_cabs) : 0, 0.0);
  std::vector<double> bar_v(n_cabs_ao * n_cabs, 0.0);
  std::vector<double> bar_v_lo(bundle.ill_cond_c_ri ? (n_cabs_ao * n_cabs) : 0, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      bar_c_obs_a[mu * n_mo_obs + p] = bar_c_ri_a[mu * n_ri + p];
      bar_c_obs_b[mu * n_mo_obs + p] = bar_c_ri_b[mu * n_ri + p];
      if (bundle.ill_cond_c_ri) {
        bar_c_obs_a_lo[mu * n_mo_obs + p] = bar_c_ri_a_lo[mu * n_ri + p];
        bar_c_obs_b_lo[mu * n_mo_obs + p] = bar_c_ri_b_lo[mu * n_ri + p];
      }
    }
    for (std::size_t c = 0; c < n_cabs; ++c) {
      const std::size_t idx = mu * n_ri + (n_mo_obs + c);
      if (bundle.ill_cond_c_ri) {
        const UhfDd sum = uhf_dd_add({bar_c_ri_a[idx], bar_c_ri_a_lo[idx]},
                                     {bar_c_ri_b[idx], bar_c_ri_b_lo[idx]});
        bar_c_top[mu * n_cabs + c] = sum.hi;
        bar_c_top_lo[mu * n_cabs + c] = sum.lo;
      } else {
        bar_c_top[mu * n_cabs + c] = bar_c_ri_a[idx] + bar_c_ri_b[idx];
      }
    }
  }
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t c = 0; c < n_cabs; ++c) {
      const std::size_t idx = (n_obs_ao + mu) * n_ri + (n_mo_obs + c);
      if (bundle.ill_cond_c_ri) {
        const UhfDd sum = uhf_dd_add({bar_c_ri_a[idx], bar_c_ri_a_lo[idx]},
                                     {bar_c_ri_b[idx], bar_c_ri_b_lo[idx]});
        bar_v[mu * n_cabs + c] = sum.hi;
        bar_v_lo[mu * n_cabs + c] = sum.lo;
      } else {
        bar_v[mu * n_cabs + c] = bar_c_ri_a[idx] + bar_c_ri_b[idx];
      }
    }
  }

  // Pull back C_cabs_top = -C_alpha * (M * V), M = C_alpha^T S_ox, S_perp = S_xx - M^T M.
  if (bundle.accurate_cabs) {
    const auto gemm = [&](auto... args) { uhf_dd_gemm_hilo(bundle.cuda_device_id, args...); };
    detail::accumulate_cabs_frame_gradient(*bundle.accurate_cabs, bundle.ri_one_e.overlap,
                                           bundle.ri_one_e.overlap_derivative, n_obs_ao, n_cabs_ao,
                                           bar_c_top, bar_c_top_lo, bar_v, bar_v_lo, grad, plan,
                                           gemm, nullptr, objective);
  } else if (n_cabs > 0) {
    std::vector<int> kept_slot(n_cabs_ao, -1);
    for (std::size_t col = 0; col < n_cabs; ++col) {
      kept_slot[bundle.kept_cabs[col]] = static_cast<int>(col);
    }
    std::vector<double> bar_s_ox(n_obs_ao * n_cabs_ao, 0.0);
    std::vector<double> bar_s_perp(n_cabs_ao * n_cabs_ao, 0.0);

    if (bundle.ill_cond_c_ri) {
      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, true, n_obs_ao, n_mo_obs, n_cabs, -1.0,
                       bar_c_top.data(), bar_c_top_lo.data(), n_cabs, bundle.mv.data(), nullptr,
                       n_cabs, 1.0, bar_c_obs_a.data(), bar_c_obs_a_lo.data(), n_mo_obs);
      std::vector<double> bar_mv_hi(n_mo_obs * n_cabs, 0.0), bar_mv_lo(n_mo_obs * n_cabs, 0.0);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, true, false, n_mo_obs, n_cabs, n_obs_ao, -1.0,
                       bundle.uhf.mo_alpha.data(), nullptr, n_mo_obs, bar_c_top.data(),
                       bar_c_top_lo.data(), n_cabs, 0.0, bar_mv_hi.data(), bar_mv_lo.data(),
                       n_cabs);
      std::vector<double> bar_m_hi(n_mo_obs * n_cabs_ao, 0.0), bar_m_lo(n_mo_obs * n_cabs_ao, 0.0);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, true, n_mo_obs, n_cabs_ao, n_cabs, 1.0,
                       bar_mv_hi.data(), bar_mv_lo.data(), n_cabs, bundle.v_cabs.data(), nullptr,
                       n_cabs, 0.0, bar_m_hi.data(), bar_m_lo.data(), n_cabs_ao);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, true, false, n_cabs_ao, n_cabs, n_mo_obs, 1.0,
                       bundle.m_proj.data(), nullptr, n_cabs_ao, bar_mv_hi.data(), bar_mv_lo.data(),
                       n_cabs, 1.0, bar_v.data(), bar_v_lo.data(), n_cabs);
      std::vector<double> g_hi(n_cabs_ao * n_cabs, 0.0), g_lo(n_cabs_ao * n_cabs, 0.0);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, true, false, n_cabs_ao, n_cabs, n_cabs_ao, 1.0,
                       bundle.cabs_eig.vectors.data(), nullptr, n_cabs_ao, bar_v.data(),
                       bar_v_lo.data(), n_cabs, 0.0, g_hi.data(), g_lo.data(), n_cabs);

      std::vector<double> bsp_eig_hi(n_cabs_ao * n_cabs_ao, 0.0);
      std::vector<double> bsp_eig_lo(n_cabs_ao * n_cabs_ao, 0.0);
      for (std::size_t p = 0; p < n_cabs_ao; ++p) {
        const int sp_idx = kept_slot[p];
        const double lp = bundle.cabs_eig.values[p];
        const UhfDd lp_dd{lp, 0.0};
        const UhfDd sqp_dd = (sp_idx >= 0) ? uhf_dd_sqrt(lp_dd) : UhfDd{};
        if (sp_idx >= 0) {
          const std::size_t idx = p * n_cabs + static_cast<std::size_t>(sp_idx);
          const UhfDd g_pp{g_hi[idx], g_lo[idx]};
          const UhfDd val = uhf_dd_div({-0.5 * g_pp.hi, -0.5 * g_pp.lo}, uhf_dd_mul(lp_dd, sqp_dd));
          bsp_eig_hi[p * n_cabs_ao + p] = val.hi;
          bsp_eig_lo[p * n_cabs_ao + p] = val.lo;
        }
        for (std::size_t q = p + 1; q < n_cabs_ao; ++q) {
          const int sq_idx = kept_slot[q];
          const double lq = bundle.cabs_eig.values[q];
          const UhfDd lq_dd{lq, 0.0};
          UhfDd coeff{};
          if (sp_idx >= 0 && sq_idx >= 0) {
            const UhfDd sqq_dd = uhf_dd_sqrt(lq_dd);
            const std::size_t ipq = p * n_cabs + static_cast<std::size_t>(sq_idx);
            const std::size_t iqp = q * n_cabs + static_cast<std::size_t>(sp_idx);
            const UhfDd m_pq = uhf_dd_div({g_hi[ipq], g_lo[ipq]}, sqp_dd);
            const UhfDd m_qp = uhf_dd_div({g_hi[iqp], g_lo[iqp]}, sqq_dd);
            const UhfDd m_sum = uhf_dd_add(m_pq, m_qp);
            const UhfDd m_dif = uhf_dd_sub(m_pq, m_qp);
            const UhfDd m_sym{0.5 * m_sum.hi, 0.5 * m_sum.lo};
            const UhfDd m_anti{0.5 * m_dif.hi, 0.5 * m_dif.lo};
            const UhfDd denom_sq = uhf_dd_mul(sqp_dd, sqq_dd);
            coeff = uhf_dd_div({-m_sym.hi, -m_sym.lo}, denom_sq);
            if (detail::needs_cabs_vector_rotation(objective, lp, lq, m_pq.hi, m_qp.hi,
                                                   m_dif.hi + m_dif.lo)) {
              const UhfDd anti_term = uhf_dd_div(uhf_dd_mul(m_anti, uhf_dd_add(lp_dd, lq_dd)),
                                                 uhf_dd_mul(denom_sq, uhf_dd_sub(lq_dd, lp_dd)));
              coeff = uhf_dd_add(coeff, anti_term);
            }
          } else if (sq_idx >= 0) {
            const UhfDd sqq_dd = uhf_dd_sqrt(lq_dd);
            const std::size_t ipq = p * n_cabs + static_cast<std::size_t>(sq_idx);
            coeff =
                uhf_dd_div(uhf_dd_div({g_hi[ipq], g_lo[ipq]}, sqq_dd), uhf_dd_sub(lq_dd, lp_dd));
          } else if (sp_idx >= 0) {
            const std::size_t iqp = q * n_cabs + static_cast<std::size_t>(sp_idx);
            coeff =
                uhf_dd_div(uhf_dd_div({g_hi[iqp], g_lo[iqp]}, sqp_dd), uhf_dd_sub(lp_dd, lq_dd));
          }
          bsp_eig_hi[p * n_cabs_ao + q] = 0.5 * coeff.hi;
          bsp_eig_lo[p * n_cabs_ao + q] = 0.5 * coeff.lo;
          bsp_eig_hi[q * n_cabs_ao + p] = 0.5 * coeff.hi;
          bsp_eig_lo[q * n_cabs_ao + p] = 0.5 * coeff.lo;
        }
      }
      std::vector<double> tmp_s_hi(n_cabs_ao * n_cabs_ao, 0.0);
      std::vector<double> tmp_s_lo(n_cabs_ao * n_cabs_ao, 0.0);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, false, n_cabs_ao, n_cabs_ao, n_cabs_ao, 1.0,
                       bundle.cabs_eig.vectors.data(), nullptr, n_cabs_ao, bsp_eig_hi.data(),
                       bsp_eig_lo.data(), n_cabs_ao, 0.0, tmp_s_hi.data(), tmp_s_lo.data(),
                       n_cabs_ao);
      std::vector<double> bar_s_perp_lo(n_cabs_ao * n_cabs_ao, 0.0);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, true, n_cabs_ao, n_cabs_ao, n_cabs_ao, 1.0,
                       tmp_s_hi.data(), tmp_s_lo.data(), n_cabs_ao, bundle.cabs_eig.vectors.data(),
                       nullptr, n_cabs_ao, 0.0, bar_s_perp.data(), bar_s_perp_lo.data(), n_cabs_ao);

      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, false, n_mo_obs, n_cabs_ao, n_cabs_ao, -2.0,
                       bundle.m_proj.data(), nullptr, n_cabs_ao, bar_s_perp.data(),
                       bar_s_perp_lo.data(), n_cabs_ao, 1.0, bar_m_hi.data(), bar_m_lo.data(),
                       n_cabs_ao);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, false, n_obs_ao, n_cabs_ao, n_mo_obs, 1.0,
                       bundle.uhf.mo_alpha.data(), nullptr, n_mo_obs, bar_m_hi.data(),
                       bar_m_lo.data(), n_cabs_ao, 0.0, bar_s_ox.data(), nullptr, n_cabs_ao);
      uhf_dd_gemm_hilo(bundle.cuda_device_id, false, true, n_obs_ao, n_mo_obs, n_cabs_ao, 1.0,
                       bundle.s_ox.data(), nullptr, n_cabs_ao, bar_m_hi.data(), bar_m_lo.data(),
                       n_cabs_ao, 1.0, bar_c_obs_a.data(), bar_c_obs_a_lo.data(), n_mo_obs);
      for (std::size_t k = 0; k < bar_s_perp.size(); ++k) bar_s_perp[k] += bar_s_perp_lo[k];
    } else {
      tensor::cpu_gemm('N', 'T', n_obs_ao, n_mo_obs, n_cabs, bar_c_top.data(), bundle.mv.data(),
                       bar_c_obs_a.data(), -1.0, 1.0, plan);
      std::vector<double> bar_mv(n_mo_obs * n_cabs, 0.0);
      tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs, n_obs_ao, bundle.uhf.mo_alpha.data(),
                       bar_c_top.data(), bar_mv.data(), -1.0, 0.0, plan);
      std::vector<double> bar_m(n_mo_obs * n_cabs_ao, 0.0);
      tensor::cpu_gemm('N', 'T', n_mo_obs, n_cabs_ao, n_cabs, bar_mv.data(), bundle.v_cabs.data(),
                       bar_m.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs, n_mo_obs, bundle.m_proj.data(), bar_mv.data(),
                       bar_v.data(), 1.0, 1.0, plan);

      std::vector<double> g_cabs(n_cabs_ao * n_cabs, 0.0);
      tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs, n_cabs_ao, bundle.cabs_eig.vectors.data(),
                       bar_v.data(), g_cabs.data(), 1.0, 0.0, plan);
      std::vector<double> bar_s_perp_eig(n_cabs_ao * n_cabs_ao, 0.0);
      for (std::size_t p = 0; p < n_cabs_ao; ++p) {
        const int sp_idx = kept_slot[p];
        const double lp = bundle.cabs_eig.values[p];
        if (sp_idx >= 0) {
          const double sqp = std::sqrt(lp);
          bar_s_perp_eig[p * n_cabs_ao + p] =
              -0.5 * g_cabs[p * n_cabs + static_cast<std::size_t>(sp_idx)] / (lp * sqp);
        }
        for (std::size_t q = p + 1; q < n_cabs_ao; ++q) {
          const int sq_idx = kept_slot[q];
          const double lq = bundle.cabs_eig.values[q];
          double coeff = 0.0;
          if (sp_idx >= 0 && sq_idx >= 0) {
            const double sqp = std::sqrt(lp);
            const double sqq = std::sqrt(lq);
            const double m_pq = g_cabs[p * n_cabs + static_cast<std::size_t>(sq_idx)] / sqp;
            const double m_qp = g_cabs[q * n_cabs + static_cast<std::size_t>(sp_idx)] / sqq;
            const double m_sym = 0.5 * (m_pq + m_qp);
            const double m_anti = 0.5 * (m_pq - m_qp);
            coeff = -m_sym / (sqp * sqq);
            if (detail::needs_cabs_vector_rotation(objective, lp, lq, m_pq, m_qp, m_pq - m_qp)) {
              coeff += m_anti * (lp + lq) / (sqp * sqq * (lq - lp));
            }
          } else if (sq_idx >= 0) {
            coeff =
                (g_cabs[p * n_cabs + static_cast<std::size_t>(sq_idx)] / std::sqrt(lq)) / (lq - lp);
          } else if (sp_idx >= 0) {
            coeff =
                (g_cabs[q * n_cabs + static_cast<std::size_t>(sp_idx)] / std::sqrt(lp)) / (lp - lq);
          }
          bar_s_perp_eig[p * n_cabs_ao + q] = 0.5 * coeff;
          bar_s_perp_eig[q * n_cabs_ao + p] = 0.5 * coeff;
        }
      }
      std::vector<double> tmp_s(n_cabs_ao * n_cabs_ao, 0.0);
      tensor::cpu_gemm('N', 'N', n_cabs_ao, n_cabs_ao, n_cabs_ao, bundle.cabs_eig.vectors.data(),
                       bar_s_perp_eig.data(), tmp_s.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_cabs_ao, n_cabs_ao, n_cabs_ao, tmp_s.data(),
                       bundle.cabs_eig.vectors.data(), bar_s_perp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo_obs, n_cabs_ao, n_cabs_ao, bundle.m_proj.data(),
                       bar_s_perp.data(), bar_m.data(), -2.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs_ao, n_mo_obs, bundle.uhf.mo_alpha.data(),
                       bar_m.data(), bar_s_ox.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_obs_ao, n_mo_obs, n_cabs_ao, bundle.s_ox.data(), bar_m.data(),
                       bar_c_obs_a.data(), 1.0, 1.0, plan);
    }

    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double hi = 0.0, lo = 0.0;
      auto dd_acc = [&](double x, double y) noexcept {
        const double p1 = x * y;
        const double e1 = std::fma(x, y, -p1);
        const double s = hi + p1;
        const double v = s - hi;
        const double se = (hi - (s - v)) + (p1 - v);
        const double t = lo + e1 + se;
        hi = s + t;
        lo = t - (hi - s);
      };
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
          dd_acc(bar_s_ox[mu * n_cabs_ao + nu], ds[mu * n_ri_ao + (n_obs_ao + nu)]);
        }
      }
      for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
          dd_acc(bar_s_perp[mu * n_cabs_ao + nu], ds[(n_obs_ao + mu) * n_ri_ao + (n_obs_ao + nu)]);
        }
      }
      grad[coord] += hi + lo;
    }
  }

  if (!cot.bar_c_obs_alpha_extra.empty()) {
    if (cot.bar_c_obs_alpha_extra.size() != n_obs_ao * n_mo_obs) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_obs_alpha_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_obs_ao * n_mo_obs; ++k) {
      bar_c_obs_a[k] += cot.bar_c_obs_alpha_extra[k];
    }
  }
  if (!cot.bar_c_obs_beta_extra.empty()) {
    if (cot.bar_c_obs_beta_extra.size() != n_obs_ao * n_mo_obs) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_obs_beta_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_obs_ao * n_mo_obs; ++k) {
      bar_c_obs_b[k] += cot.bar_c_obs_beta_extra[k];
    }
  }

  // Step 5: Exact coupled DF-UHF canonical orbital & CPHF Z-vector pullback.
  std::vector<double> la(n_mo_obs * n_mo_obs, 0.0);
  std::vector<double> lb(n_mo_obs * n_mo_obs, 0.0);
  if (bundle.ill_cond_c_ri) {
    uhf_dd_gemm_hilo(bundle.cuda_device_id, true, false, n_mo_obs, n_mo_obs, n_obs_ao, 1.0,
                     bundle.uhf.mo_alpha.data(), nullptr, n_mo_obs, bar_c_obs_a.data(),
                     bar_c_obs_a_lo.data(), n_mo_obs, 0.0, la.data(), nullptr, n_mo_obs);
    uhf_dd_gemm_hilo(bundle.cuda_device_id, true, false, n_mo_obs, n_mo_obs, n_obs_ao, 1.0,
                     bundle.uhf.mo_beta.data(), nullptr, n_mo_obs, bar_c_obs_b.data(),
                     bar_c_obs_b_lo.data(), n_mo_obs, 0.0, lb.data(), nullptr, n_mo_obs);
  } else {
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_mo_obs, n_obs_ao, bundle.uhf.mo_alpha.data(),
                     bar_c_obs_a.data(), la.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_mo_obs, n_obs_ao, bundle.uhf.mo_beta.data(),
                     bar_c_obs_b.data(), lb.data(), 1.0, 0.0, plan);
  }

  auto pa_mo = detail::canonical_rotation_density(la, bundle.uhf.eps_alpha, n_mo_obs, n_occ_a);
  auto pb_mo = detail::canonical_rotation_density(lb, bundle.uhf.eps_beta, n_mo_obs, n_occ_b);

  const auto [ga_rot, gb_rot] = apply_uhf_fock_response_mo(bundle.uhf, pa_mo, pb_mo, plan);
  const std::size_t ov_a = n_vir_a * n_occ_a;
  const std::size_t ov_b = n_vir_b * n_occ_b;
  const std::size_t ov_tot = ov_a + ov_b;
  std::vector<double> rhs_vo(ov_tot, 0.0);
  std::vector<double> diag_precond(ov_tot, 0.0);
  for (std::size_t a = 0; a < n_vir_a; ++a) {
    const std::size_t pa = n_occ_a + a;
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      rhs_vo[a * n_occ_a + i] =
          (la[pa * n_mo_obs + i] - la[i * n_mo_obs + pa]) + 2.0 * ga_rot[pa * n_mo_obs + i];
      const double gap = bundle.uhf.eps_alpha[pa] - bundle.uhf.eps_alpha[i];
      diag_precond[a * n_occ_a + i] = std::max(std::abs(gap), 1.0e-2);
    }
  }
  for (std::size_t a = 0; a < n_vir_b; ++a) {
    const std::size_t pa = n_occ_b + a;
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      rhs_vo[ov_a + a * n_occ_b + i] =
          (lb[pa * n_mo_obs + i] - lb[i * n_mo_obs + pa]) + 2.0 * gb_rot[pa * n_mo_obs + i];
      const double gap = bundle.uhf.eps_beta[pa] - bundle.uhf.eps_beta[i];
      diag_precond[ov_a + a * n_occ_b + i] = std::max(std::abs(gap), 1.0e-2);
    }
  }

  // Solve coupled UHF CPHF A_UHF Z = rhs_vo using preconditioned GMRES (handles both SPD and
  // small-gap / near-instability UHF orbital Hessians reliably).
  std::vector<double> z_vo(ov_tot, 0.0);
  if (ov_tot > 0 && any_nonzero(rhs_vo)) {
#if GENERATIVEQC_HAS_CUDA
    std::unique_ptr<UhfOrbitalHessianCuda> gpu_cphf;
    if (bundle.cuda_device_id >= 0 && bundle.uhf.naux > 0) {
      gpu_cphf = std::make_unique<UhfOrbitalHessianCuda>(
          bundle.cuda_device_id, bundle.uhf.b_mo_alpha, bundle.uhf.b_mo_beta, bundle.uhf.eps_alpha,
          bundle.uhf.eps_beta, bundle.uhf.naux, n_mo_obs, n_occ_a, n_occ_b);
    }
    std::vector<double> x_ov_buf(ov_tot, 0.0), y_ov_buf(ov_tot, 0.0);
#endif
    const UhfVoFockResponseWorkspace vo_ws(bundle.uhf, n_occ_a, n_occ_b);
    const response::LinearResponseProblem cphf_problem(
        ov_tot, [&](std::span<const double> x, std::span<double> y) {
#if GENERATIVEQC_HAS_CUDA
          if (gpu_cphf) {
            for (std::size_t a = 0; a < n_vir_a; ++a)
              for (std::size_t i = 0; i < n_occ_a; ++i)
                x_ov_buf[i * n_vir_a + a] = x[a * n_occ_a + i];
            for (std::size_t a = 0; a < n_vir_b; ++a)
              for (std::size_t i = 0; i < n_occ_b; ++i)
                x_ov_buf[ov_a + i * n_vir_b + a] = x[ov_a + a * n_occ_b + i];
            gpu_cphf->apply(x_ov_buf, y_ov_buf);
            for (std::size_t a = 0; a < n_vir_a; ++a)
              for (std::size_t i = 0; i < n_occ_a; ++i)
                y[a * n_occ_a + i] = y_ov_buf[i * n_vir_a + a];
            for (std::size_t a = 0; a < n_vir_b; ++a)
              for (std::size_t i = 0; i < n_occ_b; ++i)
                y[ov_a + a * n_occ_b + i] = y_ov_buf[ov_a + i * n_vir_b + a];
            return;
          }
#endif
          vo_ws.apply(x, y, bundle.uhf, plan);
        });
    const auto cphf_res = [&]() {
      F12ProfileScope prof_cphf("cphf", bundle.cuda_device_id >= 0);
      return detail::solve_symmetric_cphf_host(cphf_problem, diag_precond, rhs_vo, 0, true);
    }();
    if (!cphf_res.converged) {
      throw std::runtime_error(std::string("open-shell DF-UHF CPHF failed to converge: ") +
                               response::gmres_status_name(cphf_res.gmres_status));
    }
    z_vo.assign(cphf_res.solution.begin(), cphf_res.solution.end());
  }

  for (std::size_t a = 0; a < n_vir_a; ++a) {
    const std::size_t pa = n_occ_a + a;
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      const double v = -0.5 * z_vo[a * n_occ_a + i];
      pa_mo[pa * n_mo_obs + i] = v;
      pa_mo[i * n_mo_obs + pa] = v;
    }
  }
  for (std::size_t a = 0; a < n_vir_b; ++a) {
    const std::size_t pa = n_occ_b + a;
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      const double v = -0.5 * z_vo[ov_a + a * n_occ_b + i];
      pb_mo[pa * n_mo_obs + i] = v;
      pb_mo[i * n_mo_obs + pa] = v;
    }
  }

  const auto [ga_tot, gb_tot] = apply_uhf_fock_response_mo(bundle.uhf, pa_mo, pb_mo, plan);
  auto build_bar_s_mo = [&](const std::vector<double>& lmat, const std::vector<double>& eps,
                            const std::vector<double>& pmat, const std::vector<double>& gmat,
                            std::size_t n_occ_s) {
    std::vector<double> bar_s(n_mo_obs * n_mo_obs, 0.0);
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      for (std::size_t q = 0; q < n_mo_obs; ++q) {
        double val = -0.25 * (lmat[p * n_mo_obs + q] + lmat[q * n_mo_obs + p]) -
                     0.5 * (eps[p] + eps[q]) * pmat[p * n_mo_obs + q];
        if (p < n_occ_s && q < n_occ_s) {
          val -= gmat[p * n_mo_obs + q];
        } else if ((p < n_occ_s && q >= n_occ_s) || (p >= n_occ_s && q < n_occ_s)) {
          val -= 0.5 * gmat[p * n_mo_obs + q];
        }
        bar_s[p * n_mo_obs + q] = val;
      }
    }
    return bar_s;
  };
  const auto bar_s_a_mo = build_bar_s_mo(la, bundle.uhf.eps_alpha, pa_mo, ga_tot, n_occ_a);
  const auto bar_s_b_mo = build_bar_s_mo(lb, bundle.uhf.eps_beta, pb_mo, gb_tot, n_occ_b);

  auto mo_to_ao = [&](const std::vector<double>& c, const std::vector<double>& m_mo) {
    std::vector<double> tmp(n_obs_ao * n_mo_obs, 0.0);
    std::vector<double> out(n_obs_ao * n_obs_ao, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, c.data(), m_mo.data(), tmp.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp.data(), c.data(), out.data(), 1.0,
                     0.0, plan);
    return out;
  };
  const auto pa_ao = mo_to_ao(bundle.uhf.mo_alpha, pa_mo);
  const auto pb_ao = mo_to_ao(bundle.uhf.mo_beta, pb_mo);
  const auto bar_s_a_ao = mo_to_ao(bundle.uhf.mo_alpha, bar_s_a_mo);
  const auto bar_s_b_ao = mo_to_ao(bundle.uhf.mo_beta, bar_s_b_mo);

  const std::size_t n_obs_ao_sq = n_obs_ao * n_obs_ao;
  const bool has_bar_s_obs_extra = !cot.bar_s_obs_ao_extra.empty();
  if (has_bar_s_obs_extra && cot.bar_s_obs_ao_extra.size() != n_obs_ao_sq) {
    throw std::invalid_argument(
        "MolecularF12UhfRiCotangents::bar_s_obs_ao_extra has unexpected size");
  }
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    const double* ds = bundle.uhf.one_e.overlap_derivative.data() + coord * n_obs_ao_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < n_obs_ao_sq; ++k) {
      const double extra = has_bar_s_obs_extra ? cot.bar_s_obs_ao_extra[k] : 0.0;
      acc += (bar_s_a_ao[k] + bar_s_b_ao[k] + extra) * ds[k];
    }
    grad[coord] += acc;
  }
  accumulate_uhf_skeleton_fock_gradient(bundle.uhf, bundle.obs_system, bundle.jk_aux_system, pa_ao,
                                        pb_ao, plan, grad, bundle.cuda_device_id);

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) forces[coord] = -grad[coord];
  return forces;
}

}  // namespace

MolecularUhfF12ForceSession::MolecularUhfF12ForceSession(
    std::shared_ptr<detail::FullMolecularUhfF12Bundle> impl)
    : impl_(std::move(impl)) {}

MolecularUhfF12ForceSession MolecularUhfF12ForceSession::prepare(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, bool with_derivatives,
    const MolecularDfMp2F12Options& options, int cuda_device_id, bool build_obs_corr_df) {
  auto bundle = std::make_shared<detail::FullMolecularUhfF12Bundle>(
      build_full_molecular_uhf_f12_bundle(obs_system, cabs_system, df_aux_system, with_derivatives,
                                          options, build_obs_corr_df, cuda_device_id));
  return MolecularUhfF12ForceSession(std::move(bundle));
}

const PreparedMolecularUhfF12State& MolecularUhfF12ForceSession::state() const {
  return impl_->state;
}
std::size_t MolecularUhfF12ForceSession::ncoord() const noexcept { return impl_->ncoord; }
std::size_t MolecularUhfF12ForceSession::n_ri_ao() const noexcept { return impl_->n_ri_ao; }
std::size_t MolecularUhfF12ForceSession::n_cabs_ao() const noexcept { return impl_->n_cabs_ao; }
const std::vector<double>& MolecularUhfF12ForceSession::c_ri_alpha() const {
  return impl_->c_ri_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::c_ri_beta() const {
  return impl_->c_ri_beta;
}
const std::vector<double>& MolecularUhfF12ForceSession::s_ri() const {
  return impl_->ri_one_e.overlap;
}
const std::vector<double>& MolecularUhfF12ForceSession::corr_coulomb_metric() const {
  return impl_->df_coul_corr().metric;
}
const std::vector<double>& MolecularUhfF12ForceSession::corr_coulomb_metric_whitener() const {
  return impl_->coul_metric_corr().inverse_square_root;
}
std::size_t MolecularUhfF12ForceSession::corr_coulomb_metric_rank() const noexcept {
  return impl_->coul_metric_corr().effective_rank;
}
const std::vector<double>& MolecularUhfF12ForceSession::raw_coul_obs_alpha() const {
  return impl_->raw_coul_obs_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::b_mo_corr_alpha() const {
  return impl_->b_mo_corr_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::fit_coul_obs_alpha() const {
  return impl_->fit_coul_obs_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::raw_coul_obs_beta() const {
  return impl_->raw_coul_obs_beta;
}
const std::vector<double>& MolecularUhfF12ForceSession::b_mo_corr_beta() const {
  return impl_->b_mo_corr_beta;
}
const std::vector<double>& MolecularUhfF12ForceSession::fit_coul_obs_beta() const {
  return impl_->fit_coul_obs_beta;
}
std::vector<double> MolecularUhfF12ForceSession::hf_forces() const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularUhfF12ForceSession::hf_forces requires prepare(..., with_derivatives=true)");
  }
  return compute_df_uhf_forces(impl_->uhf, impl_->obs_system, impl_->jk_aux_system,
                               impl_->linalg_plan, impl_->cuda_device_id);
}
std::vector<double> MolecularUhfF12ForceSession::pullback_forces(
    const MolecularF12UhfRiCotangents& cot, std::size_t& work_acc) const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularUhfF12ForceSession::pullback_forces requires prepare(..., "
        "with_derivatives=true)");
  }
  return pullback_uhf_ri_cotangents_to_forces(*impl_, cot, impl_->linalg_plan, work_acc,
                                              detail::CabsObjective::individual_vectors);
}
std::vector<double> MolecularUhfF12ForceSession::pullback_subspace_forces(
    const MolecularF12UhfRiCotangents& cot, std::size_t& work_acc) const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularUhfF12ForceSession::pullback_subspace_forces requires prepare(..., "
        "with_derivatives=true)");
  }
  return pullback_uhf_ri_cotangents_to_forces(*impl_, cot, impl_->linalg_plan, work_acc);
}

namespace detail {

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfMp2F12Options& options) {
  const auto bundle = build_full_molecular_uhf_f12_bundle(obs_system, cabs_system, df_aux_system,
                                                          options.compute_forces, options, false);
  const auto& st = bundle.state;
  const std::size_t na = st.n_occ_alpha;
  const std::size_t nb = st.n_occ_beta;
  const std::size_t va = st.n_vir_alpha;
  const std::size_t vb = st.n_vir_beta;
  const std::size_t n_mo_obs = st.n_mo_obs;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_aux = st.n_aux;

  const bool use_compensated = st.used_inverse_cholesky_whitening;
  ScopedUhfLinalgPlan scoped_plan(options.linalg_plan, use_compensated);
  std::size_t total_work = 0;

  // 1. Separate alpha and beta CABS singles (each is 0.5x the spin-adapted restricted functional).
  double cabs_energy = 0.0;
  double cabs_max_res = 0.0;
  std::optional<MolecularF12UhfRiCotangents> cabs_cot_opt;
  if (options.compute_forces) {
    cabs_cot_opt.emplace(na, nb, n_ri, n_aux);
  }
  if (na > 0) {
    const auto ca = solve_cabs_singles_cpu(na, n_ri, st.fock_ri_alpha, options.compute_forces,
                                           options.linalg_plan);
    cabs_energy += 0.5 * ca.energy;
    total_work += ca.contraction_work;
    for (double r : ca.residual) (void)core::update_finite_max_abs(cabs_max_res, r);
    if (options.compute_forces) {
      for (std::size_t k = 0; k < ca.bar_fock.size(); ++k) {
        cabs_cot_opt->bar_fock_alpha[k] += 0.5 * ca.bar_fock[k];
      }
    }
  }
  if (nb > 0) {
    const auto cb = solve_cabs_singles_cpu(nb, n_ri, st.fock_ri_beta, options.compute_forces,
                                           options.linalg_plan);
    cabs_energy += 0.5 * cb.energy;
    total_work += cb.contraction_work;
    for (double r : cb.residual) (void)core::update_finite_max_abs(cabs_max_res, r);
    if (options.compute_forces) {
      for (std::size_t k = 0; k < cb.bar_fock.size(); ++k) {
        cabs_cot_opt->bar_fock_beta[k] += 0.5 * cb.bar_fock[k];
      }
    }
  }

  // 2. Spin-resolved MP2-F12/3C(FIX) via build-time AOT same-spin and opposite-spin kernels.
  namespace ss_aot = generativeqc::f12::same_spin_generated;
  namespace os_aot = generativeqc::f12::opp_spin_generated;

  std::optional<MolecularF12UhfRiCotangents> mp2_cot_opt;
  std::optional<MolecularF12UhfRiCotangents> f12_cot_opt;
  if (options.compute_forces) {
    mp2_cot_opt.emplace(na, nb, n_ri, n_aux);
    f12_cot_opt.emplace(na, nb, n_ri, n_aux);
  }

  auto add_occ_slice = [&](std::vector<double>& dst_all, std::size_t n_occ_s, std::size_t idx,
                           const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst = dst_all.data() + (a * n_occ_s + idx) * n_ri;
      const double* s = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) dst[p] += s[p];
    }
  };
  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
  };

  double mp2_energy = 0.0;
  double f12_energy = 0.0;
  const double one = 1.0;
  const double zero = 0.0;

  // Resolve active occupied indices per spin channel; frozen core orbitals stay in HF,
  // extended Fock, CABS singles, and the strong-orthogonality projector Q_12 (#3588).
  const auto& frozen_b = options.frozen_occupied_indices_beta.empty()
                             ? options.frozen_occupied_indices
                             : options.frozen_occupied_indices_beta;
  const auto occ_space_a = resolve_molecular_occupied_space_cpu(
      obs_system, st.obs_overlap, st.mo_coefficients_obs_alpha, st.orbital_energies_obs_alpha, na,
      options.n_frozen_core, options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_uhf_cpu(alpha)", /*allow_empty=*/true,
      "alpha");
  const auto occ_space_b = resolve_molecular_occupied_space_cpu(
      obs_system, st.obs_overlap, st.mo_coefficients_obs_beta, st.orbital_energies_obs_beta, nb,
      options.n_frozen_core, frozen_b, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_uhf_cpu(beta)", /*allow_empty=*/true,
      "beta");
  const auto& active_occ_a = occ_space_a.active_indices;
  const auto& active_occ_b = occ_space_b.active_indices;
  if (active_occ_a.empty() && active_occ_b.empty()) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_uhf_cpu: frozen-core selection leaves zero active occupied "
        "orbitals");
  }
  validate_frozen_core_orbital_gap(na, active_occ_a, st.fock_ri_alpha, n_ri,
                                   "compute_molecular_df_mp2_f12_uhf_cpu(alpha)");
  validate_frozen_core_orbital_gap(nb, active_occ_b, st.fock_ri_beta, n_ri,
                                   "compute_molecular_df_mp2_f12_uhf_cpu(beta)");

  // 2a. Same-spin triplet pairs (alpha-alpha and beta-beta, i < j over active occupied).
  auto eval_same_spin_sector = [&](std::size_t n_occ_s, std::size_t n_vir_s,
                                   const std::vector<std::size_t>& active_s,
                                   const std::vector<double>& fock_s,
                                   const std::vector<double>& ex_s,
                                   const std::vector<std::vector<double>>& fit_s,
                                   const std::vector<std::vector<double>>& raw_coul_s,
                                   const std::vector<std::vector<double>>& raw_f12_s,
                                   const std::vector<std::vector<double>>& raw_f12_sq_s,
                                   const std::vector<std::vector<double>>& raw_fg_s,
                                   const std::vector<std::vector<double>>& raw_uf_s,
                                   bool is_alpha) {
    if (active_s.size() < 2) return;
    std::size_t arena_sz =
        ss_aot::mp2_f12_same_spin_arena_elements(n_occ_s, n_vir_s, n_cabs, n_aux);
    if (options.compute_forces) {
      arena_sz = std::max(
          arena_sz, ss_aot::mp2_f12_same_spin_vjp_arena_elements(n_occ_s, n_vir_s, n_cabs, n_aux));
    }
    std::vector<double> arena(arena_sz, 0.0);
    std::vector<double> sel_i(n_occ_s, 0.0);
    std::vector<double> sel_j(n_occ_s, 0.0);

    for (std::size_t ia = 0; ia < active_s.size(); ++ia) {
      const std::size_t i = active_s[ia];
      std::fill(sel_i.begin(), sel_i.end(), 0.0);
      sel_i[i] = 1.0;
      for (std::size_t ja = ia + 1; ja < active_s.size(); ++ja) {
        const std::size_t j = active_s[ja];
        std::fill(sel_j.begin(), sel_j.end(), 0.0);
        sel_j[j] = 1.0;

        ss_aot::mp2_f12_same_spin_Inputs in{};
        in.exchange = ex_s.data();
        in.fit_i = fit_s[i].data();
        in.fit_j = fit_s[j].data();
        in.fock = fock_s.data();
        in.metric_double_commutator = st.metric_double_commutator.data();
        in.metric_f12 = st.metric_f12.data();
        in.metric_f12_over_coulomb = st.metric_f12_over_coulomb.data();
        in.metric_f12_squared = st.metric_f12_squared.data();
        in.raw_coulomb_j = raw_coul_s[j].data();
        in.raw_double_commutator_i = raw_uf_s[i].data();
        in.raw_double_commutator_j = raw_uf_s[j].data();
        in.raw_f12_i = raw_f12_s[i].data();
        in.raw_f12_j = raw_f12_s[j].data();
        in.raw_f12_over_coulomb_i = raw_fg_s[i].data();
        in.raw_f12_over_coulomb_j = raw_fg_s[j].data();
        in.raw_f12_squared_i = raw_f12_sq_s[i].data();
        in.raw_f12_squared_j = raw_f12_sq_s[j].data();
        in.select_i = sel_i.data();
        in.select_j = sel_j.data();

        const auto out = ss_aot::run_mp2_f12_same_spin_cpu(
            n_occ_s, n_vir_s, n_cabs, n_aux, in, arena.data(), arena.size(), &dispatch_uhf_gemm);
        mp2_energy += out.ordinary_pair_energy[0];
        f12_energy += out.pair_energy[0];
        total_work += ss_aot::mp2_f12_same_spin_contraction_work(n_occ_s, n_vir_s, n_cabs, n_aux);

        if (options.compute_forces) {
          auto run_ss_vjp = [&](const double* b_ord, const double* b_f12,
                                MolecularF12UhfRiCotangents& cot) {
            ss_aot::mp2_f12_same_spin_vjp_Inputs vin{};
            vin.bar_ordinary_pair_energy = b_ord;
            vin.bar_pair_energy = b_f12;
            vin.exchange = in.exchange;
            vin.fit_i = in.fit_i;
            vin.fit_j = in.fit_j;
            vin.fock = in.fock;
            vin.metric_double_commutator = in.metric_double_commutator;
            vin.metric_f12 = in.metric_f12;
            vin.metric_f12_over_coulomb = in.metric_f12_over_coulomb;
            vin.metric_f12_squared = in.metric_f12_squared;
            vin.raw_coulomb_j = in.raw_coulomb_j;
            vin.raw_double_commutator_i = in.raw_double_commutator_i;
            vin.raw_double_commutator_j = in.raw_double_commutator_j;
            vin.raw_f12_i = in.raw_f12_i;
            vin.raw_f12_j = in.raw_f12_j;
            vin.raw_f12_over_coulomb_i = in.raw_f12_over_coulomb_i;
            vin.raw_f12_over_coulomb_j = in.raw_f12_over_coulomb_j;
            vin.raw_f12_squared_i = in.raw_f12_squared_i;
            vin.raw_f12_squared_j = in.raw_f12_squared_j;
            vin.select_i = in.select_i;
            vin.select_j = in.select_j;
            const auto vo = ss_aot::run_mp2_f12_same_spin_vjp_cpu(n_occ_s, n_vir_s, n_cabs, n_aux,
                                                                  vin, arena.data(), arena.size(),
                                                                  &dispatch_uhf_gemm);
            total_work +=
                ss_aot::mp2_f12_same_spin_vjp_contraction_work(n_occ_s, n_vir_s, n_cabs, n_aux);
            if (is_alpha) {
              add_vec(cot.bar_fock_alpha, vo.bar_fock);
              add_vec(cot.bar_exchange_alpha, vo.bar_exchange);
              add_occ_slice(cot.bar_fit_corr_alpha, n_occ_s, i, vo.bar_fit_i);
              add_occ_slice(cot.bar_fit_corr_alpha, n_occ_s, j, vo.bar_fit_j);
              add_occ_slice(cot.bar_raw_coul_corr_alpha, n_occ_s, j, vo.bar_raw_coulomb_j);
              add_occ_slice(cot.bar_raw_f12_alpha, n_occ_s, i, vo.bar_raw_f12_i);
              add_occ_slice(cot.bar_raw_f12_alpha, n_occ_s, j, vo.bar_raw_f12_j);
              add_occ_slice(cot.bar_raw_f12_sq_alpha, n_occ_s, i, vo.bar_raw_f12_squared_i);
              add_occ_slice(cot.bar_raw_f12_sq_alpha, n_occ_s, j, vo.bar_raw_f12_squared_j);
              add_occ_slice(cot.bar_raw_f12_over_r_alpha, n_occ_s, i,
                            vo.bar_raw_f12_over_coulomb_i);
              add_occ_slice(cot.bar_raw_f12_over_r_alpha, n_occ_s, j,
                            vo.bar_raw_f12_over_coulomb_j);
              add_occ_slice(cot.bar_raw_comm_alpha, n_occ_s, i, vo.bar_raw_double_commutator_i);
              add_occ_slice(cot.bar_raw_comm_alpha, n_occ_s, j, vo.bar_raw_double_commutator_j);
            } else {
              add_vec(cot.bar_fock_beta, vo.bar_fock);
              add_vec(cot.bar_exchange_beta, vo.bar_exchange);
              add_occ_slice(cot.bar_fit_corr_beta, n_occ_s, i, vo.bar_fit_i);
              add_occ_slice(cot.bar_fit_corr_beta, n_occ_s, j, vo.bar_fit_j);
              add_occ_slice(cot.bar_raw_coul_corr_beta, n_occ_s, j, vo.bar_raw_coulomb_j);
              add_occ_slice(cot.bar_raw_f12_beta, n_occ_s, i, vo.bar_raw_f12_i);
              add_occ_slice(cot.bar_raw_f12_beta, n_occ_s, j, vo.bar_raw_f12_j);
              add_occ_slice(cot.bar_raw_f12_sq_beta, n_occ_s, i, vo.bar_raw_f12_squared_i);
              add_occ_slice(cot.bar_raw_f12_sq_beta, n_occ_s, j, vo.bar_raw_f12_squared_j);
              add_occ_slice(cot.bar_raw_f12_over_r_beta, n_occ_s, i, vo.bar_raw_f12_over_coulomb_i);
              add_occ_slice(cot.bar_raw_f12_over_r_beta, n_occ_s, j, vo.bar_raw_f12_over_coulomb_j);
              add_occ_slice(cot.bar_raw_comm_beta, n_occ_s, i, vo.bar_raw_double_commutator_i);
              add_occ_slice(cot.bar_raw_comm_beta, n_occ_s, j, vo.bar_raw_double_commutator_j);
            }
            add_vec(cot.bar_metric_f12, vo.bar_metric_f12);
            add_vec(cot.bar_metric_f12_sq, vo.bar_metric_f12_squared);
            add_vec(cot.bar_metric_f12_over_r, vo.bar_metric_f12_over_coulomb);
            add_vec(cot.bar_metric_comm, vo.bar_metric_double_commutator);
          };
          run_ss_vjp(&one, &zero, *mp2_cot_opt);
          run_ss_vjp(&zero, &one, *f12_cot_opt);
        }
      }
    }
  };
  eval_same_spin_sector(na, va, active_occ_a, st.fock_ri_alpha, st.exchange_ri_alpha,
                        st.fit_by_occ_alpha, st.raw_coulomb_by_occ_alpha, st.raw_f12_by_occ_alpha,
                        st.raw_f12_squared_by_occ_alpha, st.raw_f12_over_coulomb_by_occ_alpha,
                        st.raw_double_commutator_by_occ_alpha, true);
  eval_same_spin_sector(nb, vb, active_occ_b, st.fock_ri_beta, st.exchange_ri_beta,
                        st.fit_by_occ_beta, st.raw_coulomb_by_occ_beta, st.raw_f12_by_occ_beta,
                        st.raw_f12_squared_by_occ_beta, st.raw_f12_over_coulomb_by_occ_beta,
                        st.raw_double_commutator_by_occ_beta, false);

  // 2b. Opposite-spin alpha-beta pairs over active occupied orbitals.
  if (!active_occ_a.empty() && !active_occ_b.empty()) {
    std::size_t arena_sz = os_aot::mp2_f12_opp_spin_arena_elements(na, nb, n_mo_obs, n_ri, n_aux);
    if (options.compute_forces) {
      arena_sz = std::max(
          arena_sz, os_aot::mp2_f12_opp_spin_vjp_arena_elements(na, nb, n_mo_obs, n_ri, n_aux));
    }
    std::vector<double> arena(arena_sz, 0.0);
    std::vector<double> sel_i(n_ri, 0.0);
    std::vector<double> sel_j(n_ri, 0.0);

    for (std::size_t i : active_occ_a) {
      std::fill(sel_i.begin(), sel_i.end(), 0.0);
      sel_i[i] = 1.0;
      for (std::size_t j : active_occ_b) {
        std::fill(sel_j.begin(), sel_j.end(), 0.0);
        sel_j[j] = 1.0;

        os_aot::mp2_f12_opp_spin_Inputs in{};
        in.cross_overlap = st.cross_overlap_ri.data();
        in.exchange_alpha = st.exchange_ri_alpha.data();
        in.exchange_beta = st.exchange_ri_beta.data();
        in.fit_i_alpha = st.fit_by_occ_alpha[i].data();
        in.fit_j_beta = st.fit_by_occ_beta[j].data();
        in.fock_alpha = st.fock_ri_alpha.data();
        in.fock_beta = st.fock_ri_beta.data();
        in.metric_double_commutator = st.metric_double_commutator.data();
        in.metric_geminal = st.metric_f12.data();
        in.metric_geminal_coulomb = st.metric_f12_over_coulomb.data();
        in.metric_squared_geminal = st.metric_f12_squared.data();
        in.raw_coulomb_j_beta = st.raw_coulomb_by_occ_beta[j].data();
        in.raw_double_commutator_i_alpha = st.raw_double_commutator_by_occ_alpha[i].data();
        in.raw_double_commutator_j_beta = st.raw_double_commutator_by_occ_beta[j].data();
        in.raw_geminal_coulomb_i_alpha = st.raw_f12_over_coulomb_by_occ_alpha[i].data();
        in.raw_geminal_coulomb_j_beta = st.raw_f12_over_coulomb_by_occ_beta[j].data();
        in.raw_geminal_i_alpha = st.raw_f12_by_occ_alpha[i].data();
        in.raw_geminal_j_beta = st.raw_f12_by_occ_beta[j].data();
        in.raw_squared_geminal_i_alpha = st.raw_f12_squared_by_occ_alpha[i].data();
        in.raw_squared_geminal_j_beta = st.raw_f12_squared_by_occ_beta[j].data();
        in.select_i = sel_i.data();
        in.select_j = sel_j.data();

        const auto out = os_aot::run_mp2_f12_opp_spin_cpu(
            na, nb, n_mo_obs, n_ri, n_aux, in, arena.data(), arena.size(), &dispatch_uhf_gemm);
        mp2_energy += out.ordinary_pair_energy[0];
        f12_energy += out.pair_energy[0];
        total_work += os_aot::mp2_f12_opp_spin_contraction_work(na, nb, n_mo_obs, n_ri, n_aux);

        if (options.compute_forces) {
          auto run_os_vjp = [&](const double* b_ord, const double* b_f12,
                                MolecularF12UhfRiCotangents& cot) {
            os_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
            vin.bar_ordinary_pair_energy = b_ord;
            vin.bar_pair_energy = b_f12;
            vin.cross_overlap = in.cross_overlap;
            vin.exchange_alpha = in.exchange_alpha;
            vin.exchange_beta = in.exchange_beta;
            vin.fit_i_alpha = in.fit_i_alpha;
            vin.fit_j_beta = in.fit_j_beta;
            vin.fock_alpha = in.fock_alpha;
            vin.fock_beta = in.fock_beta;
            vin.metric_double_commutator = in.metric_double_commutator;
            vin.metric_geminal = in.metric_geminal;
            vin.metric_geminal_coulomb = in.metric_geminal_coulomb;
            vin.metric_squared_geminal = in.metric_squared_geminal;
            vin.raw_coulomb_j_beta = in.raw_coulomb_j_beta;
            vin.raw_double_commutator_i_alpha = in.raw_double_commutator_i_alpha;
            vin.raw_double_commutator_j_beta = in.raw_double_commutator_j_beta;
            vin.raw_geminal_coulomb_i_alpha = in.raw_geminal_coulomb_i_alpha;
            vin.raw_geminal_coulomb_j_beta = in.raw_geminal_coulomb_j_beta;
            vin.raw_geminal_i_alpha = in.raw_geminal_i_alpha;
            vin.raw_geminal_j_beta = in.raw_geminal_j_beta;
            vin.raw_squared_geminal_i_alpha = in.raw_squared_geminal_i_alpha;
            vin.raw_squared_geminal_j_beta = in.raw_squared_geminal_j_beta;
            vin.select_i = in.select_i;
            vin.select_j = in.select_j;
            const auto vo = os_aot::run_mp2_f12_opp_spin_vjp_cpu(
                na, nb, n_mo_obs, n_ri, n_aux, vin, arena.data(), arena.size(), &dispatch_uhf_gemm);
            total_work +=
                os_aot::mp2_f12_opp_spin_vjp_contraction_work(na, nb, n_mo_obs, n_ri, n_aux);

            add_vec(cot.bar_cross_overlap, vo.bar_cross_overlap);
            add_vec(cot.bar_fock_alpha, vo.bar_fock_alpha);
            add_vec(cot.bar_fock_beta, vo.bar_fock_beta);
            add_vec(cot.bar_exchange_alpha, vo.bar_exchange_alpha);
            add_vec(cot.bar_exchange_beta, vo.bar_exchange_beta);
            add_occ_slice(cot.bar_fit_corr_alpha, na, i, vo.bar_fit_i_alpha);
            add_occ_slice(cot.bar_fit_corr_beta, nb, j, vo.bar_fit_j_beta);
            add_occ_slice(cot.bar_raw_coul_corr_beta, nb, j, vo.bar_raw_coulomb_j_beta);
            add_occ_slice(cot.bar_raw_f12_alpha, na, i, vo.bar_raw_geminal_i_alpha);
            add_occ_slice(cot.bar_raw_f12_beta, nb, j, vo.bar_raw_geminal_j_beta);
            add_occ_slice(cot.bar_raw_f12_sq_alpha, na, i, vo.bar_raw_squared_geminal_i_alpha);
            add_occ_slice(cot.bar_raw_f12_sq_beta, nb, j, vo.bar_raw_squared_geminal_j_beta);
            add_occ_slice(cot.bar_raw_f12_over_r_alpha, na, i, vo.bar_raw_geminal_coulomb_i_alpha);
            add_occ_slice(cot.bar_raw_f12_over_r_beta, nb, j, vo.bar_raw_geminal_coulomb_j_beta);
            add_occ_slice(cot.bar_raw_comm_alpha, na, i, vo.bar_raw_double_commutator_i_alpha);
            add_occ_slice(cot.bar_raw_comm_beta, nb, j, vo.bar_raw_double_commutator_j_beta);
            add_vec(cot.bar_metric_f12, vo.bar_metric_geminal);
            add_vec(cot.bar_metric_f12_sq, vo.bar_metric_squared_geminal);
            add_vec(cot.bar_metric_f12_over_r, vo.bar_metric_geminal_coulomb);
            add_vec(cot.bar_metric_comm, vo.bar_metric_double_commutator);
          };
          run_os_vjp(&one, &zero, *mp2_cot_opt);
          run_os_vjp(&zero, &one, *f12_cot_opt);
        }
      }
    }
  }

  MolecularDfMp2F12Result result;
  result.is_unrestricted = true;
  result.hf_energy = st.hf_energy;
  result.cabs_singles_energy = cabs_energy;
  result.mp2_ordinary_energy = mp2_energy;
  result.f12_correction_energy = f12_energy;
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.n_occ = na;
  result.n_vir = va;
  result.n_occ_alpha = na;
  result.n_occ_beta = nb;
  result.n_vir_alpha = va;
  result.n_vir_beta = vb;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.n_aux_jk = st.n_aux_jk;
  result.n_obs_ao = st.n_obs_ao;
  result.n_frozen_core = occ_space_a.frozen_indices.size();
  result.frozen_occupied_indices = occ_space_a.frozen_indices;
  result.frozen_occupied_indices_beta = occ_space_b.frozen_indices;
  if (occ_space_a.has_boundary_shell_gap && occ_space_b.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh =
        std::min(occ_space_a.boundary_shell_gap_eh, occ_space_b.boundary_shell_gap_eh);
  } else if (occ_space_a.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh = occ_space_a.boundary_shell_gap_eh;
  } else if (occ_space_b.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh = occ_space_b.boundary_shell_gap_eh;
  }
  result.scf_iterations = st.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.orbital_energies_obs = st.orbital_energies_obs_alpha;
  result.homo_energy = st.homo_energy;
  result.lumo_energy = st.lumo_energy;
  result.homo_energy_alpha = st.homo_energy_alpha;
  result.homo_energy_beta = st.homo_energy_beta;
  result.has_spin_resolved_homo = st.has_spin_resolved_homo;
  result.s_squared = st.s_squared;
  result.spin_contamination = st.spin_contamination;
  result.stability_restarts = st.stability_restarts;
  result.internal_stability = st.internal_stability;
  result.mo_coefficients_obs = st.mo_coefficients_obs_alpha;
  result.mo_coefficients_obs_beta = st.mo_coefficients_obs_beta;
  result.obs_overlap = st.obs_overlap;
  result.aux_tile_count_jk = st.aux_tile_count_jk;
  result.aux_tile_count_corr = st.aux_tile_count_corr;

  if (options.compute_forces) {
    if (options.fused_force_weights.has_value()) {
      const auto& fw = *options.fused_force_weights;
      if (fw.w_hf != 0.0) {
        result.hf_forces =
            compute_df_uhf_forces(bundle.uhf, bundle.obs_system, bundle.jk_aux_system,
                                  options.linalg_plan, bundle.cuda_device_id);
      } else {
        result.hf_forces.assign(bundle.ncoord, 0.0);
      }
      MolecularF12UhfRiCotangents fused_cot = std::move(*f12_cot_opt);
      f12_cot_opt.reset();
      scale_uhf_ri_cotangents(fused_cot, fw.w_mp2_f12);
      if (fw.w_mp2_ord != 0.0) axpy_uhf_ri_cotangents(fused_cot, fw.w_mp2_ord, *mp2_cot_opt);
      mp2_cot_opt.reset();
      if (fw.w_cabs != 0.0) axpy_uhf_ri_cotangents(fused_cot, fw.w_cabs, *cabs_cot_opt);
      cabs_cot_opt.reset();
      const auto fused_corr_forces = is_zero_uhf_ri_cotangents(fused_cot)
                                         ? std::vector<double>(bundle.ncoord, 0.0)
                                         : pullback_uhf_ri_cotangents_to_forces(
                                               bundle, fused_cot, options.linalg_plan, total_work);
      result.cabs_singles_forces.assign(bundle.ncoord, 0.0);
      result.mp2_ordinary_forces.assign(bundle.ncoord, 0.0);
      result.f12_correction_forces.assign(bundle.ncoord, 0.0);
      result.total_forces.assign(bundle.ncoord, 0.0);
      for (std::size_t c = 0; c < bundle.ncoord; ++c) {
        result.total_forces[c] = fw.w_hf * result.hf_forces[c] + fused_corr_forces[c];
      }
    } else {
      result.hf_forces = compute_df_uhf_forces(bundle.uhf, bundle.obs_system, bundle.jk_aux_system,
                                               options.linalg_plan, bundle.cuda_device_id);
      result.cabs_singles_forces = pullback_uhf_ri_cotangents_to_forces(
          bundle, *cabs_cot_opt, options.linalg_plan, total_work);
      detail::finish_mp2_force_components(result, bundle.ncoord, options.combine_correlation_forces,
                                          mp2_cot_opt, f12_cot_opt, axpy_uhf_ri_cotangents,
                                          [&](const auto& cot) {
                                            return pullback_uhf_ri_cotangents_to_forces(
                                                bundle, cot, options.linalg_plan, total_work);
                                          });
    }
  }
  result.contraction_work = total_work;
  return result;
}

}  // namespace detail
}  // namespace generativeqc::f12
