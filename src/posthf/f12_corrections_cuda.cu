#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_corrections_cuda_kernels.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "response/resident_krylov.hpp"
#include "response/resident_minres.hpp"
#include "response/solve.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "solver/dense_linear.hpp"
#include "tensor/cpu_gemm_compensated.hpp"
#include "tensor/cuda_contraction.cuh"
#include "tensor/cuda_dense_operations.hpp"

namespace generativeqc::f12 {
namespace {

struct CudaOomFallback : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void check_cuda_corr(cudaError_t status, const char* ctx) {
  if (status == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    throw CudaOomFallback(std::string(ctx) + ": out of device memory");
  }
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(status));
  }
}

void check_cublas_corr(cublasStatus_t status, const char* ctx) {
  if (status == CUBLAS_STATUS_ALLOC_FAILED) {
    throw CudaOomFallback(std::string(ctx) + ": cuBLAS allocation failed");
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(ctx) + ": cuBLAS error " +
                             std::to_string(static_cast<int>(status)));
  }
}

template <typename T>
class CorrDeviceBuffer {
 public:
  CorrDeviceBuffer() = default;
  explicit CorrDeviceBuffer(std::size_t count) : count_(count) {
    if (count_ == 0) return;
    if (count_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("CorrDeviceBuffer byte size overflow");
    }
    check_cuda_corr(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
  }
  ~CorrDeviceBuffer() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  CorrDeviceBuffer(const CorrDeviceBuffer&) = delete;
  CorrDeviceBuffer& operator=(const CorrDeviceBuffer&) = delete;
  CorrDeviceBuffer(CorrDeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}
  CorrDeviceBuffer& operator=(CorrDeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) cudaFree(ptr_);
      ptr_ = std::exchange(other.ptr_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
};

// Allocate and upload a device vector of 1.0s, draining the stream before the
// temporary host buffer goes out of scope (avoids async H2D DMA use-after-free
// while remaining valid when this file is compiled as host C++ with `-x c++`).
// Drain a CUDA stream during stack unwinding when an exception occurs while
// async H2D/D2H transfers or kernels referencing stack-local buffers are in flight.
struct UnwindStreamDrainGuard {
  cudaStream_t stream{nullptr};
  int uncaught{std::uncaught_exceptions()};
  explicit UnwindStreamDrainGuard(cudaStream_t s) noexcept : stream(s) {}
  ~UnwindStreamDrainGuard() noexcept {
    if (stream != nullptr && std::uncaught_exceptions() > uncaught) {
      (void)cudaStreamSynchronize(stream);
    }
  }
};

CorrDeviceBuffer<double> make_device_ones(std::size_t n, cudaStream_t stream) {
  CorrDeviceBuffer<double> dev(n);
  if (n > 0) {
    std::vector<double> ones(n, 1.0);
    UnwindStreamDrainGuard drain(stream);
    check_cuda_corr(cudaMemcpyAsync(dev.data(), ones.data(), n * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "make_device_ones H2D");
    check_cuda_corr(cudaStreamSynchronize(stream), "make_device_ones sync");
  }
  return dev;
}

CorrDeviceBuffer<double> upload_host_vec(std::span<const double> host, cudaStream_t stream) {
  CorrDeviceBuffer<double> dev(host.size());
  if (!host.empty()) {
    check_cuda_corr(cudaMemcpyAsync(dev.data(), host.data(), host.size() * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync H2D");
  }
  return dev;
}

CorrDeviceBuffer<double> upload_host_vec_sync(std::span<const double> host, cudaStream_t stream) {
  CorrDeviceBuffer<double> dev(host.size());
  if (!host.empty()) {
    UnwindStreamDrainGuard drain(stream);
    check_cuda_corr(cudaMemcpyAsync(dev.data(), host.data(), host.size() * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync H2D");
    check_cuda_corr(cudaStreamSynchronize(stream), "cudaStreamSynchronize H2D");
  }
  return dev;
}

void copy_h2d(double* dst, std::span<const double> src, cudaStream_t stream) {
  if (!src.empty()) {
    check_cuda_corr(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync H2D");
  }
}

void copy_h2d_sync(double* dst, std::span<const double> src, cudaStream_t stream) {
  if (!src.empty()) {
    UnwindStreamDrainGuard drain(stream);
    check_cuda_corr(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync H2D");
    check_cuda_corr(cudaStreamSynchronize(stream), "cudaStreamSynchronize H2D");
  }
}

void copy_d2h_sync(std::span<double> dst, const double* src, cudaStream_t stream) {
  if (!dst.empty()) {
    UnwindStreamDrainGuard drain(stream);
    check_cuda_corr(cudaMemcpyAsync(dst.data(), src, dst.size() * sizeof(double),
                                    cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync D2H");
    check_cuda_corr(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H");
  }
}

// Row-major DGEMM via column-major CudaDenseOperations: C [m, n] = alpha * op(A) * op(B) + beta *
// C.
void gpu_rm_gemm(const tensor::CudaDenseOperations& ops, bool trans_a, bool trans_b, std::size_t m,
                 std::size_t n, std::size_t k, double alpha, const double* a, const double* b,
                 double beta, double* c) {
  if (m == 0 || n == 0 || k == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
  check_cublas_corr(ops.product(trans_b, trans_a, static_cast<int>(n), static_cast<int>(m),
                                static_cast<int>(k), &alpha, b, ldb, a, lda, &beta, c, ldc),
                    "CudaDenseOperations::product");
}

// Row-major strided batched DGEMM: C[p] = alpha * op(A[p]) * op(B[p]) + beta * C[p].
void gpu_rm_gemm_batched(const tensor::CudaDenseOperations& ops, bool trans_a, bool trans_b,
                         std::size_t m, std::size_t n, std::size_t k, double alpha, const double* a,
                         long long stride_a, const double* b, long long stride_b, double beta,
                         double* c, long long stride_c, std::size_t batch) {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
  check_cublas_corr(ops.product_strided(trans_b, trans_a, static_cast<int>(n), static_cast<int>(m),
                                        static_cast<int>(k), &alpha, b, ldb, stride_b, a, lda,
                                        stride_a, &beta, c, ldc, stride_c, static_cast<int>(batch)),
                    "CudaDenseOperations::product_strided");
}

// Row-major DGEMV: y = alpha * op(A) * x + beta * y, where A has row-major shape [rows, cols].
void gpu_rm_gemv(const tensor::CudaDenseOperations& ops, bool trans_a, std::size_t rows,
                 std::size_t cols, double alpha, const double* a, const double* x, double beta,
                 double* y) {
  if (rows == 0 || cols == 0) return;
  const int out_dim = static_cast<int>(trans_a ? cols : rows);
  const int in_dim = static_cast<int>(trans_a ? rows : cols);
  check_cublas_corr(ops.product(!trans_a, false, out_dim, 1, in_dim, &alpha, a,
                                static_cast<int>(cols), x, in_dim, &beta, y, out_dim),
                    "CudaDenseOperations::product (gemv)");
}

// Elementwise diagonal scaling y[i] = diag[i] * x[i] via 1x1 strided batched GEMM (zero custom
// kernels and zero cublasDdgmm dependency).
void gpu_diag_scale(const tensor::CudaDenseOperations& ops, std::size_t dim, const double* diag,
                    const double* x, double* y) {
  if (dim == 0) return;
  const double one = 1.0;
  const double zero = 0.0;
  check_cublas_corr(ops.product_strided(false, false, 1, 1, 1, &one, diag, 1, 1, x, 1, 1, &zero, y,
                                        1, 1, static_cast<int>(dim)),
                    "CudaDenseOperations::product_strided (diag)");
}

// Regularized Pulay DIIS solver: applies 1e-13 diagonal Tikhonov stabilization to prevent
// near-singular Gram blowup near convergence (comm ~ 1e-10) and enforces ||w||_1 <= 20 by
// dropping oldest history vectors until the extrapolated weights are well-conditioned.
template <typename DropOldestFn>
bool solve_regularized_diis_weights(const std::vector<std::vector<double>>& diis_e,
                                    std::vector<double>& weights_out, DropOldestFn&& drop_oldest) {
  while (diis_e.size() >= 2) {
    const std::size_t m = diis_e.size();
    const std::size_t dim = m + 1;
    const std::size_t err_len = diis_e[0].size();
    std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
    double max_diag = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = i; j < m; ++j) {
        double dot = 0.0;
        for (std::size_t k = 0; k < err_len; ++k) dot += diis_e[i][k] * diis_e[j][k];
        bmat[i * dim + j] = dot;
        bmat[j * dim + i] = dot;
      }
      (void)core::update_finite_max_abs(max_diag, bmat[i * dim + i]);
    }
    const double inv_scale = (max_diag > 1.0e-30) ? (1.0 / max_diag) : 1.0;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
      bmat[i * dim + i] += 1.0e-13;
      bmat[i * dim + m] = -1.0;
      bmat[m * dim + i] = -1.0;
    }
    rhs[m] = -1.0;
    if (solver::solve_dense_linear_in_place(bmat, rhs, dim)) {
      double l1_w = 0.0;
      bool all_finite = true;
      for (std::size_t i = 0; i < m; ++i) {
        if (!std::isfinite(rhs[i])) {
          all_finite = false;
          break;
        }
        l1_w += std::abs(rhs[i]);
      }
      if (all_finite && l1_w <= 20.0) {
        weights_out.assign(rhs.begin(), rhs.begin() + static_cast<std::ptrdiff_t>(m));
        return true;
      }
    }
    drop_oldest();
  }
  return false;
}

// Compute Pulay's fixed-basis orthonormal commutator S^{-1/2}(F D S - S D F)S^{-1/2} via the
// algebraically identical MO orbital gradient F_ov = C_occ^T F C_vir mapped back through
// V = S^{1/2} C (which has ||S^{1/2}|| = O(1), completely avoiding O(cond(S)) rounding
// amplification of AO-basis (FDS - SDF) on diffuse/X2C bases like PH3).
std::vector<double> build_orthonormal_commutator_mo(const std::vector<double>& fock,
                                                    const std::vector<double>& c_mo,
                                                    const std::vector<double>& sym_sqrt,
                                                    std::size_t nbf, std::size_t n_mo,
                                                    std::size_t n_occ_s,
                                                    const tensor::CpuLinalgPlan& plan) {
  std::vector<double> err(nbf * nbf, 0.0);
  if (n_occ_s == 0 || n_occ_s >= n_mo) return err;
  const std::size_t n_vir = n_mo - n_occ_s;
  std::vector<double> c_occ(nbf * n_occ_s, 0.0), c_vir(nbf * n_vir, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ_s; ++i) c_occ[mu * n_occ_s + i] = c_mo[mu * n_mo + i];
    for (std::size_t a = 0; a < n_vir; ++a) c_vir[mu * n_vir + a] = c_mo[mu * n_mo + n_occ_s + a];
  }
  std::vector<double> f_cocc(nbf * n_occ_s, 0.0), f_ov(n_occ_s * n_vir, 0.0);
  // Multiply F * C_occ first (|eps_occ| << |eps_vir_max|, avoiding ~15,000 Ha X2C tight-virtual
  // cancellation in F * C_vir) and accumulate in 106-bit double-double precision.
  tensor::cpu_gemm_compensated(false, false, nbf, n_occ_s, nbf, 1.0, fock.data(), nbf, c_occ.data(),
                               n_occ_s, 0.0, f_cocc.data(), n_occ_s);
  tensor::cpu_gemm_compensated(true, false, n_occ_s, n_vir, nbf, 1.0, f_cocc.data(), n_occ_s,
                               c_vir.data(), n_vir, 0.0, f_ov.data(), n_vir);
  std::vector<double> v_occ(nbf * n_occ_s, 0.0), v_vir(nbf * n_vir, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, sym_sqrt.data(), c_occ.data(), v_occ.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, sym_sqrt.data(), c_vir.data(), v_vir.data(), 1.0, 0.0,
                   plan);
  std::vector<double> v_occ_fov(nbf * n_vir, 0.0), asym(nbf * nbf, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_vir, n_occ_s, v_occ.data(), f_ov.data(), v_occ_fov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, v_occ_fov.data(), v_vir.data(), asym.data(), 1.0, 0.0,
                   plan);
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      err[i * nbf + j] = asym[j * nbf + i] - asym[i * nbf + j];
    }
  }
  return err;
}

std::string format_scf_nonconv_msg(const char* prefix, std::size_t iter, double de, double comm,
                                   double max_d_diff) {
  std::ostringstream oss;
  oss << prefix << " (iter=" << iter << ", de=" << std::scientific << std::setprecision(3) << de
      << ", comm=" << comm << ", max_d_diff=" << max_d_diff << ")";
  return oss.str();
}

// Diagonalize AO Fock matrix in the canonical orthogonalized basis with 106-bit projection and
// one 106-bit Rayleigh-Schrodinger occupied-virtual subspace polish step. On stiff X2C bases
// (e.g. PH3 x2c-TZVPall-s where tight virtuals reach +15,000 Ha), LAPACK dsyevd leaves a
// ~1.6e-10 Householder backward residual in C_occ^T F C_vir; one O(theta) = O(1e-14) polish step
// eliminates it down to ~1e-15 while preserving C^T S C = I to O(theta^2) ~ 1e-28.
void diag_fock_polished_host(const std::vector<double>& f, const std::vector<double>& ortho,
                             std::size_t nbf, std::size_t n_mo, std::size_t n_occ_s,
                             std::vector<double>& c, std::vector<double>& eps,
                             const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(nbf * n_mo, 0.0), fo(n_mo * n_mo, 0.0);
  tensor::cpu_gemm_compensated(false, false, nbf, n_mo, nbf, 1.0, f.data(), nbf, ortho.data(), n_mo,
                               0.0, tmp.data(), n_mo);
  tensor::cpu_gemm_compensated(true, false, n_mo, n_mo, nbf, 1.0, ortho.data(), n_mo, tmp.data(),
                               n_mo, 0.0, fo.data(), n_mo);
  for (std::size_t i = 0; i < n_mo; ++i) {
    for (std::size_t j = i + 1; j < n_mo; ++j) {
      const double sym = 0.5 * (fo[i * n_mo + j] + fo[j * n_mo + i]);
      fo[i * n_mo + j] = sym;
      fo[j * n_mo + i] = sym;
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(std::move(fo), n_mo, plan);
  eps = eig.values;
  c.assign(nbf * n_mo, 0.0);
  tensor::cpu_gemm_compensated(false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo,
                               eig.vectors.data(), n_mo, 0.0, c.data(), n_mo);

  if (n_occ_s > 0 && n_occ_s < n_mo) {
    const std::size_t n_vir = n_mo - n_occ_s;
    std::vector<double> c_occ(nbf * n_occ_s, 0.0), c_vir(nbf * n_vir, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) c_occ[mu * n_occ_s + i] = c[mu * n_mo + i];
      for (std::size_t a = 0; a < n_vir; ++a) c_vir[mu * n_vir + a] = c[mu * n_mo + n_occ_s + a];
    }
    std::vector<double> f_cocc(nbf * n_occ_s, 0.0), r_ov(n_occ_s * n_vir, 0.0);
    tensor::cpu_gemm_compensated(false, false, nbf, n_occ_s, nbf, 1.0, f.data(), nbf, c_occ.data(),
                                 n_occ_s, 0.0, f_cocc.data(), n_occ_s);
    tensor::cpu_gemm_compensated(true, false, n_occ_s, n_vir, nbf, 1.0, f_cocc.data(), n_occ_s,
                                 c_vir.data(), n_vir, 0.0, r_ov.data(), n_vir);
    double max_r = 0.0;
    const bool r_finite = core::finite_max_abs(r_ov, max_r);
    if (r_finite && max_r > 1.0e-12 && max_r < 1.0e-4) {
      std::vector<double> theta(n_occ_s * n_vir, 0.0);
      double max_theta = 0.0;
      bool theta_finite = true;
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double gap = eps[n_occ_s + a] - eps[i];
          if (gap > 1.0e-4) {
            const double t = -r_ov[i * n_vir + a] / gap;
            theta[i * n_vir + a] = t;
            theta_finite &= core::update_finite_max_abs(max_theta, t);
          }
        }
      }
      if (theta_finite && max_theta > 0.0 && max_theta < 1.0e-6) {
        std::vector<double> dc_occ(nbf * n_occ_s, 0.0), dc_vir(nbf * n_vir, 0.0);
        tensor::cpu_gemm_compensated(false, true, nbf, n_occ_s, n_vir, 1.0, c_vir.data(), n_vir,
                                     theta.data(), n_vir, 0.0, dc_occ.data(), n_occ_s);
        tensor::cpu_gemm_compensated(false, false, nbf, n_vir, n_occ_s, -1.0, c_occ.data(), n_occ_s,
                                     theta.data(), n_vir, 0.0, dc_vir.data(), n_vir);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t i = 0; i < n_occ_s; ++i) c[mu * n_mo + i] += dc_occ[mu * n_occ_s + i];
          for (std::size_t a = 0; a < n_vir; ++a)
            c[mu * n_mo + n_occ_s + a] += dc_vir[mu * n_vir + a];
        }
      }
    }
  }
}
integrals::DensityFittingMetricFactor build_metric_spectral_gpu(const std::vector<double>& metric,
                                                                std::size_t naux,
                                                                double rel_threshold,
                                                                bool retain_eigenpairs,
                                                                const tensor::CpuLinalgPlan& plan) {
  if (naux == 0) {
    throw std::invalid_argument("DF Coulomb metric requires non-empty auxiliary basis");
  }
  // Share the exact #3529 RI whitener contract with CPU f12_corrections.cpp:
  // in the full-rank RI regime (<= 1e-10), try symmetric J^{-1/2} first, verify
  // ||W J W^T - I||_max <= 2e-7, retry ill-conditioned full-rank SPD metrics via
  // inverse Cholesky W = L^{-1} at cutoff = 1e-12, and fail closed on truly
  // rank-deficient metrics; above 1e-10, preserve explicit spectral truncation.
  if (rel_threshold <= 1.0e-10) {
    return integrals::factor_density_fitting_metric_ri_whitener(
        metric, naux, rel_threshold, /*retry_relative_threshold=*/1.0e-12,
        /*residual_tolerance=*/2.0e-7, retain_eigenpairs, plan);
  }
  return integrals::factor_density_fitting_metric(metric, naux, rel_threshold);
}

CorrDeviceBuffer<double> build_whitened_b_ao_gpu(
    int device_id, const tensor::CudaDenseOperations& ops, cudaStream_t stream,
    const integrals::DensityFittingIntegralData& df,
    const integrals::DensityFittingMetricFactor& j_spec, std::size_t nbf) {
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  if (j_spec.used_inverse_cholesky && naux > 0 && nbf_sq > 0) {
    std::vector<double> b_ao_host(naux * nbf_sq, 0.0);
    whiten_triangular_dd_cuda(device_id, naux, nbf_sq, j_spec.inverse_square_root.data(),
                              df.three_center.data(), /*trans_rhs=*/true,
                              /*upper_transpose=*/false, b_ao_host.data());
    return upload_host_vec_sync(b_ao_host, stream);
  }
  if (std::isfinite(j_spec.condition_number) && j_spec.condition_number > 1.0e7 && naux > 0 &&
      nbf_sq > 0) {
    std::vector<double> b_ao_host(naux * nbf_sq, 0.0);
    dd_gemm_cuda(device_id, false, true, naux, nbf_sq, naux, 1.0, j_spec.inverse_square_root.data(),
                 naux, df.three_center.data(), naux, 0.0, b_ao_host.data(), nbf_sq);
    return upload_host_vec_sync(b_ao_host, stream);
  }
  // Declare device buffers before the unwind guard so exception unwinding
  // drains the stream before any async-referenced buffer is freed.
  CorrDeviceBuffer<double> d_jinv;
  CorrDeviceBuffer<double> d_raw_a;
  CorrDeviceBuffer<double> d_b_ao;
  UnwindStreamDrainGuard drain(stream);
  d_jinv = upload_host_vec(j_spec.inverse_square_root, stream);
  d_raw_a = upload_host_vec(df.three_center, stream);
  d_b_ao = CorrDeviceBuffer<double>(naux * nbf_sq);
  gpu_rm_gemm(ops, false, true, naux, nbf_sq, naux, 1.0, d_jinv.data(), d_raw_a.data(), 0.0,
              d_b_ao.data());
  check_cuda_corr(cudaStreamSynchronize(stream), "build_whitened_b_ao_gpu sync");
  return d_b_ao;
}

void accumulate_df_b_derivative_gpu(const core::System& obs_system,
                                    const core::System& df_aux_system,
                                    const std::vector<double>& y_b,
                                    const std::vector<double>& raw_a,
                                    const std::vector<double>& metric,
                                    const integrals::DensityFittingMetricFactor& j_spec,
                                    double metric_relative_threshold, std::size_t nbf,
                                    std::vector<double>& grad, const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = j_spec.dimension;
  const std::size_t nbf_sq = nbf * nbf;

  int cur_dev = 0;
  const bool have_dev = (cudaGetDevice(&cur_dev) == cudaSuccess);

  // bar_A[Q, mu, nu] = (W^T Y_B)[Q, mu, nu] (W = L^{-1} is lower-triangular on Cholesky retry).
  std::vector<double> bar_a(naux * nbf_sq, 0.0);
  if (j_spec.used_inverse_cholesky && have_dev && naux > 0 && nbf_sq > 0) {
    whiten_triangular_dd_cuda(cur_dev, naux, nbf_sq, j_spec.inverse_square_root.data(), y_b.data(),
                              /*trans_rhs=*/false, /*upper_transpose=*/true, bar_a.data());
  } else {
    tensor::cpu_gemm(j_spec.used_inverse_cholesky ? 'T' : 'N', 'N', naux, nbf_sq, naux,
                     j_spec.inverse_square_root.data(), y_b.data(), bar_a.data(), 1.0, 0.0, plan);
  }

  std::vector<double> bar_w(naux * naux, 0.0);
  if (j_spec.used_inverse_cholesky && have_dev && naux > 0 && nbf_sq > 0) {
    dd_gemm_cuda(cur_dev, false, false, naux, naux, nbf_sq, 1.0, y_b.data(), nbf_sq, raw_a.data(),
                 naux, 0.0, bar_w.data(), naux);
  } else {
    tensor::cpu_gemm('N', 'N', naux, naux, nbf_sq, y_b.data(), raw_a.data(), bar_w.data(), 1.0, 0.0,
                     plan);
  }
  const auto bar_j =
      (j_spec.effective_rank == naux && j_spec.response_valid &&
       (j_spec.used_inverse_cholesky || !j_spec.eigenvalues.empty()))
          ? integrals::density_fitting_ri_whitener_response(j_spec, bar_w, plan)
          : integrals::density_fitting_metric_response(
                metric, j_spec.inverse_square_root, bar_w, naux, metric_relative_threshold,
                tensor::SymmetricMatrixFunction::inverse_sqrt);

  std::vector<double> bar_a_ao_aux(nbf_sq * naux, 0.0);
  for (std::size_t q = 0; q < naux; ++q) {
    const double* src = bar_a.data() + q * nbf_sq;
    for (std::size_t ij = 0; ij < nbf_sq; ++ij) {
      bar_a_ao_aux[ij * naux + q] = src[ij];
    }
  }
  const bool use_gpu_df = have_dev && integrals::supports_df_i_cuda(obs_system, df_aux_system);
  const auto df_grad = use_gpu_df ? integrals::contract_weighted_density_fitting_derivative_cuda(
                                        cur_dev, obs_system, df_aux_system, bar_j, bar_a_ao_aux)
                                  : integrals::contract_weighted_density_fitting_derivative(
                                        obs_system, df_aux_system, bar_j, bar_a_ao_aux);
  for (std::size_t c = 0; c < grad.size(); ++c) {
    grad[c] += df_grad[c];
  }
}

// Device-resident Paige-Saunders preconditioned MINRES backend for RHF CPHF (#3531).
// Uses CudaDenseOperations provider (product, product_strided, dot, norm, add, scale, copy)
// so all 9 Krylov vectors + diagonal/preconditioner + DF blocks remain resident on GPU
// with zero custom scientific __global__ kernels and zero direct vendor calls.
class CudaCphfMinresBackend final : public response::ResidentKrylovBackend {
 public:
  CudaCphfMinresBackend(const tensor::CudaDenseOperations& ops, cudaStream_t stream,
                        std::size_t n_occ, std::size_t n_vir, std::size_t naux,
                        std::span<const double> diag_host, std::span<const double> b_oo_host,
                        std::span<const double> b_ov_host, std::span<const double> b_vv_host)
      : ops_(ops),
        stream_(stream),
        n_occ_(n_occ),
        n_vir_(n_vir),
        naux_(naux),
        dim_(n_occ * n_vir),
        d_slots_(response::kMinresVectorSlots * dim_),
        d_diag_(dim_),
        d_inv_diag_(dim_),
        d_b_oo_(upload_host_vec(b_oo_host, stream)),
        d_b_ov_(upload_host_vec(b_ov_host, stream)),
        d_b_vv_(upload_host_vec(b_vv_host, stream)),
        d_ones_(make_device_ones(naux, stream)),
        d_q_(naux),
        d_u_ov_(naux * dim_),
        d_v_ov_(naux * dim_),
        d_t_oo_(naux * n_occ * n_occ) {
    std::vector<double> inv_diag(dim_, 0.0);
    for (std::size_t i = 0; i < dim_; ++i) {
      inv_diag[i] = 1.0 / std::max(std::abs(diag_host[i]), 1.0e-2);
    }
    // Synchronize after uploading stack-local `inv_diag` and caller-owned spans
    // (`b_oo_host`, `b_ov_host`, `b_vv_host`, `diag_host`) so no async H2D DMA
    // remains in flight after `inv_diag` or caller buffers leave scope.
    UnwindStreamDrainGuard drain(stream_);
    copy_h2d(d_diag_.data(), diag_host, stream_);
    copy_h2d(d_inv_diag_.data(), inv_diag, stream_);
    check_cuda_corr(cudaStreamSynchronize(stream_), "CudaCphfMinresBackend H2D sync");
  }

  ~CudaCphfMinresBackend() override {
    // Drain any in-flight stream operations before member CorrDeviceBuffers free.
    if (stream_ != nullptr) {
      (void)cudaStreamSynchronize(stream_);
    }
  }

  std::size_t dimension() const noexcept override { return dim_; }
  std::size_t vector_slots() const noexcept override { return response::kMinresVectorSlots; }
  std::size_t owned_resident_bytes() const noexcept override {
    return sizeof(double) * (d_slots_.size() + d_diag_.size() + d_inv_diag_.size() +
                             d_b_oo_.size() + d_b_ov_.size() + d_b_vv_.size() + d_ones_.size() +
                             d_q_.size() + d_u_ov_.size() + d_v_ov_.size() + d_t_oo_.size());
  }

  void upload(std::size_t slot, std::span<const double> values) override {
    // Caller-owned `values` is not required to outlive this call.
    copy_h2d_sync(slot_ptr(slot), values, stream_);
  }
  void download(std::size_t slot, std::span<double> values) override {
    copy_d2h_sync(values, slot_ptr(slot), stream_);
  }
  void zero(std::size_t slot) override {
    check_cuda_corr(cudaMemsetAsync(slot_ptr(slot), 0, dim_ * sizeof(double), stream_),
                    "cudaMemsetAsync zero");
  }
  void copy(std::size_t dst, std::size_t src) override {
    check_cublas_corr(ops_.copy(static_cast<int>(dim_), slot_ptr(src), 1, slot_ptr(dst), 1),
                      "CudaDenseOperations::copy");
  }
  void scale(std::size_t slot, double alpha) override {
    check_cublas_corr(ops_.scale(static_cast<int>(dim_), &alpha, slot_ptr(slot), 1),
                      "CudaDenseOperations::scale");
  }
  void axpy(std::size_t dst, double alpha, std::size_t src) override {
    check_cublas_corr(ops_.add(static_cast<int>(dim_), &alpha, slot_ptr(src), 1, slot_ptr(dst), 1),
                      "CudaDenseOperations::add");
  }
  double dot(std::size_t left, std::size_t right) override {
    double val = 0.0;
    check_cublas_corr(ops_.dot(static_cast<int>(dim_), slot_ptr(left), 1, slot_ptr(right), 1, &val),
                      "CudaDenseOperations::dot");
    return val;
  }
  double norm(std::size_t slot) override {
    double val = 0.0;
    check_cublas_corr(ops_.norm(static_cast<int>(dim_), slot_ptr(slot), 1, &val),
                      "CudaDenseOperations::norm");
    return val;
  }
  bool has_right_preconditioner() const noexcept override { return true; }
  void precondition(std::size_t dst, std::size_t src) override {
    gpu_diag_scale(ops_, dim_, d_inv_diag_.data(), slot_ptr(src), slot_ptr(dst));
  }
  void apply(std::size_t dst, std::size_t src) override {
    const double* x = slot_ptr(src);
    double* y = slot_ptr(dst);
    // 1. Diagonal orbital-energy gap term: y = gap * x.
    gpu_diag_scale(ops_, dim_, d_diag_.data(), x, y);
    // 2. Coulomb term: q = B_ov * x [naux], y += 4 * B_ov^T * q.
    gpu_rm_gemv(ops_, false, naux_, dim_, 1.0, d_b_ov_.data(), x, 0.0, d_q_.data());
    gpu_rm_gemv(ops_, true, naux_, dim_, 4.0, d_b_ov_.data(), d_q_.data(), 1.0, y);

    // 3. Exchange term 1: -sum_p B_oo[p] * x * B_vv[p]^T (batched GEMM + reduction).
    const long long oo_stride = static_cast<long long>(n_occ_ * n_occ_);
    const long long ov_stride = static_cast<long long>(dim_);
    const long long vv_stride = static_cast<long long>(n_vir_ * n_vir_);
    gpu_rm_gemm_batched(ops_, false, false, n_occ_, n_vir_, n_occ_, 1.0, d_b_oo_.data(), oo_stride,
                        x, 0, 0.0, d_u_ov_.data(), ov_stride, naux_);
    gpu_rm_gemm_batched(ops_, false, true, n_occ_, n_vir_, n_vir_, 1.0, d_u_ov_.data(), ov_stride,
                        d_b_vv_.data(), vv_stride, 0.0, d_v_ov_.data(), ov_stride, naux_);
    gpu_rm_gemv(ops_, true, naux_, dim_, -1.0, d_v_ov_.data(), d_ones_.data(), 1.0, y);

    // 4. Exchange term 2: -sum_p (B_ov[p] * x^T) * B_ov[p] (batched GEMM + reduction).
    gpu_rm_gemm_batched(ops_, false, true, n_occ_, n_occ_, n_vir_, 1.0, d_b_ov_.data(), ov_stride,
                        x, 0, 0.0, d_t_oo_.data(), oo_stride, naux_);
    gpu_rm_gemm_batched(ops_, false, false, n_occ_, n_vir_, n_occ_, 1.0, d_t_oo_.data(), oo_stride,
                        d_b_ov_.data(), ov_stride, 0.0, d_v_ov_.data(), ov_stride, naux_);
    gpu_rm_gemv(ops_, true, naux_, dim_, -1.0, d_v_ov_.data(), d_ones_.data(), 1.0, y);
  }

 private:
  double* slot_ptr(std::size_t slot) noexcept { return d_slots_.data() + slot * dim_; }

  const tensor::CudaDenseOperations& ops_;
  cudaStream_t stream_;
  std::size_t n_occ_{0};
  std::size_t n_vir_{0};
  std::size_t naux_{0};
  std::size_t dim_{0};
  CorrDeviceBuffer<double> d_slots_;
  CorrDeviceBuffer<double> d_diag_;
  CorrDeviceBuffer<double> d_inv_diag_;
  CorrDeviceBuffer<double> d_b_oo_;
  CorrDeviceBuffer<double> d_b_ov_;
  CorrDeviceBuffer<double> d_b_vv_;
  CorrDeviceBuffer<double> d_ones_;
  CorrDeviceBuffer<double> d_q_;
  CorrDeviceBuffer<double> d_u_ov_;
  CorrDeviceBuffer<double> d_v_ov_;
  CorrDeviceBuffer<double> d_t_oo_;
};

struct GpuDfRhfState {
  double hf_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t n_occ{0};
  std::size_t naux{0};
  std::size_t scf_iterations{0};
  double metric_relative_threshold{1.0e-10};
  std::vector<double> c_mo;
  std::vector<double> eps;
  std::vector<double> d_hf;
  std::vector<double> b_mo;
  std::vector<double> hf_forces;
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
};

// Solve closed-shell DF-RHF on GPU with optional warm-start AO density (NR -> SR warm-start)
// using device-resident B_ao [naux, nbf*nbf] and batched cuBLAS J/K builds (#3531).
GpuDfRhfState solve_closed_shell_df_rhf_cuda(
    const tensor::CudaDenseOperations& handle, cudaStream_t stream, const core::System& obs_system,
    const core::System& df_aux_system, const integrals::DensityFittingIntegralData& df,
    const integrals::DensityFittingMetricFactor& j_spec, const CorrDeviceBuffer<double>& d_b_ao,
    std::size_t nbf, double nuclear_repulsion, const std::vector<double>& nuclear_repulsion_deriv,
    const std::vector<double>& overlap, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore, const std::vector<double>& hcore_deriv,
    const F12CorrectionOptions& options) {
  if (obs_system.multiplicity != 1) {
    throw std::invalid_argument("CUDA DF-MP2 ΔCV/ΔSR driver requires multiplicity=1");
  }
  int ionic_sum = 0;
  for (const auto& atom : obs_system.atoms) ionic_sum += atom.ionic_charge();
  const int n_elec =
      obs_system.electron_count > 0 ? obs_system.electron_count : (ionic_sum - obs_system.charge);
  if (n_elec <= 0 || (n_elec % 2) != 0) {
    throw std::invalid_argument("closed-shell CUDA DF-MP2 requires a positive even electron count");
  }
  const std::size_t n_occ = static_cast<std::size_t>(n_elec / 2);
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  const auto& plan = options.linalg_plan;

  // Symmetric S^{-1/2} and canonical orthogonalizer X on host (tiny O(nbf^3)).
  std::vector<double> s_sym(nbf_sq, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      s_sym[i * nbf + j] = 0.5 * (overlap[i * nbf + j] + overlap[j * nbf + i]);
    }
  }
  const auto s_eig = tensor::cpu_symmetric_eigen(std::move(s_sym), nbf, plan);
  std::vector<std::size_t> kept;
  std::vector<double> scaled_s_pos(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] <= 1.0e-10) continue;
    kept.push_back(k);
    const double wp = std::sqrt(s_eig.values[k]);
    for (std::size_t i = 0; i < nbf; ++i)
      scaled_s_pos[i * nbf + k] = s_eig.vectors[i * nbf + k] * wp;
  }
  std::vector<double> sym_sqrt(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, scaled_s_pos.data(), s_eig.vectors.data(),
                   sym_sqrt.data(), 1.0, 0.0, plan);
  const std::size_t n_mo = kept.size();
  if (n_mo <= n_occ) {
    throw std::invalid_argument("insufficient virtual orbitals in CUDA DF-RHF reference");
  }
  if (options.compute_forces && n_mo < nbf) {
    throw std::runtime_error(
        "CUDA DF-RHF analytic forces with discarded overlap modes are unsupported");
  }
  std::vector<double> ortho(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  auto diag_fock = [&](const std::vector<double>& f, std::vector<double>& c,
                       std::vector<double>& eps) {
    diag_fock_polished_host(f, ortho, nbf, n_mo, n_occ, c, eps, plan);
  };
  auto build_d = [&](const std::vector<double>& c, std::vector<double>& c_occ,
                     std::vector<double>& d) {
    c_occ.assign(nbf * n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) c_occ[mu * n_occ + i] = c[mu * n_mo + i];
    }
    d.assign(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
  };

  std::vector<double> c_mo, eps, c_occ, d_hf;
  std::vector<double> j_host(nbf_sq, 0.0), k_host(nbf_sq, 0.0), fock(nbf_sq, 0.0);
  UnwindStreamDrainGuard host_drain(stream);
  CorrDeviceBuffer<double> d_dens(nbf_sq);
  CorrDeviceBuffer<double> d_cocc(nbf * n_occ);
  CorrDeviceBuffer<double> d_aux_q(naux);
  CorrDeviceBuffer<double> d_jmat(nbf_sq);
  CorrDeviceBuffer<double> d_kmat(nbf_sq);
  // Batched half-exchange H[p, i, nu] = sum_mu C_occ[mu, i] B_ao[p, mu, nu] -> [naux*n_occ, nbf].
  CorrDeviceBuffer<double> d_half_k(naux * n_occ * nbf);
  UnwindStreamDrainGuard dev_drain(stream);
  if (!options.initial_density.empty()) {
    if (options.initial_density.size() != nbf_sq) {
      throw std::invalid_argument("CUDA F12 correction warm-start initial_density size mismatch");
    }
    copy_h2d(d_dens.data(), options.initial_density, stream);
    gpu_rm_gemv(handle, false, naux, nbf_sq, 2.0, d_b_ao.data(), d_dens.data(), 0.0,
                d_aux_q.data());
    gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0, d_jmat.data());
    // Compute K_0 = sum_p B_p D_0 B_p on device via batched GEMM.
    CorrDeviceBuffer<double> d_tmp_bd(naux * nbf_sq);
    CorrDeviceBuffer<double> d_tmp_bdb(naux * nbf_sq);
    CorrDeviceBuffer<double> d_ones(make_device_ones(naux, stream));
    const long long sq_stride = static_cast<long long>(nbf_sq);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_b_ao.data(), sq_stride,
                        d_dens.data(), 0, 0.0, d_tmp_bd.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp_bd.data(), sq_stride,
                        d_b_ao.data(), sq_stride, 0.0, d_tmp_bdb.data(), sq_stride, naux);
    gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_tmp_bdb.data(), d_ones.data(), 0.0,
                d_kmat.data());
    copy_d2h_sync(j_host, d_jmat.data(), stream);
    copy_d2h_sync(k_host, d_kmat.data(), stream);
    for (std::size_t idx = 0; idx < nbf_sq; ++idx)
      fock[idx] = hcore[idx] + j_host[idx] - k_host[idx];
    diag_fock(fock, c_mo, eps);
    build_d(c_mo, c_occ, d_hf);
  } else {
    diag_fock(hcore, c_mo, eps);
    build_d(c_mo, c_occ, d_hf);
  }

  constexpr std::size_t kMaxDiis = 8;
  constexpr std::size_t kMaxStabilityRestarts = 6;
  std::size_t scf_iters = 0;
  double final_energy = 0.0;
  std::vector<double> b_mo(naux * n_mo * n_mo, 0.0);
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::size_t stability_restarts = 0;
  const long long sq_stride = static_cast<long long>(nbf_sq);
  const long long occ_stride = static_cast<long long>(n_occ * nbf);
  CorrDeviceBuffer<double> d_half_mo(naux * nbf * n_mo);
  CorrDeviceBuffer<double> d_b_mo(naux * n_mo * n_mo);

  for (std::size_t stab_attempt = 0;; ++stab_attempt) {
    const std::vector<double> d_start_save = d_hf;
    const std::vector<double> cocc_start_save = c_occ;
    const std::vector<double> cmo_start_save = c_mo;
    const std::vector<double> eps_start_save = eps;
    bool converged = false;
    // Retry schedule: 0.0 = pure regularized DIIS, 0.3 / 0.8 = shifted-DIIS (virtual level
    // shift with Pulay DIIS active, released once comm < 5e-3), -1.0 = 12-iter 0.5-damping
    // warmup followed by pure regularized DIIS.
    constexpr double kRetryShifts[] = {0.0, 0.3, 0.8, -1.0};
    double last_de = 0.0, last_comm = 0.0, last_d_diff = -1.0;
    std::size_t last_iter = 0;

    for (double init_shift : kRetryShifts) {
      if (init_shift != 0.0) {
        d_hf = d_start_save;
        c_occ = cocc_start_save;
        c_mo = cmo_start_save;
        eps = eps_start_save;
      }
      double cur_shift = (init_shift > 0.0) ? init_shift : 0.0;
      const bool use_damp_warmup = (init_shift < 0.0);
      const std::size_t max_iters = (init_shift == 0.0)
                                        ? options.scf_max_iterations
                                        : std::max<std::size_t>(options.scf_max_iterations, 256);
      std::vector<std::vector<double>> diis_f, diis_e;
      std::vector<double> prev_fock;
      double prev_e = std::numeric_limits<double>::quiet_NaN();

      for (std::size_t iter = 1; iter <= max_iters; ++iter) {
        copy_h2d(d_dens.data(), d_hf, stream);
        copy_h2d(d_cocc.data(), c_occ, stream);
        // J = B^T (2 * B * D) on GPU.
        gpu_rm_gemv(handle, false, naux, nbf_sq, 2.0, d_b_ao.data(), d_dens.data(), 0.0,
                    d_aux_q.data());
        gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0,
                    d_jmat.data());
        // K = sum_p (C_occ^T B_p)^T (C_occ^T B_p) in ONE batched GEMM + ONE tall-skinny GEMM!
        gpu_rm_gemm_batched(handle, true, false, n_occ, nbf, nbf, 1.0, d_cocc.data(), 0,
                            d_b_ao.data(), sq_stride, 0.0, d_half_k.data(), occ_stride, naux);
        gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ, 1.0, d_half_k.data(),
                    d_half_k.data(), 0.0, d_kmat.data());
        copy_d2h_sync(j_host, d_jmat.data(), stream);
        copy_d2h_sync(k_host, d_kmat.data(), stream);

        long double elec = 0.0L;
        for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
          fock[idx] = hcore[idx] + j_host[idx] - k_host[idx];
          elec += static_cast<long double>(d_hf[idx]) *
                  (static_cast<long double>(hcore[idx]) + static_cast<long double>(fock[idx]));
        }
        const double energy =
            static_cast<double>(static_cast<long double>(nuclear_repulsion) + elec);

        // Orthonormal commutator error S^{-1/2} (F D S - S D F) S^{-1/2} via MO orbital gradient.
        std::vector<double> err =
            build_orthonormal_commutator_mo(fock, c_mo, sym_sqrt, nbf, n_mo, n_occ, plan);
        double comm = 0.0;
        const bool comm_finite = core::finite_max_abs(err, comm);
        if (!comm_finite) comm = std::numeric_limits<double>::infinity();
        const double de = std::isfinite(prev_e) ? std::abs(energy - prev_e) : 1.0;
        prev_e = energy;
        last_iter = iter;
        last_de = de;
        last_comm = comm;

        if (cur_shift > 0.0 && comm < 5.0e-3) {
          // Smoothly release virtual level-shift and polish with pure unshifted DIIS.
          cur_shift = 0.0;
          diis_f.clear();
          diis_e.clear();
        }

        if (iter > 1 && cur_shift == 0.0 && de < options.scf_energy_tolerance &&
            comm < options.scf_commutator_tolerance) {
          std::vector<double> c_cand, eps_cand, c_occ_cand, d_cand;
          diag_fock(fock, c_cand, eps_cand);
          build_d(c_cand, c_occ_cand, d_cand);
          double max_d_diff = 0.0;
          bool d_diff_finite = true;
          for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
            d_diff_finite &= core::update_finite_max_abs(max_d_diff, d_cand[idx] - d_hf[idx]);
          }
          if (!d_diff_finite) max_d_diff = std::numeric_limits<double>::infinity();
          last_d_diff = max_d_diff;
          const double aufbau_tol = std::max(1.0e-9, 10.0 * options.scf_commutator_tolerance);
          if (std::isfinite(max_d_diff) && max_d_diff <= aufbau_tol) {
            c_mo = std::move(c_cand);
            eps = std::move(eps_cand);
            c_occ = std::move(c_occ_cand);
            d_hf = std::move(d_cand);
            scf_iters += iter;
            final_energy = energy;
            converged = true;
            break;
          }
        }

        std::vector<double> f_use = fock;
        if (use_damp_warmup && iter <= 12) {
          if (!prev_fock.empty()) {
            for (std::size_t k = 0; k < nbf_sq; ++k) f_use[k] = 0.5 * fock[k] + 0.5 * prev_fock[k];
          }
          prev_fock = f_use;
        } else {
          if (diis_f.size() == kMaxDiis) {
            diis_f.erase(diis_f.begin());
            diis_e.erase(diis_e.begin());
          }
          diis_f.push_back(fock);
          diis_e.push_back(std::move(err));
          std::vector<double> w_diis;
          if (solve_regularized_diis_weights(diis_e, w_diis, [&]() {
                diis_f.erase(diis_f.begin());
                diis_e.erase(diis_e.begin());
              })) {
            std::fill(f_use.begin(), f_use.end(), 0.0);
            for (std::size_t i = 0; i < w_diis.size(); ++i) {
              for (std::size_t k = 0; k < nbf_sq; ++k) f_use[k] += w_diis[i] * diis_f[i][k];
            }
          }
          if (cur_shift > 0.0) {
            // Shifted-DIIS: apply virtual level-shift to extrapolated Fock matrix.
            std::vector<double> sd(nbf_sq, 0.0), sds(nbf_sq, 0.0);
            tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, overlap.data(), d_hf.data(), sd.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, sd.data(), overlap.data(), sds.data(), 1.0,
                             0.0, plan);
            for (std::size_t k = 0; k < nbf_sq; ++k) {
              f_use[k] += cur_shift * (overlap[k] - sds[k]);
            }
          }
        }
        diag_fock(f_use, c_mo, eps);
        build_d(c_mo, c_occ, d_hf);
      }
      if (converged) break;
    }
    if (!converged) {
      throw std::runtime_error(format_scf_nonconv_msg("closed-shell CUDA DF-RHF failed to converge",
                                                      last_iter, last_de, last_comm, last_d_diff));
    }

    // Batched MO transform B_mo[p] = C_mo^T B_ao[p] C_mo on GPU!
    const auto d_cmo = upload_host_vec(c_mo, stream);
    gpu_rm_gemm_batched(handle, false, false, nbf, n_mo, nbf, 1.0, d_b_ao.data(), sq_stride,
                        d_cmo.data(), 0, 0.0, d_half_mo.data(), static_cast<long long>(nbf * n_mo),
                        naux);
    gpu_rm_gemm_batched(handle, true, false, n_mo, n_mo, nbf, 1.0, d_cmo.data(), 0,
                        d_half_mo.data(), static_cast<long long>(nbf * n_mo), 0.0, d_b_mo.data(),
                        static_cast<long long>(n_mo * n_mo), naux);
    copy_d2h_sync(b_mo, d_b_mo.data(), stream);

    if (!options.enforce_internal_stability) {
      break;
    }
    scf::UhfStabilityOptions stab_opts = options.stability_options;
    stab_opts.linalg_plan = plan;
    const auto stab = scf::check_df_rhf_internal_stability(naux, n_mo, n_occ, eps, b_mo, stab_opts);
    internal_stability = stab;
    stability_restarts = stab_attempt;
    if (stab.status != scf::OrbitalStabilityStatus::Unstable ||
        stab_attempt >= kMaxStabilityRestarts || stab.lowest_eigenvector.empty()) {
      break;
    }
    auto eval_rhf_cuda_energy = [&](const std::vector<double>& c_try) {
      std::vector<double> co_t, d_t;
      build_d(c_try, co_t, d_t);
      copy_h2d(d_dens.data(), d_t, stream);
      copy_h2d(d_cocc.data(), co_t, stream);
      gpu_rm_gemv(handle, false, naux, nbf_sq, 2.0, d_b_ao.data(), d_dens.data(), 0.0,
                  d_aux_q.data());
      gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0,
                  d_jmat.data());
      gpu_rm_gemm_batched(handle, true, false, n_occ, nbf, nbf, 1.0, d_cocc.data(), 0,
                          d_b_ao.data(), sq_stride, 0.0, d_half_k.data(), occ_stride, naux);
      gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ, 1.0, d_half_k.data(),
                  d_half_k.data(), 0.0, d_kmat.data());
      copy_d2h_sync(j_host, d_jmat.data(), stream);
      copy_d2h_sync(k_host, d_kmat.data(), stream);
      double el = 0.0;
      for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
        el += d_t[idx] * (2.0 * hcore[idx] + j_host[idx] - k_host[idx]);
      }
      return nuclear_repulsion + el;
    };
    bool stepped_down = false;
    for (double step : {0.35, 0.15, 0.05}) {
      auto c_rot = scf::rotate_mo_coefficients_orthogonal(c_mo, nbf, n_mo, n_occ,
                                                          stab.lowest_eigenvector, step, plan);
      if (eval_rhf_cuda_energy(c_rot) < final_energy - 1.0e-12) {
        c_mo = std::move(c_rot);
        build_d(c_mo, c_occ, d_hf);
        stepped_down = true;
        break;
      }
    }
    if (!stepped_down) {
      break;
    }
  }

  GpuDfRhfState out;
  out.hf_energy = final_energy;
  out.nbf = nbf;
  out.n_mo = n_mo;
  out.n_occ = n_occ;
  out.naux = naux;
  out.scf_iterations = scf_iters;
  out.stability_restarts = stability_restarts;
  out.internal_stability = internal_stability;
  out.metric_relative_threshold = options.metric_relative_threshold;
  out.c_mo = std::move(c_mo);
  out.eps = std::move(eps);
  out.d_hf = std::move(d_hf);
  out.b_mo = std::move(b_mo);

  if (options.compute_forces) {
    const std::size_t ncoord = obs_system.atoms.size() * 3;
    std::vector<double> grad(nuclear_repulsion_deriv.begin(), nuclear_repulsion_deriv.end());
    std::vector<double> c_occ_eps(nbf * n_occ, 0.0), w_hf(nbf_sq, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        c_occ_eps[mu * n_occ + i] = out.c_mo[mu * n_mo + i] * out.eps[i];
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ_eps.data(), c_occ.data(), w_hf.data(), 1.0,
                     0.0, plan);
    for (std::size_t c = 0; c < ncoord; ++c) {
      const double* dh = hcore_deriv.data() + c * nbf_sq;
      const double* ds = overlap_deriv.data() + c * nbf_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) acc += 2.0 * (out.d_hf[k] * dh[k] - w_hf[k] * ds[k]);
      grad[c] += acc;
    }
    // Build Y_hf[p] = 4 * q[p] * D - 2 * D B_p D on GPU!
    copy_h2d(d_dens.data(), out.d_hf, stream);
    gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_dens.data(), 0.0,
                d_aux_q.data());
    std::vector<double> q_hf(naux, 0.0);
    copy_d2h_sync(q_hf, d_aux_q.data(), stream);
    CorrDeviceBuffer<double> d_db(naux * nbf_sq);
    CorrDeviceBuffer<double> d_dbd(naux * nbf_sq);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_dens.data(), 0, d_b_ao.data(),
                        sq_stride, 0.0, d_db.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_db.data(), sq_stride,
                        d_dens.data(), 0, 0.0, d_dbd.data(), sq_stride, naux);
    std::vector<double> y_hf(naux * nbf_sq, 0.0);
    copy_d2h_sync(y_hf, d_dbd.data(), stream);
    for (std::size_t p = 0; p < naux; ++p) {
      const double coeff = 4.0 * q_hf[p];
      double* yp = y_hf.data() + p * nbf_sq;
      for (std::size_t k = 0; k < nbf_sq; ++k) yp[k] = coeff * out.d_hf[k] - 2.0 * yp[k];
    }
    accumulate_df_b_derivative_gpu(obs_system, df_aux_system, y_hf, df.three_center, df.metric,
                                   j_spec, options.metric_relative_threshold, nbf, grad, plan);
    out.hf_forces.resize(ncoord);
    for (std::size_t c = 0; c < ncoord; ++c) out.hf_forces[c] = -grad[c];
  }
  return out;
}

struct GpuDfMp2CorrResult {
  double corr_energy{0.0};
  std::vector<double> corr_forces;
};

std::vector<std::size_t> resolve_cuda_correction_frozen_indices(
    const core::System& obs_system, std::span<const double> overlap, std::span<const double> c_mo,
    std::span<const double> eps, std::size_t n_occ,
    const std::vector<std::size_t>& explicit_indices, std::size_t n_frozen_count,
    const std::optional<F12FrozenCorePolicy>& policy_opt, bool use_shell_char, double min_gap_eh,
    const tensor::CpuLinalgPlan& plan, const char* spin_label) {
  if (!explicit_indices.empty()) {
    std::vector<std::size_t> sorted = explicit_indices;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t k = 0; k < sorted.size(); ++k) {
      if (sorted[k] >= n_occ) {
        throw std::invalid_argument("explicit frozen orbital index out of occupied range");
      }
      if (k > 0 && sorted[k] == sorted[k - 1]) {
        throw std::invalid_argument("duplicate explicit frozen orbital index");
      }
    }
    bool prefix = true;
    for (std::size_t k = 0; k < sorted.size(); ++k) {
      if (sorted[k] != k) prefix = false;
    }
    if (prefix && min_gap_eh > 0.0) {
      (void)check_frozen_core_shell_gap_cpu(eps, sorted.size(), n_occ, min_gap_eh, true,
                                            spin_label);
    } else if (min_gap_eh > 0.0 && !sorted.empty()) {
      std::vector<bool> is_frz(n_occ, false);
      for (std::size_t f : sorted) is_frz[f] = true;
      for (std::size_t f : sorted) {
        for (std::size_t a = 0; a < n_occ; ++a) {
          if (is_frz[a]) continue;
          const double gap = std::abs(eps[a] - eps[f]);
          if (!std::isfinite(gap) || gap < min_gap_eh) {
            throw std::invalid_argument(
                "explicit frozen-core selection splits a near-degenerate shell");
          }
        }
      }
    }
    return sorted;
  }
  if (policy_opt.has_value()) {
    if (use_shell_char) {
      return select_frozen_core_orbitals_cpu(obs_system, overlap, c_mo, eps, n_occ, *policy_opt,
                                             min_gap_eh, plan, spin_label, /*allow_empty=*/true)
          .frozen_indices;
    }
    n_frozen_count = f12_frozen_core_orbitals_for_system(obs_system, *policy_opt);
  }
  if (n_frozen_count > n_occ) {
    throw std::invalid_argument("n_frozen exceeds occupied orbital count");
  }
  if (n_frozen_count > 0 && min_gap_eh > 0.0) {
    (void)check_frozen_core_shell_gap_cpu(eps, n_frozen_count, n_occ, min_gap_eh, true, spin_label);
  }
  std::vector<std::size_t> prefix(n_frozen_count, 0);
  for (std::size_t i = 0; i < n_frozen_count; ++i) prefix[i] = i;
  return prefix;
}

std::vector<double> build_corr_b_mo_gpu(const tensor::CudaDenseOperations& ops, cudaStream_t stream,
                                        const CorrDeviceBuffer<double>& d_b_ao_corr,
                                        const std::vector<double>& c_mo, std::size_t naux_corr,
                                        std::size_t nbf, std::size_t n_mo) {
  UnwindStreamDrainGuard drain(stream);
  const auto d_cmo = upload_host_vec(c_mo, stream);
  CorrDeviceBuffer<double> d_half(naux_corr * nbf * n_mo);
  CorrDeviceBuffer<double> d_b_mo(naux_corr * n_mo * n_mo);
  gpu_rm_gemm_batched(ops, false, false, nbf, n_mo, nbf, 1.0, d_b_ao_corr.data(),
                      static_cast<long long>(nbf * nbf), d_cmo.data(), 0, 0.0, d_half.data(),
                      static_cast<long long>(nbf * n_mo), naux_corr);
  gpu_rm_gemm_batched(ops, true, false, n_mo, n_mo, nbf, 1.0, d_cmo.data(), 0, d_half.data(),
                      static_cast<long long>(nbf * n_mo), 0.0, d_b_mo.data(),
                      static_cast<long long>(n_mo * n_mo), naux_corr);
  std::vector<double> b_mo(naux_corr * n_mo * n_mo, 0.0);
  copy_d2h_sync(b_mo, d_b_mo.data(), stream);
  return b_mo;
}

// Evaluate frozen-core DF-MP2 energy + analytic nuclear forces using device-resident cuBLAS
// pair contractions and device-resident Paige-Saunders preconditioned MINRES CPHF (#3531, #3588).
GpuDfMp2CorrResult evaluate_frozen_core_df_mp2_cuda(
    const tensor::CudaDenseOperations& handle, cudaStream_t stream, const core::System& obs_system,
    const core::System& jk_aux_system, const core::System& corr_aux_system,
    const GpuDfRhfState& ref, const integrals::DensityFittingIntegralData& df_jk,
    const integrals::DensityFittingMetricFactor& j_spec_jk, const CorrDeviceBuffer<double>& d_b_ao,
    const integrals::DensityFittingIntegralData& df_corr,
    const integrals::DensityFittingMetricFactor& j_spec_corr, const std::vector<double>& b_mo_corr,
    bool separate_jk_corr, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore_deriv, const std::vector<std::size_t>& frozen_occ,
    bool compute_forces, const tensor::CpuLinalgPlan& plan) {
  std::vector<bool> is_frozen(ref.n_occ, false);
  for (std::size_t f : frozen_occ) {
    if (f >= ref.n_occ) {
      throw std::invalid_argument("CUDA DF-MP2 frozen orbital index out of range");
    }
    if (is_frozen[f]) {
      throw std::invalid_argument("CUDA DF-MP2 duplicate frozen orbital index");
    }
    is_frozen[f] = true;
  }
  std::vector<std::size_t> active_occ;
  active_occ.reserve(ref.n_occ);
  for (std::size_t i = 0; i < ref.n_occ; ++i) {
    if (!is_frozen[i]) active_occ.push_back(i);
  }
  if (active_occ.empty()) {
    throw std::invalid_argument("CUDA DF-MP2 frozen-core selection leaves zero active orbitals");
  }
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_act = active_occ.size();
  const std::size_t n_vir = n_mo - n_occ;
  const std::size_t naux_jk = ref.naux;
  const std::size_t naux_corr = df_corr.naux;
  const std::size_t av = n_act * n_vir;
  const std::size_t vv = n_vir * n_vir;

  std::vector<double> b_av(naux_corr * av, 0.0);
  for (std::size_t p = 0; p < naux_corr; ++p) {
    const double* bp = b_mo_corr.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_act; ++i) {
      const std::size_t oi = active_occ[i];
      for (std::size_t a = 0; a < n_vir; ++a) {
        b_av[(p * n_act + i) * n_vir + a] = bp[oi * n_mo + (n_occ + a)];
      }
    }
  }
  // Compute full active (ia|jb) = B_av^T * B_av [av, av] on GPU in ONE cuBLAS DGEMM!
  UnwindStreamDrainGuard drain(stream);
  const auto d_b_av = upload_host_vec(b_av, stream);
  CorrDeviceBuffer<double> d_g_full(av * av);
  gpu_rm_gemm(handle, true, false, av, av, naux_corr, 1.0, d_b_av.data(), d_b_av.data(), 0.0,
              d_g_full.data());
  std::vector<double> g_full(av * av, 0.0);
  copy_d2h_sync(g_full, d_g_full.data(), stream);

  GpuDfMp2CorrResult res;
  if (!compute_forces) {
    double e_mp2 = 0.0;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        const double e_ij = ref.eps[active_occ[i]] + ref.eps[active_occ[j]];
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double gab = g_full[(i * n_vir + a) * av + (j * n_vir + b)];
            const double gba = g_full[(i * n_vir + b) * av + (j * n_vir + a)];
            const double denom = e_ij - ref.eps[n_occ + a] - ref.eps[n_occ + b];
            e_mp2 += (2.0 * gab - gba) * gab / denom;
          }
        }
      }
    }
    res.corr_energy = e_mp2;
    return res;
  }

  // Assemble T2, L2, unrelaxed P2_oo, P2_vv, and M_mo, and compute Gamma_ov = B_av * L2 on GPU!
  std::vector<double> l2_mat(av * av, 0.0);
  std::vector<double> t2_full(n_act * n_act * vv, 0.0);
  std::vector<double> l2_full(n_act * n_act * vv, 0.0);
  double e_mp2 = 0.0;
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = 0; j < n_act; ++j) {
      const double e_ij = ref.eps[active_occ[i]] + ref.eps[active_occ[j]];
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double gab = g_full[(i * n_vir + a) * av + (j * n_vir + b)];
          const double gba = g_full[(i * n_vir + b) * av + (j * n_vir + a)];
          const double denom = e_ij - ref.eps[n_occ + a] - ref.eps[n_occ + b];
          const double t = gab / denom;
          const double l = (2.0 * gab - gba) / denom;
          t2_full[(i * n_act + j) * vv + a * n_vir + b] = t;
          l2_full[(i * n_act + j) * vv + a * n_vir + b] = l;
          l2_mat[(i * n_vir + a) * av + (j * n_vir + b)] = l;
          e_mp2 += l * gab;
        }
      }
    }
  }
  res.corr_energy = e_mp2;

  const auto d_l2_mat = upload_host_vec(l2_mat, stream);
  CorrDeviceBuffer<double> d_gamma_ov(naux_corr * av);
  gpu_rm_gemm(handle, false, false, naux_corr, av, av, 2.0, d_b_av.data(), d_l2_mat.data(), 0.0,
              d_gamma_ov.data());
  std::vector<double> gamma_ov(naux_corr * av, 0.0);
  copy_d2h_sync(gamma_ov, d_gamma_ov.data(), stream);

  std::vector<double> p2(n_mo * n_mo, 0.0);
  if (n_act > 0 && n_vir > 0) {
    std::vector<double> p2_oo(n_act * n_act, 0.0);
    tensor::cpu_gemm('N', 'T', n_act, n_act, n_act * vv, t2_full.data(), l2_full.data(),
                     p2_oo.data(), -2.0, 0.0, plan);
    for (std::size_t i = 0; i < n_act; ++i) {
      const std::size_t oi = active_occ[i];
      for (std::size_t j = 0; j < n_act; ++j) {
        p2[oi * n_mo + active_occ[j]] = p2_oo[i * n_act + j];
      }
    }
    std::vector<double> p2_vv(n_vir * n_vir, 0.0);
    const std::size_t n_pairs = n_act * n_act;
    for (std::size_t ij = 0; ij < n_pairs; ++ij) {
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t2_full.data() + ij * vv,
                       l2_full.data() + ij * vv, p2_vv.data(), 2.0, (ij == 0 ? 0.0 : 1.0), plan);
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        p2[(n_occ + a) * n_mo + (n_occ + b)] = p2_vv[a * n_vir + b];
      }
    }
  }

  // Non-separable Lagrangian M[q, r] via B_mo_corr and Gamma_ov.
  std::vector<double> m_mat(n_mo * n_mo, 0.0);
  std::vector<double> b_qa(n_mo * n_vir, 0.0), b_qi(n_mo * n_act, 0.0);
  std::vector<double> m_q_act(n_mo * n_act, 0.0), m_q_vir(n_mo * n_vir, 0.0);
  for (std::size_t p = 0; p < naux_corr; ++p) {
    const double* bp = b_mo_corr.data() + p * n_mo * n_mo;
    const double* gp = gamma_ov.data() + p * av;
    for (std::size_t q = 0; q < n_mo; ++q) {
      for (std::size_t a = 0; a < n_vir; ++a) b_qa[q * n_vir + a] = bp[q * n_mo + (n_occ + a)];
      for (std::size_t i = 0; i < n_act; ++i) b_qi[q * n_act + i] = bp[q * n_mo + active_occ[i]];
    }
    tensor::cpu_gemm('N', 'T', n_mo, n_act, n_vir, b_qa.data(), gp, m_q_act.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_vir, n_act, b_qi.data(), gp, m_q_vir.data(), 1.0, 0.0, plan);
    for (std::size_t q = 0; q < n_mo; ++q) {
      for (std::size_t i = 0; i < n_act; ++i)
        m_mat[q * n_mo + active_occ[i]] += m_q_act[q * n_act + i];
      for (std::size_t a = 0; a < n_vir; ++a)
        m_mat[q * n_mo + (n_occ + a)] += m_q_vir[q * n_vir + a];
    }
  }
  for (std::size_t f : frozen_occ) {
    for (std::size_t ai : active_occ) {
      const double denom = ref.eps[ai] - ref.eps[f];
      if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
        throw std::runtime_error("degenerate frozen-active orbital gap in CUDA DF-MP2 gradient");
      }
      const double val = m_mat[f * n_mo + ai] / denom;
      p2[f * n_mo + ai] = val;
      p2[ai * n_mo + f] = val;
    }
  }

  // Batched MO-space Fock response G_mo(d_mo) on GPU using JK auxiliary basis (`ref.b_mo`).
  const auto d_b_mo = upload_host_vec(ref.b_mo, stream);
  const auto d_ones = make_device_ones(naux_jk, stream);
  auto build_fock_response_mo_gpu = [&](const std::vector<double>& d_mo) {
    const auto d_dmo = upload_host_vec(d_mo, stream);
    const std::size_t mo_sq = n_mo * n_mo;
    const long long mo_stride = static_cast<long long>(mo_sq);
    CorrDeviceBuffer<double> d_q(naux_jk);
    CorrDeviceBuffer<double> d_g(mo_sq);
    CorrDeviceBuffer<double> d_t1(naux_jk * mo_sq);
    CorrDeviceBuffer<double> d_t2(naux_jk * mo_sq);
    gpu_rm_gemv(handle, false, naux_jk, mo_sq, 2.0, d_b_mo.data(), d_dmo.data(), 0.0, d_q.data());
    gpu_rm_gemv(handle, true, naux_jk, mo_sq, 1.0, d_b_mo.data(), d_q.data(), 0.0, d_g.data());
    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_b_mo.data(), mo_stride,
                        d_dmo.data(), 0, 0.0, d_t1.data(), mo_stride, naux_jk);
    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_t1.data(), mo_stride,
                        d_b_mo.data(), mo_stride, 0.0, d_t2.data(), mo_stride, naux_jk);
    gpu_rm_gemv(handle, true, naux_jk, mo_sq, -1.0, d_t2.data(), d_ones.data(), 1.0, d_g.data());
    std::vector<double> g_mo(mo_sq, 0.0);
    copy_d2h_sync(g_mo, d_g.data(), stream);
    return g_mo;
  };

  const auto g_p2_unrelaxed = build_fock_response_mo_gpu(p2);
  const std::size_t n_ov = n_occ * n_vir;
  std::vector<double> rhs_z(n_ov, 0.0), diag_precond(n_ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const std::size_t oa = n_occ + a;
      rhs_z[i * n_vir + a] = -(2.0 * (m_mat[oa * n_mo + i] - m_mat[i * n_mo + oa]) +
                               2.0 * g_p2_unrelaxed[oa * n_mo + i]);
      const double gap = ref.eps[oa] - ref.eps[i];
      if (!std::isfinite(gap) || std::abs(gap) <= 1.0e-12) {
        throw std::runtime_error("singular HOMO-LUMO gap in CUDA DF-MP2 CPHF Z-vector solve");
      }
      diag_precond[i * n_vir + a] = gap;
    }
  }

  // Extract JK DF MO blocks and solve CPHF Z-vector completely device-resident via MINRES (#3531).
  std::vector<double> b_oo(naux_jk * n_occ * n_occ, 0.0);
  std::vector<double> b_ov_full(naux_jk * n_ov, 0.0);
  std::vector<double> b_vv(naux_jk * vv, 0.0);
  for (std::size_t p = 0; p < naux_jk; ++p) {
    const double* bp = ref.b_mo.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) b_oo[(p * n_occ + i) * n_occ + j] = bp[i * n_mo + j];
      for (std::size_t a = 0; a < n_vir; ++a)
        b_ov_full[(p * n_occ + i) * n_vir + a] = bp[i * n_mo + (n_occ + a)];
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b)
        b_vv[(p * n_vir + a) * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
    }
  }

  CudaCphfMinresBackend minres_backend(handle, stream, n_occ, n_vir, naux_jk, diag_precond, b_oo,
                                       b_ov_full, b_vv);
  response::MinresOptions minres_opts{};
  minres_opts.rtol = 1.0e-12;
  minres_opts.max_iterations = std::max<std::size_t>(128, 4 * n_ov);
  const auto minres_res = response::solve_minres_resident(minres_backend, rhs_z, minres_opts);
  const double true_res = response::minres_true_residual(minres_backend, 2);
  const double rhs_norm = minres_backend.norm(1);
  if (!minres_res.converged() || !std::isfinite(true_res) ||
      true_res > 1.0e-9 * std::max(1.0, rhs_norm)) {
    throw std::runtime_error(
        std::string("CUDA preconditioned MINRES CPHF failed residual gate: status=") +
        response::minres_status_name(minres_res.status) + " res=" + std::to_string(true_res));
  }
  std::vector<double> z_sol(n_ov, 0.0);
  minres_backend.download(0, z_sol);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double val = 0.5 * z_sol[i * n_vir + a];
      p2[i * n_mo + (n_occ + a)] = val;
      p2[(n_occ + a) * n_mo + i] = val;
    }
  }

  const auto g_p2_relaxed = build_fock_response_mo_gpu(p2);
  std::vector<double> w2_mo(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_mo; ++p) {
    for (std::size_t q = 0; q < n_mo; ++q) {
      double val = 0.5 * (m_mat[p * n_mo + q] + m_mat[q * n_mo + p]) +
                   0.5 * (ref.eps[p] + ref.eps[q]) * p2[p * n_mo + q];
      if (p < n_occ && q < n_occ) {
        val += g_p2_relaxed[p * n_mo + q];
      } else if ((p < n_occ) != (q < n_occ)) {
        val += 0.5 * g_p2_relaxed[p * n_mo + q];
      }
      w2_mo[p * n_mo + q] = val;
    }
  }

  auto mo_to_ao = [&](const std::vector<double>& x_mo) {
    std::vector<double> tmp(nbf * n_mo, 0.0), x_ao(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ref.c_mo.data(), x_mo.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp.data(), ref.c_mo.data(), x_ao.data(), 1.0, 0.0,
                     plan);
    return x_ao;
  };
  const auto p2_ao = mo_to_ao(p2);
  const auto w2_ao = mo_to_ao(w2_mo);

  const std::size_t ncoord = obs_system.atoms.size() * 3;
  std::vector<double> grad(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) {
    const double* dh = hcore_deriv.data() + c * nbf_sq;
    const double* ds = overlap_deriv.data() + c * nbf_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) acc += p2_ao[k] * dh[k] - w2_ao[k] * ds[k];
    grad[c] += acc;
  }

  // Batched GPU assembly of separable (JKFit) + non-separable (RIFIT) DF B-derivative weights!
  const auto d_dhf = upload_host_vec(ref.d_hf, stream);
  const auto d_p2ao = upload_host_vec(p2_ao, stream);
  CorrDeviceBuffer<double> d_qd(naux_jk), d_qp2(naux_jk);
  gpu_rm_gemv(handle, false, naux_jk, nbf_sq, 1.0, d_b_ao.data(), d_dhf.data(), 0.0, d_qd.data());
  gpu_rm_gemv(handle, false, naux_jk, nbf_sq, 1.0, d_b_ao.data(), d_p2ao.data(), 0.0, d_qp2.data());
  std::vector<double> q_d(naux_jk, 0.0), q_p2(naux_jk, 0.0);
  copy_d2h_sync(q_d, d_qd.data(), stream);
  copy_d2h_sync(q_p2, d_qp2.data(), stream);

  std::vector<double> c_act(nbf * n_act, 0.0), c_vir(nbf * n_vir, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_act; ++i)
      c_act[mu * n_act + i] = ref.c_mo[mu * n_mo + active_occ[i]];
    for (std::size_t a = 0; a < n_vir; ++a) c_vir[mu * n_vir + a] = ref.c_mo[mu * n_mo + n_occ + a];
  }
  const auto d_c_act = upload_host_vec(c_act, stream);
  const auto d_c_vir = upload_host_vec(c_vir, stream);

  const long long sq_stride = static_cast<long long>(nbf_sq);
  CorrDeviceBuffer<double> d_db(naux_jk * nbf_sq), d_dbp(naux_jk * nbf_sq);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_dhf.data(), 0, d_b_ao.data(),
                      sq_stride, 0.0, d_db.data(), sq_stride, naux_jk);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_db.data(), sq_stride,
                      d_p2ao.data(), 0, 0.0, d_dbp.data(), sq_stride, naux_jk);

  CorrDeviceBuffer<double> d_tmp_ga(naux_corr * nbf * n_vir), d_nonsep(naux_corr * nbf_sq);
  gpu_rm_gemm_batched(handle, false, false, nbf, n_vir, n_act, 1.0, d_c_act.data(), 0,
                      d_gamma_ov.data(), static_cast<long long>(av), 0.0, d_tmp_ga.data(),
                      static_cast<long long>(nbf * n_vir), naux_corr);
  gpu_rm_gemm_batched(handle, false, true, nbf, nbf, n_vir, 1.0, d_tmp_ga.data(),
                      static_cast<long long>(nbf * n_vir), d_c_vir.data(), 0, 0.0, d_nonsep.data(),
                      sq_stride, naux_corr);

  std::vector<double> dbp_host(naux_jk * nbf_sq, 0.0), nonsep_host(naux_corr * nbf_sq, 0.0);
  copy_d2h_sync(dbp_host, d_dbp.data(), stream);
  copy_d2h_sync(nonsep_host, d_nonsep.data(), stream);

  if (!separate_jk_corr) {
    std::vector<double> y_mp2(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double c1 = 2.0 * q_d[p];
      const double c2 = 2.0 * q_p2[p];
      const double* dbp = dbp_host.data() + p * nbf_sq;
      const double* nsp = nonsep_host.data() + p * nbf_sq;
      double* yp = y_mp2.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_ao[k] + c2 * ref.d_hf[k] - (dbp[k] + dbp[kt]) + (nsp[k] + nsp[kt]);
        }
      }
    }
    accumulate_df_b_derivative_gpu(obs_system, jk_aux_system, y_mp2, df_jk.three_center,
                                   df_jk.metric, j_spec_jk, ref.metric_relative_threshold, nbf,
                                   grad, plan);
  } else {
    std::vector<double> y_sep(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double c1 = 2.0 * q_d[p];
      const double c2 = 2.0 * q_p2[p];
      const double* dbp = dbp_host.data() + p * nbf_sq;
      double* yp = y_sep.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_ao[k] + c2 * ref.d_hf[k] - (dbp[k] + dbp[kt]);
        }
      }
    }
    accumulate_df_b_derivative_gpu(obs_system, jk_aux_system, y_sep, df_jk.three_center,
                                   df_jk.metric, j_spec_jk, ref.metric_relative_threshold, nbf,
                                   grad, plan);

    std::vector<double> y_nonsep(naux_corr * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_corr; ++p) {
      const double* nsp = nonsep_host.data() + p * nbf_sq;
      double* yp = y_nonsep.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = nsp[k] + nsp[kt];
        }
      }
    }
    accumulate_df_b_derivative_gpu(obs_system, corr_aux_system, y_nonsep, df_corr.three_center,
                                   df_corr.metric, j_spec_corr, ref.metric_relative_threshold, nbf,
                                   grad, plan);
  }

  res.corr_forces.resize(ncoord);
  for (std::size_t c = 0; c < ncoord; ++c) res.corr_forces[c] = -grad[c];
  return res;
}

struct GpuDfUhfState {
  double hf_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t naux{0};
  std::size_t scf_iterations{0};
  double metric_relative_threshold{1.0e-10};
  std::vector<double> c_alpha;
  std::vector<double> c_beta;
  std::vector<double> eps_alpha;
  std::vector<double> eps_beta;
  std::vector<double> d_alpha;
  std::vector<double> d_beta;
  std::vector<double> b_mo_alpha;
  std::vector<double> b_mo_beta;
  std::vector<double> hf_forces;
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
};

// Solve open-shell DF-UHF on GPU with optional alpha/beta density warm-start using
// device-resident B_ao [naux, nbf*nbf] and batched cuBLAS J/K builds (#3588 2.3).
GpuDfUhfState solve_open_shell_df_uhf_cuda(
    const tensor::CudaDenseOperations& handle, cudaStream_t stream, const core::System& obs_system,
    const core::System& df_aux_system, const integrals::DensityFittingIntegralData& df,
    const integrals::DensityFittingMetricFactor& j_spec, const CorrDeviceBuffer<double>& d_b_ao,
    std::size_t nbf, double nuclear_repulsion, const std::vector<double>& nuclear_repulsion_deriv,
    const std::vector<double>& overlap, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore, const std::vector<double>& hcore_deriv,
    const F12CorrectionOptions& options) {
  if (obs_system.multiplicity < 1) {
    throw std::invalid_argument("CUDA DF-UMP2 ΔCV/ΔSR driver requires multiplicity >= 1");
  }
  int ionic_sum = 0;
  for (const auto& atom : obs_system.atoms) ionic_sum += atom.ionic_charge();
  const int n_elec =
      obs_system.electron_count > 0 ? obs_system.electron_count : (ionic_sum - obs_system.charge);
  const int n_unpaired = obs_system.multiplicity - 1;
  if (n_elec <= 0 || n_unpaired < 0 || n_unpaired > n_elec || ((n_elec - n_unpaired) % 2) != 0) {
    throw std::invalid_argument("inconsistent electron count and multiplicity for CUDA DF-UHF");
  }
  const std::size_t n_occ_a = static_cast<std::size_t>((n_elec + n_unpaired) / 2);
  const std::size_t n_occ_b = static_cast<std::size_t>((n_elec - n_unpaired) / 2);
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  const auto& plan = options.linalg_plan;

  std::vector<double> s_sym(nbf_sq, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      s_sym[i * nbf + j] = 0.5 * (overlap[i * nbf + j] + overlap[j * nbf + i]);
    }
  }
  const auto s_eig = tensor::cpu_symmetric_eigen(std::move(s_sym), nbf, plan);
  std::vector<std::size_t> kept;
  std::vector<double> scaled_s_pos(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] <= 1.0e-10) continue;
    kept.push_back(k);
    const double wp = std::sqrt(s_eig.values[k]);
    for (std::size_t i = 0; i < nbf; ++i)
      scaled_s_pos[i * nbf + k] = s_eig.vectors[i * nbf + k] * wp;
  }
  std::vector<double> sym_sqrt(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, scaled_s_pos.data(), s_eig.vectors.data(),
                   sym_sqrt.data(), 1.0, 0.0, plan);
  const std::size_t n_mo = kept.size();
  if (n_mo <= n_occ_a) {
    throw std::invalid_argument("insufficient virtual orbitals in CUDA DF-UHF reference");
  }
  if (options.compute_forces && n_mo < nbf) {
    throw std::runtime_error(
        "CUDA DF-UHF analytic forces with discarded overlap modes are unsupported");
  }
  std::vector<double> ortho(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  auto diag_fock = [&](const std::vector<double>& f, std::size_t n_occ_s, std::vector<double>& c,
                       std::vector<double>& eps) {
    diag_fock_polished_host(f, ortho, nbf, n_mo, n_occ_s, c, eps, plan);
  };
  auto build_d = [&](const std::vector<double>& c, std::size_t n_occ_s, std::vector<double>& c_occ,
                     std::vector<double>& d) {
    c_occ.assign(nbf * n_occ_s, 0.0);
    d.assign(nbf_sq, 0.0);
    if (n_occ_s == 0) return;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) c_occ[mu * n_occ_s + i] = c[mu * n_mo + i];
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
  };
  auto build_comm = [&](const std::vector<double>& f, const std::vector<double>& c,
                        std::size_t n_occ_s) {
    return build_orthonormal_commutator_mo(f, c, sym_sqrt, nbf, n_mo, n_occ_s, plan);
  };

  std::vector<double> c_a, c_b, eps_a, eps_b, c_occ_a, c_occ_b, d_a, d_b;
  std::vector<double> d_tot(nbf_sq, 0.0), j_host(nbf_sq, 0.0);
  std::vector<double> ka_host(nbf_sq, 0.0), kb_host(nbf_sq, 0.0);
  std::vector<double> fa(nbf_sq, 0.0), fb(nbf_sq, 0.0);
  UnwindStreamDrainGuard host_drain(stream);
  CorrDeviceBuffer<double> d_dtot(nbf_sq);
  CorrDeviceBuffer<double> d_cocc_a(nbf * n_occ_a);
  CorrDeviceBuffer<double> d_cocc_b(nbf * n_occ_b);
  CorrDeviceBuffer<double> d_aux_q(naux);
  CorrDeviceBuffer<double> d_jmat(nbf_sq);
  CorrDeviceBuffer<double> d_ka(nbf_sq);
  CorrDeviceBuffer<double> d_kb(nbf_sq);
  CorrDeviceBuffer<double> d_half_ka(naux * n_occ_a * nbf);
  CorrDeviceBuffer<double> d_half_kb(naux * n_occ_b * nbf);
  UnwindStreamDrainGuard dev_drain(stream);
  const long long sq_stride = static_cast<long long>(nbf_sq);

  if (!options.initial_density_alpha.empty() && !options.initial_density_beta.empty()) {
    if (options.initial_density_alpha.size() != nbf_sq ||
        options.initial_density_beta.size() != nbf_sq) {
      throw std::invalid_argument("CUDA F12 correction UHF warm-start density size mismatch");
    }
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      d_tot[k] = options.initial_density_alpha[k] + options.initial_density_beta[k];
    }
    copy_h2d(d_dtot.data(), d_tot, stream);
    gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_dtot.data(), 0.0,
                d_aux_q.data());
    gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0, d_jmat.data());

    const auto d_da0 = upload_host_vec(options.initial_density_alpha, stream);
    const auto d_db0 = upload_host_vec(options.initial_density_beta, stream);
    const auto d_ones = make_device_ones(naux, stream);
    CorrDeviceBuffer<double> d_tmp1(naux * nbf_sq);
    CorrDeviceBuffer<double> d_tmp2(naux * nbf_sq);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_b_ao.data(), sq_stride,
                        d_da0.data(), 0, 0.0, d_tmp1.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp1.data(), sq_stride,
                        d_b_ao.data(), sq_stride, 0.0, d_tmp2.data(), sq_stride, naux);
    gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_tmp2.data(), d_ones.data(), 0.0, d_ka.data());

    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_b_ao.data(), sq_stride,
                        d_db0.data(), 0, 0.0, d_tmp1.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp1.data(), sq_stride,
                        d_b_ao.data(), sq_stride, 0.0, d_tmp2.data(), sq_stride, naux);
    gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_tmp2.data(), d_ones.data(), 0.0, d_kb.data());

    copy_d2h_sync(j_host, d_jmat.data(), stream);
    copy_d2h_sync(ka_host, d_ka.data(), stream);
    copy_d2h_sync(kb_host, d_kb.data(), stream);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fa[k] = hcore[k] + j_host[k] - ka_host[k];
      fb[k] = hcore[k] + j_host[k] - kb_host[k];
    }
    diag_fock(fa, n_occ_a, c_a, eps_a);
    diag_fock(fb, n_occ_b, c_b, eps_b);
    build_d(c_a, n_occ_a, c_occ_a, d_a);
    build_d(c_b, n_occ_b, c_occ_b, d_b);
  } else {
    diag_fock(hcore, n_occ_a, c_a, eps_a);
    c_b = c_a;
    eps_b = eps_a;
    build_d(c_a, n_occ_a, c_occ_a, d_a);
    build_d(c_b, n_occ_b, c_occ_b, d_b);
  }

  constexpr std::size_t kMaxDiis = 8;
  constexpr std::size_t kMaxStabilityRestarts = 6;
  std::size_t scf_iters = 0;
  double final_energy = 0.0;
  std::vector<double> b_mo_a, b_mo_b;
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::size_t stability_restarts = 0;
  const long long occ_a_stride = static_cast<long long>(n_occ_a * nbf);
  const long long occ_b_stride = static_cast<long long>(n_occ_b * nbf);

  for (std::size_t stab_attempt = 0;; ++stab_attempt) {
    const std::vector<double> da_save = d_a, db_save = d_b;
    const std::vector<double> coa_save = c_occ_a, cob_save = c_occ_b;
    const std::vector<double> ca_save = c_a, cb_save = c_b;
    const std::vector<double> ea_save = eps_a, eb_save = eps_b;
    bool converged = false;
    constexpr double kRetryShifts[] = {0.0, 0.3, 0.8, -1.0};
    double last_de = 0.0, last_comm = 0.0, last_d_diff = -1.0;
    std::size_t last_iter = 0;

    for (double init_shift : kRetryShifts) {
      if (init_shift != 0.0) {
        d_a = da_save;
        d_b = db_save;
        c_occ_a = coa_save;
        c_occ_b = cob_save;
        c_a = ca_save;
        c_b = cb_save;
        eps_a = ea_save;
        eps_b = eb_save;
      }
      double cur_shift = (init_shift > 0.0) ? init_shift : 0.0;
      const bool use_damp_warmup = (init_shift < 0.0);
      const std::size_t max_iters = (init_shift == 0.0)
                                        ? options.scf_max_iterations
                                        : std::max<std::size_t>(options.scf_max_iterations, 256);
      std::vector<std::vector<double>> diis_fa, diis_fb, diis_e;
      std::vector<double> prev_fa, prev_fb;
      double prev_e = std::numeric_limits<double>::quiet_NaN();

      for (std::size_t iter = 1; iter <= max_iters; ++iter) {
        for (std::size_t k = 0; k < nbf_sq; ++k) d_tot[k] = d_a[k] + d_b[k];
        copy_h2d(d_dtot.data(), d_tot, stream);
        gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_dtot.data(), 0.0,
                    d_aux_q.data());
        gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0,
                    d_jmat.data());

        if (n_occ_a > 0) {
          copy_h2d(d_cocc_a.data(), c_occ_a, stream);
          gpu_rm_gemm_batched(handle, true, false, n_occ_a, nbf, nbf, 1.0, d_cocc_a.data(), 0,
                              d_b_ao.data(), sq_stride, 0.0, d_half_ka.data(), occ_a_stride, naux);
          gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ_a, 1.0, d_half_ka.data(),
                      d_half_ka.data(), 0.0, d_ka.data());
        } else {
          check_cuda_corr(cudaMemsetAsync(d_ka.data(), 0, nbf_sq * sizeof(double), stream),
                          "cudaMemsetAsync ka");
        }
        if (n_occ_b > 0) {
          copy_h2d(d_cocc_b.data(), c_occ_b, stream);
          gpu_rm_gemm_batched(handle, true, false, n_occ_b, nbf, nbf, 1.0, d_cocc_b.data(), 0,
                              d_b_ao.data(), sq_stride, 0.0, d_half_kb.data(), occ_b_stride, naux);
          gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ_b, 1.0, d_half_kb.data(),
                      d_half_kb.data(), 0.0, d_kb.data());
        } else {
          check_cuda_corr(cudaMemsetAsync(d_kb.data(), 0, nbf_sq * sizeof(double), stream),
                          "cudaMemsetAsync kb");
        }
        copy_d2h_sync(j_host, d_jmat.data(), stream);
        copy_d2h_sync(ka_host, d_ka.data(), stream);
        copy_d2h_sync(kb_host, d_kb.data(), stream);

        long double elec = 0.0L;
        for (std::size_t k = 0; k < nbf_sq; ++k) {
          fa[k] = hcore[k] + j_host[k] - ka_host[k];
          fb[k] = hcore[k] + j_host[k] - kb_host[k];
          elec +=
              0.5L * (static_cast<long double>(d_a[k]) *
                          (static_cast<long double>(hcore[k]) + static_cast<long double>(fa[k])) +
                      static_cast<long double>(d_b[k]) *
                          (static_cast<long double>(hcore[k]) + static_cast<long double>(fb[k])));
        }
        const double energy =
            static_cast<double>(static_cast<long double>(nuclear_repulsion) + elec);

        auto ea_vec = build_comm(fa, c_a, n_occ_a);
        auto eb_vec = build_comm(fb, c_b, n_occ_b);
        double comm = 0.0;
        bool comm_finite = true;
        for (double v : ea_vec) comm_finite &= core::update_finite_max_abs(comm, v);
        for (double v : eb_vec) comm_finite &= core::update_finite_max_abs(comm, v);
        if (!comm_finite) comm = std::numeric_limits<double>::infinity();
        const double de = std::isfinite(prev_e) ? std::abs(energy - prev_e) : 1.0;
        prev_e = energy;
        last_iter = iter;
        last_de = de;
        last_comm = comm;

        if (cur_shift > 0.0 && comm < 5.0e-3) {
          cur_shift = 0.0;
          diis_fa.clear();
          diis_fb.clear();
          diis_e.clear();
        }

        if (iter > 1 && cur_shift == 0.0 && de < options.scf_energy_tolerance &&
            comm < options.scf_commutator_tolerance) {
          std::vector<double> ca_c, cb_c, ea_c, eb_c, coa_c, cob_c, da_c, db_c;
          diag_fock(fa, n_occ_a, ca_c, ea_c);
          diag_fock(fb, n_occ_b, cb_c, eb_c);
          build_d(ca_c, n_occ_a, coa_c, da_c);
          build_d(cb_c, n_occ_b, cob_c, db_c);
          double max_d_diff = 0.0;
          bool d_diff_finite = true;
          for (std::size_t k = 0; k < nbf_sq; ++k) {
            d_diff_finite &= core::update_finite_max_abs(max_d_diff, da_c[k] - d_a[k]);
            d_diff_finite &= core::update_finite_max_abs(max_d_diff, db_c[k] - d_b[k]);
          }
          if (!d_diff_finite) max_d_diff = std::numeric_limits<double>::infinity();
          last_d_diff = max_d_diff;
          const double aufbau_tol = std::max(1.0e-9, 10.0 * options.scf_commutator_tolerance);
          if (std::isfinite(max_d_diff) && max_d_diff <= aufbau_tol) {
            c_a = std::move(ca_c);
            c_b = std::move(cb_c);
            eps_a = std::move(ea_c);
            eps_b = std::move(eb_c);
            c_occ_a = std::move(coa_c);
            c_occ_b = std::move(cob_c);
            d_a = std::move(da_c);
            d_b = std::move(db_c);
            scf_iters += iter;
            final_energy = energy;
            converged = true;
            break;
          }
        }

        std::vector<double> fa_use = fa, fb_use = fb;
        if (use_damp_warmup && iter <= 12) {
          if (!prev_fa.empty()) {
            for (std::size_t k = 0; k < nbf_sq; ++k) {
              fa_use[k] = 0.5 * fa[k] + 0.5 * prev_fa[k];
              fb_use[k] = 0.5 * fb[k] + 0.5 * prev_fb[k];
            }
          }
          prev_fa = fa_use;
          prev_fb = fb_use;
        } else {
          std::vector<double> joint_e(2 * nbf_sq, 0.0);
          std::copy(ea_vec.begin(), ea_vec.end(), joint_e.begin());
          std::copy(eb_vec.begin(), eb_vec.end(),
                    joint_e.begin() + static_cast<std::ptrdiff_t>(nbf_sq));
          if (diis_fa.size() == kMaxDiis) {
            diis_fa.erase(diis_fa.begin());
            diis_fb.erase(diis_fb.begin());
            diis_e.erase(diis_e.begin());
          }
          diis_fa.push_back(fa);
          diis_fb.push_back(fb);
          diis_e.push_back(std::move(joint_e));
          std::vector<double> w_diis;
          if (solve_regularized_diis_weights(diis_e, w_diis, [&]() {
                diis_fa.erase(diis_fa.begin());
                diis_fb.erase(diis_fb.begin());
                diis_e.erase(diis_e.begin());
              })) {
            std::fill(fa_use.begin(), fa_use.end(), 0.0);
            std::fill(fb_use.begin(), fb_use.end(), 0.0);
            for (std::size_t i = 0; i < w_diis.size(); ++i) {
              for (std::size_t k = 0; k < nbf_sq; ++k) {
                fa_use[k] += w_diis[i] * diis_fa[i][k];
                fb_use[k] += w_diis[i] * diis_fb[i][k];
              }
            }
          }
          if (cur_shift > 0.0) {
            auto add_vshift = [&](std::vector<double>& fs, const std::vector<double>& ds) {
              std::vector<double> sd(nbf_sq, 0.0), sds(nbf_sq, 0.0);
              tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, overlap.data(), ds.data(), sd.data(), 1.0,
                               0.0, plan);
              tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, sd.data(), overlap.data(), sds.data(), 1.0,
                               0.0, plan);
              for (std::size_t k = 0; k < nbf_sq; ++k) fs[k] += cur_shift * (overlap[k] - sds[k]);
            };
            add_vshift(fa_use, d_a);
            add_vshift(fb_use, d_b);
          }
        }
        diag_fock(fa_use, n_occ_a, c_a, eps_a);
        diag_fock(fb_use, n_occ_b, c_b, eps_b);
        build_d(c_a, n_occ_a, c_occ_a, d_a);
        build_d(c_b, n_occ_b, c_occ_b, d_b);
      }
      if (converged) break;
    }
    if (!converged) {
      throw std::runtime_error(format_scf_nonconv_msg("open-shell CUDA DF-UHF failed to converge",
                                                      last_iter, last_de, last_comm, last_d_diff));
    }

    // Batched MO transform B_mo_{alpha,beta} on GPU.
    b_mo_a = build_corr_b_mo_gpu(handle, stream, d_b_ao, c_a, naux, nbf, n_mo);
    b_mo_b = build_corr_b_mo_gpu(handle, stream, d_b_ao, c_b, naux, nbf, n_mo);

    if (!options.enforce_internal_stability) {
      break;
    }
    scf::UhfStabilityOptions stab_opts = options.stability_options;
    stab_opts.linalg_plan = plan;
    const auto stab = scf::check_df_uhf_internal_stability(naux, n_mo, n_occ_a, n_occ_b, eps_a,
                                                           eps_b, b_mo_a, b_mo_b, stab_opts);
    internal_stability = stab;
    stability_restarts = stab_attempt;
    if (stab.status != scf::OrbitalStabilityStatus::Unstable ||
        stab_attempt >= kMaxStabilityRestarts || stab.lowest_eigenvector.empty()) {
      break;
    }
    auto eval_uhf_cuda_energy = [&](const std::vector<double>& ca_t,
                                    const std::vector<double>& cb_t) {
      std::vector<double> coa_t, cob_t, da_t, db_t;
      build_d(ca_t, n_occ_a, coa_t, da_t);
      build_d(cb_t, n_occ_b, cob_t, db_t);
      for (std::size_t k = 0; k < nbf_sq; ++k) d_tot[k] = da_t[k] + db_t[k];
      copy_h2d(d_dtot.data(), d_tot, stream);
      gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_dtot.data(), 0.0,
                  d_aux_q.data());
      gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0,
                  d_jmat.data());
      if (n_occ_a > 0) {
        copy_h2d(d_cocc_a.data(), coa_t, stream);
        gpu_rm_gemm_batched(handle, true, false, n_occ_a, nbf, nbf, 1.0, d_cocc_a.data(), 0,
                            d_b_ao.data(), sq_stride, 0.0, d_half_ka.data(), occ_a_stride, naux);
        gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ_a, 1.0, d_half_ka.data(),
                    d_half_ka.data(), 0.0, d_ka.data());
        copy_d2h_sync(ka_host, d_ka.data(), stream);
      } else {
        std::fill(ka_host.begin(), ka_host.end(), 0.0);
      }
      if (n_occ_b > 0) {
        copy_h2d(d_cocc_b.data(), cob_t, stream);
        gpu_rm_gemm_batched(handle, true, false, n_occ_b, nbf, nbf, 1.0, d_cocc_b.data(), 0,
                            d_b_ao.data(), sq_stride, 0.0, d_half_kb.data(), occ_b_stride, naux);
        gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ_b, 1.0, d_half_kb.data(),
                    d_half_kb.data(), 0.0, d_kb.data());
        copy_d2h_sync(kb_host, d_kb.data(), stream);
      } else {
        std::fill(kb_host.begin(), kb_host.end(), 0.0);
      }
      copy_d2h_sync(j_host, d_jmat.data(), stream);
      double el = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        el += 0.5 * (da_t[k] * (2.0 * hcore[k] + j_host[k] - ka_host[k]) +
                     db_t[k] * (2.0 * hcore[k] + j_host[k] - kb_host[k]));
      }
      return nuclear_repulsion + el;
    };
    const std::size_t n_vir_a = n_mo - n_occ_a;
    const std::size_t n_vir_b = n_mo - n_occ_b;
    const std::size_t dim_a = n_occ_a * n_vir_a;
    const std::size_t dim_b = n_occ_b * n_vir_b;
    bool stepped_down = false;
    for (double step : {0.35, 0.15, 0.05}) {
      auto ca_rot = c_a;
      auto cb_rot = c_b;
      if (dim_a > 0 && stab.lowest_eigenvector.size() >= dim_a) {
        ca_rot = scf::rotate_mo_coefficients_orthogonal(
            c_a, nbf, n_mo, n_occ_a, std::span<const double>(stab.lowest_eigenvector.data(), dim_a),
            step, plan);
      }
      if (dim_b > 0 && stab.lowest_eigenvector.size() >= dim_a + dim_b) {
        cb_rot = scf::rotate_mo_coefficients_orthogonal(
            c_b, nbf, n_mo, n_occ_b,
            std::span<const double>(stab.lowest_eigenvector.data() + dim_a, dim_b), step, plan);
      }
      if (eval_uhf_cuda_energy(ca_rot, cb_rot) < final_energy - 1.0e-12) {
        c_a = std::move(ca_rot);
        c_b = std::move(cb_rot);
        build_d(c_a, n_occ_a, c_occ_a, d_a);
        build_d(c_b, n_occ_b, c_occ_b, d_b);
        stepped_down = true;
        break;
      }
    }
    if (!stepped_down) {
      break;
    }
  }

  GpuDfUhfState out;
  out.hf_energy = final_energy;
  out.nbf = nbf;
  out.n_mo = n_mo;
  out.n_occ_alpha = n_occ_a;
  out.n_occ_beta = n_occ_b;
  out.naux = naux;
  out.scf_iterations = scf_iters;
  out.stability_restarts = stability_restarts;
  out.internal_stability = internal_stability;
  out.metric_relative_threshold = options.metric_relative_threshold;
  out.c_alpha = std::move(c_a);
  out.c_beta = std::move(c_b);
  out.eps_alpha = std::move(eps_a);
  out.eps_beta = std::move(eps_b);
  out.d_alpha = std::move(d_a);
  out.d_beta = std::move(d_b);
  out.b_mo_alpha = std::move(b_mo_a);
  out.b_mo_beta = std::move(b_mo_b);

  if (options.compute_forces) {
    const std::size_t ncoord = obs_system.atoms.size() * 3;
    std::vector<double> grad(nuclear_repulsion_deriv.begin(), nuclear_repulsion_deriv.end());
    std::vector<double> w_tot(nbf_sq, 0.0);
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      const double ei = out.eps_alpha[i];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double cm = ei * out.c_alpha[mu * n_mo + i];
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          w_tot[mu * nbf + nu] += cm * out.c_alpha[nu * n_mo + i];
        }
      }
    }
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      const double ei = out.eps_beta[i];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double cm = ei * out.c_beta[mu * n_mo + i];
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          w_tot[mu * nbf + nu] += cm * out.c_beta[nu * n_mo + i];
        }
      }
    }
    for (std::size_t k = 0; k < nbf_sq; ++k) d_tot[k] = out.d_alpha[k] + out.d_beta[k];
    for (std::size_t c = 0; c < ncoord; ++c) {
      const double* dh = hcore_deriv.data() + c * nbf_sq;
      const double* ds = overlap_deriv.data() + c * nbf_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) acc += d_tot[k] * dh[k] - w_tot[k] * ds[k];
      grad[c] += acc;
    }

    // Build Y_hf[p] = (B_p . D_tot) D_tot - D_a B_p D_a - D_b B_p D_b on GPU.
    copy_h2d(d_dtot.data(), d_tot, stream);
    gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_dtot.data(), 0.0,
                d_aux_q.data());
    std::vector<double> q_hf(naux, 0.0);
    copy_d2h_sync(q_hf, d_aux_q.data(), stream);

    const auto d_da = upload_host_vec(out.d_alpha, stream);
    const auto d_db_mat = upload_host_vec(out.d_beta, stream);
    CorrDeviceBuffer<double> d_tmp(naux * nbf_sq);
    CorrDeviceBuffer<double> d_dbda(naux * nbf_sq);
    CorrDeviceBuffer<double> d_dbdb(naux * nbf_sq);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_da.data(), 0, d_b_ao.data(),
                        sq_stride, 0.0, d_tmp.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp.data(), sq_stride,
                        d_da.data(), 0, 0.0, d_dbda.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_db_mat.data(), 0, d_b_ao.data(),
                        sq_stride, 0.0, d_tmp.data(), sq_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp.data(), sq_stride,
                        d_db_mat.data(), 0, 0.0, d_dbdb.data(), sq_stride, naux);

    std::vector<double> dbda_h(naux * nbf_sq, 0.0), dbdb_h(naux * nbf_sq, 0.0);
    copy_d2h_sync(dbda_h, d_dbda.data(), stream);
    copy_d2h_sync(dbdb_h, d_dbdb.data(), stream);
    std::vector<double> y_hf(naux * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double qp = q_hf[p];
      const double* pa = dbda_h.data() + p * nbf_sq;
      const double* pb = dbdb_h.data() + p * nbf_sq;
      double* yp = y_hf.data() + p * nbf_sq;
      for (std::size_t k = 0; k < nbf_sq; ++k) yp[k] = qp * d_tot[k] - pa[k] - pb[k];
    }
    accumulate_df_b_derivative_gpu(obs_system, df_aux_system, y_hf, df.three_center, df.metric,
                                   j_spec, options.metric_relative_threshold, nbf, grad, plan);
    out.hf_forces.resize(ncoord);
    for (std::size_t c = 0; c < ncoord; ++c) out.hf_forces[c] = -grad[c];
  }
  return out;
}

// Evaluate frozen-core open-shell DF-UMP2 energy + analytic nuclear forces on GPU using
// build-time compiler-emitted DF-UMP2 CUDA AOT kernels (unrestricted_df_response.py, #3588 2.3).
GpuDfMp2CorrResult evaluate_frozen_core_df_ump2_cuda(
    const tensor::CudaDenseOperations& handle, cublasHandle_t cublas_handle, cudaStream_t stream,
    const core::System& obs_system, const core::System& jk_aux_system,
    const core::System& corr_aux_system, const GpuDfUhfState& ref,
    const integrals::DensityFittingIntegralData& df_jk,
    const integrals::DensityFittingMetricFactor& j_spec_jk, const CorrDeviceBuffer<double>& d_b_ao,
    const integrals::DensityFittingIntegralData& df_corr,
    const integrals::DensityFittingMetricFactor& j_spec_corr,
    const std::vector<double>& b_mo_corr_alpha, const std::vector<double>& b_mo_corr_beta,
    bool separate_jk_corr, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore_deriv, const std::vector<std::size_t>& frozen_occ_a,
    const std::vector<std::size_t>& frozen_occ_b, bool compute_forces,
    const tensor::CpuLinalgPlan& plan) {
  auto build_active = [](std::size_t n_occ_s, const std::vector<std::size_t>& frz,
                         bool allow_empty) {
    std::vector<bool> is_f(n_occ_s, false);
    for (std::size_t f : frz) {
      if (f >= n_occ_s) throw std::invalid_argument("CUDA DF-UMP2 frozen index out of range");
      if (is_f[f]) throw std::invalid_argument("CUDA DF-UMP2 duplicate frozen index");
      is_f[f] = true;
    }
    std::vector<std::size_t> act;
    for (std::size_t i = 0; i < n_occ_s; ++i) {
      if (!is_f[i]) act.push_back(i);
    }
    if (!allow_empty && act.empty()) {
      throw std::invalid_argument("CUDA DF-UMP2 frozen-core selection leaves zero active orbitals");
    }
    return act;
  };
  const std::size_t oa = ref.n_occ_alpha;
  const std::size_t ob = ref.n_occ_beta;
  const auto active_a = build_active(oa, frozen_occ_a, ob > frozen_occ_b.size());
  const auto active_b = build_active(ob, frozen_occ_b, !active_a.empty());
  // Enforce the same unconditional 1e-8 Eh degenerate-shell guard as CPU DF-UMP2
  // before launching any CUDA kernels (both energy-only and force paths).
  constexpr double kFrozenGapTolerance = 1.0e-8;
  for (std::size_t f : frozen_occ_a) {
    for (std::size_t oi : active_a) {
      const double denom = ref.eps_alpha[oi] - ref.eps_alpha[f];
      if (!std::isfinite(denom) || std::abs(denom) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            "CUDA DF-UMP2 frozen-core boundary splits degenerate or near-degenerate alpha "
            "occupied orbitals; freeze or activate the entire degenerate shell");
      }
    }
  }
  for (std::size_t f : frozen_occ_b) {
    for (std::size_t oi : active_b) {
      const double denom = ref.eps_beta[oi] - ref.eps_beta[f];
      if (!std::isfinite(denom) || std::abs(denom) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            "CUDA DF-UMP2 frozen-core boundary splits degenerate or near-degenerate beta "
            "occupied orbitals; freeze or activate the entire degenerate shell");
      }
    }
  }
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_mo_sq = n_mo * n_mo;
  const std::size_t act_a = active_a.size();
  const std::size_t act_b = active_b.size();
  const std::size_t va = n_mo - oa;
  const std::size_t vb = n_mo - ob;
  const std::size_t av_a = act_a * va;
  const std::size_t av_b = act_b * vb;
  const std::size_t naux_jk = ref.naux;
  const std::size_t naux_corr = df_corr.naux;

  std::vector<double> ba_ov(naux_corr * av_a, 0.0), bb_ov(naux_corr * av_b, 0.0);
  for (std::size_t p = 0; p < naux_corr; ++p) {
    const double* pa = b_mo_corr_alpha.data() + p * n_mo_sq;
    const double* pb = b_mo_corr_beta.data() + p * n_mo_sq;
    for (std::size_t i = 0; i < act_a; ++i)
      for (std::size_t a = 0; a < va; ++a)
        ba_ov[(p * act_a + i) * va + a] = pa[active_a[i] * n_mo + (oa + a)];
    for (std::size_t i = 0; i < act_b; ++i)
      for (std::size_t a = 0; a < vb; ++a)
        bb_ov[(p * act_b + i) * vb + a] = pb[active_b[i] * n_mo + (ob + a)];
  }
  std::vector<double> eo_a(act_a, 0.0), ev_a(va, 0.0), eo_b(act_b, 0.0), ev_b(vb, 0.0);
  for (std::size_t i = 0; i < act_a; ++i) eo_a[i] = ref.eps_alpha[active_a[i]];
  for (std::size_t a = 0; a < va; ++a) ev_a[a] = ref.eps_alpha[oa + a];
  for (std::size_t i = 0; i < act_b; ++i) eo_b[i] = ref.eps_beta[active_b[i]];
  for (std::size_t a = 0; a < vb; ++a) ev_b[a] = ref.eps_beta[ob + a];

  // Execute build-time compiler-emitted DF-UMP2 same-spin (aa/bb) and opposite-spin (ab)
  // CUDA AOT kernels to obtain exact spin-block energies, unrelaxed densities P2_{oo,vv},
  // and 3-index amplitude densities Gamma_{Qia} directly from compiler AD!
  const std::vector<double> neg_one_v{-1.0};
  UnwindStreamDrainGuard host_drain(stream);
  const auto d_ba_ov = upload_host_vec(ba_ov, stream);
  const auto d_bb_ov = upload_host_vec(bb_ov, stream);
  const auto d_eo_a = upload_host_vec(eo_a, stream);
  const auto d_ev_a = upload_host_vec(ev_a, stream);
  const auto d_eo_b = upload_host_vec(eo_b, stream);
  const auto d_ev_b = upload_host_vec(ev_b, stream);
  const auto d_bar_force = upload_host_vec(neg_one_v, stream);
  CorrDeviceBuffer<int> d_nonfinite(1);
  UnwindStreamDrainGuard dev_drain(stream);
  check_cuda_corr(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream),
                  "cudaMemsetAsync nonfinite");

  double e_mp2 = 0.0;
  std::vector<double> p2_a(compute_forces ? n_mo_sq : 0, 0.0);
  std::vector<double> p2_b(compute_forces ? n_mo_sq : 0, 0.0);
  std::vector<double> gamma_a(compute_forces ? (naux_corr * av_a) : 0, 0.0);
  std::vector<double> gamma_b(compute_forces ? (naux_corr * av_b) : 0, 0.0);

  auto accum_same_spin_aot =
      [&](std::size_t act_s, std::size_t v_s, std::size_t o_s,
          const std::vector<std::size_t>& act_idx, const CorrDeviceBuffer<double>& d_b_s,
          const CorrDeviceBuffer<double>& d_eo_s, const CorrDeviceBuffer<double>& d_ev_s,
          std::vector<double>& p2_s, std::vector<double>& gamma_s) {
        if (act_s < 2 || v_s < 2) return;
        const std::size_t arena_sz =
            detail::df_ump2_same_spin_weights_cuda_arena_elements(naux_corr, act_s, v_s);
        CorrDeviceBuffer<double> d_arena(arena_sz);
        const auto out = detail::run_df_ump2_same_spin_weights_cuda_aot(
            naux_corr, act_s, v_s, d_b_s.data(), d_bar_force.data(), d_eo_s.data(), d_ev_s.data(),
            d_arena.data(), d_arena.size(), cublas_handle, stream, d_nonfinite.data());
        std::vector<double> e_host(1, 0.0);
        copy_d2h_sync(e_host, out.energy, stream);
        e_mp2 += e_host[0];
        if (compute_forces) {
          std::vector<double> fo(act_s * act_s, 0.0), fv(v_s * v_s, 0.0);
          std::vector<double> bb(naux_corr * act_s * v_s, 0.0);
          copy_d2h_sync(fo, out.bar_fo_alpha, stream);
          copy_d2h_sync(fv, out.bar_fv_alpha, stream);
          copy_d2h_sync(bb, out.bar_b_alpha, stream);
          for (std::size_t i = 0; i < act_s; ++i)
            for (std::size_t j = 0; j < act_s; ++j)
              p2_s[act_idx[i] * n_mo + act_idx[j]] += fo[i * act_s + j];
          for (std::size_t a = 0; a < v_s; ++a)
            for (std::size_t b = 0; b < v_s; ++b)
              p2_s[(o_s + a) * n_mo + (o_s + b)] += fv[a * v_s + b];
          for (std::size_t k = 0; k < bb.size(); ++k) gamma_s[k] += 0.5 * bb[k];
        }
      };
  accum_same_spin_aot(act_a, va, oa, active_a, d_ba_ov, d_eo_a, d_ev_a, p2_a, gamma_a);
  accum_same_spin_aot(act_b, vb, ob, active_b, d_bb_ov, d_eo_b, d_ev_b, p2_b, gamma_b);

  if (act_a > 0 && va > 0 && act_b > 0 && vb > 0) {
    const std::size_t arena_sz =
        detail::df_ump2_opp_spin_weights_cuda_arena_elements(naux_corr, act_a, va, act_b, vb);
    CorrDeviceBuffer<double> d_arena(arena_sz);
    const auto out = detail::run_df_ump2_opp_spin_weights_cuda_aot(
        naux_corr, act_a, va, act_b, vb, d_ba_ov.data(), d_bb_ov.data(), d_bar_force.data(),
        d_eo_a.data(), d_eo_b.data(), d_ev_a.data(), d_ev_b.data(), d_arena.data(), d_arena.size(),
        cublas_handle, stream, d_nonfinite.data());
    std::vector<double> e_host(1, 0.0);
    copy_d2h_sync(e_host, out.energy, stream);
    e_mp2 += e_host[0];
    if (compute_forces) {
      std::vector<double> fo_a(act_a * act_a, 0.0), fo_b(act_b * act_b, 0.0);
      std::vector<double> fv_a(va * va, 0.0), fv_b(vb * vb, 0.0);
      std::vector<double> bba(naux_corr * av_a, 0.0), bbb(naux_corr * av_b, 0.0);
      copy_d2h_sync(fo_a, out.bar_fo_alpha, stream);
      copy_d2h_sync(fo_b, out.bar_fo_beta, stream);
      copy_d2h_sync(fv_a, out.bar_fv_alpha, stream);
      copy_d2h_sync(fv_b, out.bar_fv_beta, stream);
      copy_d2h_sync(bba, out.bar_b_alpha, stream);
      copy_d2h_sync(bbb, out.bar_b_beta, stream);
      for (std::size_t i = 0; i < act_a; ++i)
        for (std::size_t j = 0; j < act_a; ++j)
          p2_a[active_a[i] * n_mo + active_a[j]] += fo_a[i * act_a + j];
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) p2_a[(oa + a) * n_mo + (oa + b)] += fv_a[a * va + b];
      for (std::size_t i = 0; i < act_b; ++i)
        for (std::size_t j = 0; j < act_b; ++j)
          p2_b[active_b[i] * n_mo + active_b[j]] += fo_b[i * act_b + j];
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) p2_b[(ob + a) * n_mo + (ob + b)] += fv_b[a * vb + b];
      for (std::size_t k = 0; k < bba.size(); ++k) gamma_a[k] += 0.5 * bba[k];
      for (std::size_t k = 0; k < bbb.size(); ++k) gamma_b[k] += 0.5 * bbb[k];
    }
  }

  int host_nonfinite = 0;
  check_cuda_corr(cudaMemcpyAsync(&host_nonfinite, d_nonfinite.data(), sizeof(int),
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync nonfinite");
  check_cuda_corr(cudaStreamSynchronize(stream), "cudaStreamSynchronize ump2 aot");
  if (host_nonfinite != 0) {
    throw std::runtime_error("CUDA DF-UMP2 AOT kernel produced non-finite device values");
  }

  GpuDfMp2CorrResult res;
  res.corr_energy = e_mp2;
  if (!compute_forces) return res;

  auto build_m_spin = [&](const std::vector<double>& b_mo, const std::vector<double>& gamma,
                          std::size_t o_s, const std::vector<std::size_t>& act_idx,
                          std::size_t v_s) {
    std::vector<double> m(n_mo_sq, 0.0);
    const std::size_t act_s = act_idx.size();
    const std::size_t av_s = act_s * v_s;
    if (av_s == 0) return m;
    std::vector<double> b_ra(n_mo * v_s, 0.0), b_ri(n_mo * act_s, 0.0);
    std::vector<double> m_r_act(n_mo * act_s, 0.0), m_r_vir(n_mo * v_s, 0.0);
    for (std::size_t p = 0; p < naux_corr; ++p) {
      const double* bp = b_mo.data() + p * n_mo_sq;
      const double* gp = gamma.data() + p * av_s;
      for (std::size_t r = 0; r < n_mo; ++r) {
        const double* bpr = bp + r * n_mo;
        std::copy(bpr + o_s, bpr + o_s + v_s, b_ra.data() + r * v_s);
        for (std::size_t i = 0; i < act_s; ++i) b_ri[r * act_s + i] = bpr[act_idx[i]];
      }
      tensor::cpu_gemm('N', 'T', n_mo, act_s, v_s, b_ra.data(), gp, m_r_act.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo, v_s, act_s, b_ri.data(), gp, m_r_vir.data(), 1.0, 1.0, plan);
    }
    for (std::size_t r = 0; r < n_mo; ++r) {
      for (std::size_t i = 0; i < act_s; ++i) m[r * n_mo + act_idx[i]] += m_r_act[r * act_s + i];
      for (std::size_t a = 0; a < v_s; ++a) m[r * n_mo + (o_s + a)] += m_r_vir[r * v_s + a];
    }
    return m;
  };
  const auto m_a = build_m_spin(b_mo_corr_alpha, gamma_a, oa, active_a, va);
  const auto m_b = build_m_spin(b_mo_corr_beta, gamma_b, ob, active_b, vb);

  for (std::size_t f : frozen_occ_a) {
    for (std::size_t oi : active_a) {
      const double denom = ref.eps_alpha[oi] - ref.eps_alpha[f];
      if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
        throw std::runtime_error("degenerate alpha frozen-active gap in CUDA DF-UMP2 gradient");
      }
      const double val = m_a[f * n_mo + oi] / denom;
      p2_a[f * n_mo + oi] = val;
      p2_a[oi * n_mo + f] = val;
    }
  }
  for (std::size_t f : frozen_occ_b) {
    for (std::size_t oi : active_b) {
      const double denom = ref.eps_beta[oi] - ref.eps_beta[f];
      if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
        throw std::runtime_error("degenerate beta frozen-active gap in CUDA DF-UMP2 gradient");
      }
      const double val = m_b[f * n_mo + oi] / denom;
      p2_b[f * n_mo + oi] = val;
      p2_b[oi * n_mo + f] = val;
    }
  }

  // Defer H2D uploads of `gamma_a`/`gamma_b` until after gap validation and
  // guard unwinding so async H2D transfers drain before `gamma_*` leave scope.
  UnwindStreamDrainGuard force_drain(stream);
  const auto d_gamma_a = upload_host_vec(gamma_a, stream);
  const auto d_gamma_b = upload_host_vec(gamma_b, stream);

  // Batched GPU UHF Fock response on JK auxiliary basis (`ref.b_mo_alpha/beta`).
  const auto d_bmo_a = upload_host_vec(ref.b_mo_alpha, stream);
  const auto d_bmo_b = upload_host_vec(ref.b_mo_beta, stream);
  const auto d_ones = make_device_ones(naux_jk, stream);
  CorrDeviceBuffer<double> d_xa(n_mo_sq), d_xb(n_mo_sq);
  CorrDeviceBuffer<double> d_q(naux_jk), d_ga(n_mo_sq), d_gb(n_mo_sq);
  CorrDeviceBuffer<double> d_t1(naux_jk * n_mo_sq), d_t2(naux_jk * n_mo_sq);
  const long long mo_stride = static_cast<long long>(n_mo_sq);

  auto build_uhf_fock_resp_gpu = [&](const std::vector<double>& xa, const std::vector<double>& xb) {
    copy_h2d(d_xa.data(), xa, stream);
    copy_h2d(d_xb.data(), xb, stream);
    gpu_rm_gemv(handle, false, naux_jk, n_mo_sq, 1.0, d_bmo_a.data(), d_xa.data(), 0.0, d_q.data());
    gpu_rm_gemv(handle, false, naux_jk, n_mo_sq, 1.0, d_bmo_b.data(), d_xb.data(), 1.0, d_q.data());
    gpu_rm_gemv(handle, true, naux_jk, n_mo_sq, 1.0, d_bmo_a.data(), d_q.data(), 0.0, d_ga.data());
    gpu_rm_gemv(handle, true, naux_jk, n_mo_sq, 1.0, d_bmo_b.data(), d_q.data(), 0.0, d_gb.data());

    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_bmo_a.data(), mo_stride,
                        d_xa.data(), 0, 0.0, d_t1.data(), mo_stride, naux_jk);
    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_t1.data(), mo_stride,
                        d_bmo_a.data(), mo_stride, 0.0, d_t2.data(), mo_stride, naux_jk);
    gpu_rm_gemv(handle, true, naux_jk, n_mo_sq, -1.0, d_t2.data(), d_ones.data(), 1.0, d_ga.data());

    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_bmo_b.data(), mo_stride,
                        d_xb.data(), 0, 0.0, d_t1.data(), mo_stride, naux_jk);
    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_t1.data(), mo_stride,
                        d_bmo_b.data(), mo_stride, 0.0, d_t2.data(), mo_stride, naux_jk);
    gpu_rm_gemv(handle, true, naux_jk, n_mo_sq, -1.0, d_t2.data(), d_ones.data(), 1.0, d_gb.data());

    std::vector<double> ga(n_mo_sq, 0.0), gb(n_mo_sq, 0.0);
    copy_d2h_sync(ga, d_ga.data(), stream);
    copy_d2h_sync(gb, d_gb.data(), stream);
    return std::make_pair(std::move(ga), std::move(gb));
  };

  const auto [ga_unrel, gb_unrel] = build_uhf_fock_resp_gpu(p2_a, p2_b);
  const std::size_t ov_a = oa * va;
  const std::size_t ov_b = ob * vb;
  const std::size_t ov_tot = ov_a + ov_b;
  std::vector<double> rhs_z(ov_tot, 0.0), diag_precond(ov_tot, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t a = 0; a < va; ++a) {
      const std::size_t pa = oa + a;
      rhs_z[i * va + a] =
          -2.0 * (m_a[pa * n_mo + i] - m_a[i * n_mo + pa]) - 2.0 * ga_unrel[pa * n_mo + i];
      diag_precond[i * va + a] = std::max(std::abs(ref.eps_alpha[pa] - ref.eps_alpha[i]), 1.0e-2);
    }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t a = 0; a < vb; ++a) {
      const std::size_t pa = ob + a;
      rhs_z[ov_a + i * vb + a] =
          -2.0 * (m_b[pa * n_mo + i] - m_b[i * n_mo + pa]) - 2.0 * gb_unrel[pa * n_mo + i];
      diag_precond[ov_a + i * vb + a] =
          std::max(std::abs(ref.eps_beta[pa] - ref.eps_beta[i]), 1.0e-2);
    }

  if (ov_tot > 0) {
    int cur_dev = 0;
    check_cuda_corr(cudaGetDevice(&cur_dev), "cudaGetDevice for UHF CPHF");
    UhfOrbitalHessianCuda gpu_uhf_cphf(cur_dev, ref.b_mo_alpha, ref.b_mo_beta, ref.eps_alpha,
                                       ref.eps_beta, naux_jk, n_mo, oa, ob);
    response::LinearResponseProblem cphf_problem{
        ov_tot, [&](std::span<const double> x, std::span<double> y) { gpu_uhf_cphf.apply(x, y); }};
    const auto cphf_res =
        detail::solve_symmetric_cphf_host(cphf_problem, diag_precond, rhs_z, 0, true);
    if (!cphf_res.converged) {
      throw std::runtime_error(std::string("CUDA UHF CPHF Z-vector solve did not converge: ") +
                               response::gmres_status_name(cphf_res.gmres_status));
    }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t a = 0; a < va; ++a) {
        const double val = 0.5 * cphf_res.solution[i * va + a];
        p2_a[i * n_mo + (oa + a)] = val;
        p2_a[(oa + a) * n_mo + i] = val;
      }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t a = 0; a < vb; ++a) {
        const double val = 0.5 * cphf_res.solution[ov_a + i * vb + a];
        p2_b[i * n_mo + (ob + a)] = val;
        p2_b[(ob + a) * n_mo + i] = val;
      }
  }

  const auto [ga_rel, gb_rel] = build_uhf_fock_resp_gpu(p2_a, p2_b);
  auto build_w2_spin = [&](const std::vector<double>& m, const std::vector<double>& eps,
                           const std::vector<double>& p2, const std::vector<double>& g_rel,
                           std::size_t o_s) {
    std::vector<double> w2(n_mo_sq, 0.0);
    for (std::size_t p = 0; p < n_mo; ++p)
      for (std::size_t q = 0; q < n_mo; ++q) {
        double val =
            0.5 * (m[p * n_mo + q] + m[q * n_mo + p]) + 0.5 * (eps[p] + eps[q]) * p2[p * n_mo + q];
        if (p < o_s && q < o_s) {
          val += g_rel[p * n_mo + q];
        } else if ((p < o_s) != (q < o_s)) {
          val += 0.5 * g_rel[p * n_mo + q];
        }
        w2[p * n_mo + q] = val;
      }
    return w2;
  };
  const auto w2_a = build_w2_spin(m_a, ref.eps_alpha, p2_a, ga_rel, oa);
  const auto w2_b = build_w2_spin(m_b, ref.eps_beta, p2_b, gb_rel, ob);

  auto mo_to_ao = [&](const std::vector<double>& c, const std::vector<double>& x_mo) {
    std::vector<double> tmp(nbf * n_mo, 0.0), x_ao(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, c.data(), x_mo.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp.data(), c.data(), x_ao.data(), 1.0, 0.0, plan);
    return x_ao;
  };
  const auto p2_a_ao = mo_to_ao(ref.c_alpha, p2_a);
  const auto p2_b_ao = mo_to_ao(ref.c_beta, p2_b);
  const auto w2_a_ao = mo_to_ao(ref.c_alpha, w2_a);
  const auto w2_b_ao = mo_to_ao(ref.c_beta, w2_b);

  std::vector<double> p2_tot(nbf_sq, 0.0), d_tot(nbf_sq, 0.0), w2_tot(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf_sq; ++k) {
    p2_tot[k] = p2_a_ao[k] + p2_b_ao[k];
    d_tot[k] = ref.d_alpha[k] + ref.d_beta[k];
    w2_tot[k] = w2_a_ao[k] + w2_b_ao[k];
  }

  const std::size_t ncoord = obs_system.atoms.size() * 3;
  std::vector<double> grad(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) {
    const double* dh = hcore_deriv.data() + c * nbf_sq;
    const double* ds = overlap_deriv.data() + c * nbf_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) acc += p2_tot[k] * dh[k] - w2_tot[k] * ds[k];
    grad[c] += acc;
  }

  // Batched GPU separable (JKFit) + non-separable (RIFIT) B-derivative weights.
  const auto d_dtot = upload_host_vec(d_tot, stream);
  const auto d_p2tot = upload_host_vec(p2_tot, stream);
  const auto d_da = upload_host_vec(ref.d_alpha, stream);
  const auto d_db_m = upload_host_vec(ref.d_beta, stream);
  const auto d_p2a = upload_host_vec(p2_a_ao, stream);
  const auto d_p2b = upload_host_vec(p2_b_ao, stream);
  CorrDeviceBuffer<double> d_qd(naux_jk), d_qp2(naux_jk);
  gpu_rm_gemv(handle, false, naux_jk, nbf_sq, 1.0, d_b_ao.data(), d_dtot.data(), 0.0, d_qd.data());
  gpu_rm_gemv(handle, false, naux_jk, nbf_sq, 1.0, d_b_ao.data(), d_p2tot.data(), 0.0,
              d_qp2.data());
  std::vector<double> q_d(naux_jk, 0.0), q_p2(naux_jk, 0.0);
  copy_d2h_sync(q_d, d_qd.data(), stream);
  copy_d2h_sync(q_p2, d_qp2.data(), stream);

  const long long sq_stride = static_cast<long long>(nbf_sq);
  CorrDeviceBuffer<double> d_tmp_s(naux_jk * nbf_sq);
  CorrDeviceBuffer<double> d_dbpa(naux_jk * nbf_sq), d_dbpb(naux_jk * nbf_sq);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_da.data(), 0, d_b_ao.data(),
                      sq_stride, 0.0, d_tmp_s.data(), sq_stride, naux_jk);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp_s.data(), sq_stride,
                      d_p2a.data(), 0, 0.0, d_dbpa.data(), sq_stride, naux_jk);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_db_m.data(), 0, d_b_ao.data(),
                      sq_stride, 0.0, d_tmp_s.data(), sq_stride, naux_jk);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_tmp_s.data(), sq_stride,
                      d_p2b.data(), 0, 0.0, d_dbpb.data(), sq_stride, naux_jk);
  std::vector<double> dbpa_h(naux_jk * nbf_sq, 0.0), dbpb_h(naux_jk * nbf_sq, 0.0);
  copy_d2h_sync(dbpa_h, d_dbpa.data(), stream);
  copy_d2h_sync(dbpb_h, d_dbpb.data(), stream);

  std::vector<double> nonsep_a_h(naux_corr * nbf_sq, 0.0), nonsep_b_h(naux_corr * nbf_sq, 0.0);
  if (act_a > 0 && va > 0) {
    std::vector<double> ca_act(nbf * act_a, 0.0), ca_vir(nbf * va, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < act_a; ++i)
        ca_act[mu * act_a + i] = ref.c_alpha[mu * n_mo + active_a[i]];
      for (std::size_t a = 0; a < va; ++a) ca_vir[mu * va + a] = ref.c_alpha[mu * n_mo + oa + a];
    }
    const auto d_ca_act = upload_host_vec(ca_act, stream);
    const auto d_ca_vir = upload_host_vec(ca_vir, stream);
    CorrDeviceBuffer<double> d_tmp_ga(naux_corr * nbf * va), d_nsa(naux_corr * nbf_sq);
    gpu_rm_gemm_batched(handle, false, false, nbf, va, act_a, 1.0, d_ca_act.data(), 0,
                        d_gamma_a.data(), static_cast<long long>(av_a), 0.0, d_tmp_ga.data(),
                        static_cast<long long>(nbf * va), naux_corr);
    gpu_rm_gemm_batched(handle, false, true, nbf, nbf, va, 1.0, d_tmp_ga.data(),
                        static_cast<long long>(nbf * va), d_ca_vir.data(), 0, 0.0, d_nsa.data(),
                        sq_stride, naux_corr);
    copy_d2h_sync(nonsep_a_h, d_nsa.data(), stream);
  }
  if (act_b > 0 && vb > 0) {
    std::vector<double> cb_act(nbf * act_b, 0.0), cb_vir(nbf * vb, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < act_b; ++i)
        cb_act[mu * act_b + i] = ref.c_beta[mu * n_mo + active_b[i]];
      for (std::size_t a = 0; a < vb; ++a) cb_vir[mu * vb + a] = ref.c_beta[mu * n_mo + ob + a];
    }
    const auto d_cb_act = upload_host_vec(cb_act, stream);
    const auto d_cb_vir = upload_host_vec(cb_vir, stream);
    CorrDeviceBuffer<double> d_tmp_gb(naux_corr * nbf * vb), d_nsb(naux_corr * nbf_sq);
    gpu_rm_gemm_batched(handle, false, false, nbf, vb, act_b, 1.0, d_cb_act.data(), 0,
                        d_gamma_b.data(), static_cast<long long>(av_b), 0.0, d_tmp_gb.data(),
                        static_cast<long long>(nbf * vb), naux_corr);
    gpu_rm_gemm_batched(handle, false, true, nbf, nbf, vb, 1.0, d_tmp_gb.data(),
                        static_cast<long long>(nbf * vb), d_cb_vir.data(), 0, 0.0, d_nsb.data(),
                        sq_stride, naux_corr);
    copy_d2h_sync(nonsep_b_h, d_nsb.data(), stream);
  }

  if (!separate_jk_corr) {
    std::vector<double> y_mp2(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double c1 = q_d[p];
      const double c2 = q_p2[p];
      const double* dbpa = dbpa_h.data() + p * nbf_sq;
      const double* dbpb = dbpb_h.data() + p * nbf_sq;
      const double* nsa = nonsep_a_h.data() + p * nbf_sq;
      const double* nsb = nonsep_b_h.data() + p * nbf_sq;
      double* yp = y_mp2.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_tot[k] + c2 * d_tot[k] - (dbpa[k] + dbpa[kt]) - (dbpb[k] + dbpb[kt]) +
                  (nsa[k] + nsa[kt]) + (nsb[k] + nsb[kt]);
        }
      }
    }
    accumulate_df_b_derivative_gpu(obs_system, jk_aux_system, y_mp2, df_jk.three_center,
                                   df_jk.metric, j_spec_jk, ref.metric_relative_threshold, nbf,
                                   grad, plan);
  } else {
    std::vector<double> y_sep(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double c1 = q_d[p];
      const double c2 = q_p2[p];
      const double* dbpa = dbpa_h.data() + p * nbf_sq;
      const double* dbpb = dbpb_h.data() + p * nbf_sq;
      double* yp = y_sep.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_tot[k] + c2 * d_tot[k] - (dbpa[k] + dbpa[kt]) - (dbpb[k] + dbpb[kt]);
        }
      }
    }
    accumulate_df_b_derivative_gpu(obs_system, jk_aux_system, y_sep, df_jk.three_center,
                                   df_jk.metric, j_spec_jk, ref.metric_relative_threshold, nbf,
                                   grad, plan);

    std::vector<double> y_nonsep(naux_corr * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_corr; ++p) {
      const double* nsa = nonsep_a_h.data() + p * nbf_sq;
      const double* nsb = nonsep_b_h.data() + p * nbf_sq;
      double* yp = y_nonsep.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = (nsa[k] + nsa[kt]) + (nsb[k] + nsb[kt]);
        }
      }
    }
    accumulate_df_b_derivative_gpu(obs_system, corr_aux_system, y_nonsep, df_corr.three_center,
                                   df_corr.metric, j_spec_corr, ref.metric_relative_threshold, nbf,
                                   grad, plan);
  }

  res.corr_forces.resize(ncoord);
  for (std::size_t c = 0; c < ncoord; ++c) res.corr_forces[c] = -grad[c];
  return res;
}

}  // namespace

DeltaCvResult compute_delta_cv_df_mp2_cuda_device(const core::System& obs_system,
                                                  const core::System& df_aux_system, int device_id,
                                                  const F12CorrectionOptions& options) {
  try {
    auto cuda_throw = [](cudaError_t err) { check_cuda_corr(err, "CUDA ΔCV device scope"); };
    runtime::CudaDeviceScope device_scope(device_id, cuda_throw);
    runtime::CudaStackGrowthScope stack_growth;
    static_cast<void>(stack_growth.begin());

    cudaStream_t stream = nullptr;
    check_cuda_corr(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags");
    try {
      tensor::CudaContractionContext blas_ctx;
      if (!blas_ctx.prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
          blas_ctx.handle() == nullptr) {
        throw CudaOomFallback("failed to prepare budgeted 4 MiB cuBLAS context for ΔCV");
      }
      tensor::CudaDenseOperations ops;
      ops.attach_borrowed(blas_ctx.handle());
      const bool separate_jk_corr = (options.df_jk_aux_system != nullptr);
      const core::System& jk_aux_system =
          separate_jk_corr ? *options.df_jk_aux_system : df_aux_system;
      {
        const std::size_t nbf_est = molecule::ao_count(obs_system);
        const std::size_t max_naux =
            std::max(molecule::ao_count(jk_aux_system), molecule::ao_count(df_aux_system));
        // Host preflight counts the AO three-center staging panels only; device preflight
        // charges one whitening set (d_jinv, d_raw_a, d_b_ao) per distinct auxiliary basis.
        const std::size_t host_req_bytes = sizeof(double) * 2 * nbf_est * nbf_est * max_naux;
        const std::size_t one_set_bytes =
            sizeof(double) * (2 * nbf_est * nbf_est * max_naux + max_naux * max_naux);
        const std::size_t dev_req_bytes = separate_jk_corr ? 2 * one_set_bytes : one_set_bytes;
        if (options.host_memory_budget_bytes > 0 &&
            host_req_bytes > options.host_memory_budget_bytes) {
          throw generativeqc::Error(
              GENERATIVEQC_STATUS_OUT_OF_MEMORY,
              "F12 host budget exceeded in f12_delta_cv_cuda_host: required " +
                  std::to_string(host_req_bytes) + " bytes > budget " +
                  std::to_string(options.host_memory_budget_bytes) + " bytes");
        }
        if (options.device_memory_budget_bytes > 0 &&
            dev_req_bytes > options.device_memory_budget_bytes) {
          throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                    "CUDA ΔCV device memory budget exceeded: required " +
                                        std::to_string(dev_req_bytes) + " bytes > budget " +
                                        std::to_string(options.device_memory_budget_bytes) +
                                        " bytes");
        }
      }
      const auto one_e = integrals::build_integrals(obs_system, options.compute_forces, false);
      const auto df_jk =
          integrals::supports_df_i_cuda(obs_system, jk_aux_system)
              ? integrals::build_density_fitting_integrals_cuda(device_id, obs_system,
                                                                jk_aux_system, true, true)
              : integrals::build_density_fitting_integrals(obs_system, jk_aux_system, false, 0.0);
      const std::size_t nbf = one_e.nbf;
      const std::size_t naux_jk = df_jk.naux;
      const auto j_spec_jk =
          build_metric_spectral_gpu(df_jk.metric, naux_jk, options.metric_relative_threshold,
                                    options.compute_forces, options.linalg_plan);

      // Build whitened B_ao_jk = W_jk A_jk^T on GPU (106-bit DD when inverse Cholesky).
      const auto d_b_ao_jk = build_whitened_b_ao_gpu(device_id, ops, stream, df_jk, j_spec_jk, nbf);

      const bool use_uhf = options.unrestricted || (obs_system.multiplicity != 1);
      DeltaCvResult out;
      if (use_uhf) {
        const auto ref = solve_open_shell_df_uhf_cuda(
            ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
            one_e.nuclear_repulsion, one_e.nuclear_repulsion_derivative, one_e.overlap,
            one_e.overlap_derivative, one_e.hcore, one_e.hcore_derivative, options);

        integrals::DensityFittingIntegralData df_corr_owned;
        integrals::DensityFittingMetricFactor j_spec_corr_owned;
        std::vector<double> b_mo_corr_a_owned, b_mo_corr_b_owned;
        if (separate_jk_corr) {
          df_corr_owned = integrals::supports_df_i_cuda(obs_system, df_aux_system)
                              ? integrals::build_density_fitting_integrals_cuda(
                                    device_id, obs_system, df_aux_system, true, true)
                              : integrals::build_density_fitting_integrals(
                                    obs_system, df_aux_system, false, 0.0);
          j_spec_corr_owned = build_metric_spectral_gpu(
              df_corr_owned.metric, df_corr_owned.naux, options.metric_relative_threshold,
              options.compute_forces, options.linalg_plan);
          const auto d_b_ao_c = build_whitened_b_ao_gpu(device_id, ops, stream, df_corr_owned,
                                                        j_spec_corr_owned, nbf);
          b_mo_corr_a_owned = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref.c_alpha,
                                                  df_corr_owned.naux, nbf, ref.n_mo);
          b_mo_corr_b_owned = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref.c_beta,
                                                  df_corr_owned.naux, nbf, ref.n_mo);
        }
        const auto& df_corr = separate_jk_corr ? df_corr_owned : df_jk;
        const auto& j_spec_corr = separate_jk_corr ? j_spec_corr_owned : j_spec_jk;
        const auto& b_mo_corr_a = separate_jk_corr ? b_mo_corr_a_owned : ref.b_mo_alpha;
        const auto& b_mo_corr_b = separate_jk_corr ? b_mo_corr_b_owned : ref.b_mo_beta;

        const auto& val_b_expl = options.frozen_valence_indices_beta.empty()
                                     ? options.frozen_valence_indices
                                     : options.frozen_valence_indices_beta;
        const auto& cv_b_expl = options.frozen_cv_indices_beta.empty()
                                    ? options.frozen_cv_indices
                                    : options.frozen_cv_indices_beta;
        const auto frz_val_a = resolve_cuda_correction_frozen_indices(
            obs_system, one_e.overlap, ref.c_alpha, ref.eps_alpha, ref.n_occ_alpha,
            options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "alpha");
        const auto frz_val_b = resolve_cuda_correction_frozen_indices(
            obs_system, one_e.overlap, ref.c_beta, ref.eps_beta, ref.n_occ_beta, val_b_expl,
            options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "beta");
        const auto frz_cv_a = resolve_cuda_correction_frozen_indices(
            obs_system, one_e.overlap, ref.c_alpha, ref.eps_alpha, ref.n_occ_alpha,
            options.frozen_cv_indices, options.n_frozen_cv, options.cv_frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "alpha");
        const auto frz_cv_b = resolve_cuda_correction_frozen_indices(
            obs_system, one_e.overlap, ref.c_beta, ref.eps_beta, ref.n_occ_beta, cv_b_expl,
            options.n_frozen_cv, options.cv_frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "beta");
        for (std::size_t idx : frz_cv_a) {
          if (!std::binary_search(frz_val_a.begin(), frz_val_a.end(), idx)) {
            throw std::invalid_argument(
                "CUDA UHF ΔCV requires alpha frozen CV orbitals to be a subset of valence core");
          }
        }
        for (std::size_t idx : frz_cv_b) {
          if (!std::binary_search(frz_val_b.begin(), frz_val_b.end(), idx)) {
            throw std::invalid_argument(
                "CUDA UHF ΔCV requires beta frozen CV orbitals to be a subset of valence core");
          }
        }

        out.is_unrestricted = true;
        out.hf_energy = ref.hf_energy;
        out.n_occ = ref.n_occ_alpha;
        out.n_occ_alpha = ref.n_occ_alpha;
        out.n_occ_beta = ref.n_occ_beta;
        out.n_obs_ao = ref.nbf;
        out.n_frozen_valence = frz_val_a.size();
        out.n_frozen_cv = frz_cv_a.size();
        out.mo_coefficients_obs = ref.c_alpha;
        out.mo_coefficients_obs_beta = ref.c_beta;
        out.frozen_valence_indices = frz_val_a;
        out.frozen_valence_indices_beta = frz_val_b;
        out.frozen_cv_indices = frz_cv_a;
        out.frozen_cv_indices_beta = frz_cv_b;
        const auto gap_a =
            measure_frozen_core_boundary_gap_eh(ref.eps_alpha, ref.n_occ_alpha, frz_val_a);
        const auto gap_b =
            measure_frozen_core_boundary_gap_eh(ref.eps_beta, ref.n_occ_beta, frz_val_b);
        if (gap_a.has_value() && gap_b.has_value()) {
          out.has_boundary_shell_gap = true;
          out.boundary_shell_gap_eh = std::min(*gap_a, *gap_b);
        } else if (gap_a.has_value()) {
          out.has_boundary_shell_gap = true;
          out.boundary_shell_gap_eh = *gap_a;
        } else if (gap_b.has_value()) {
          out.has_boundary_shell_gap = true;
          out.boundary_shell_gap_eh = *gap_b;
        }
        out.stability_restarts = ref.stability_restarts;
        out.internal_stability = ref.internal_stability;
        if (frz_cv_a == frz_val_a && frz_cv_b == frz_val_b) {
          const auto val = evaluate_frozen_core_df_ump2_cuda(
              ops, blas_ctx.handle(), stream, obs_system, jk_aux_system, df_aux_system, ref, df_jk,
              j_spec_jk, d_b_ao_jk, df_corr, j_spec_corr, b_mo_corr_a, b_mo_corr_b,
              separate_jk_corr, one_e.overlap_derivative, one_e.hcore_derivative, frz_val_a,
              frz_val_b, options.compute_forces, options.linalg_plan);
          out.mp2_valence_energy = val.corr_energy;
          out.mp2_cv_energy = val.corr_energy;
          out.delta_cv_energy = 0.0;
          if (options.compute_forces) {
            out.mp2_valence_forces = val.corr_forces;
            out.mp2_cv_forces = val.corr_forces;
            out.delta_cv_forces.assign(val.corr_forces.size(), 0.0);
            out.execution_backends =
                F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                                     core::kHybridCudaBackend, core::kHybridCudaBackend};
          } else {
            out.execution_backends =
                F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                     core::kCpuReferenceBackend};
          }
        } else {
          const auto val = evaluate_frozen_core_df_ump2_cuda(
              ops, blas_ctx.handle(), stream, obs_system, jk_aux_system, df_aux_system, ref, df_jk,
              j_spec_jk, d_b_ao_jk, df_corr, j_spec_corr, b_mo_corr_a, b_mo_corr_b,
              separate_jk_corr, one_e.overlap_derivative, one_e.hcore_derivative, frz_val_a,
              frz_val_b, options.compute_forces, options.linalg_plan);
          const auto cv = evaluate_frozen_core_df_ump2_cuda(
              ops, blas_ctx.handle(), stream, obs_system, jk_aux_system, df_aux_system, ref, df_jk,
              j_spec_jk, d_b_ao_jk, df_corr, j_spec_corr, b_mo_corr_a, b_mo_corr_b,
              separate_jk_corr, one_e.overlap_derivative, one_e.hcore_derivative, frz_cv_a,
              frz_cv_b, options.compute_forces, options.linalg_plan);
          out.mp2_valence_energy = val.corr_energy;
          out.mp2_cv_energy = cv.corr_energy;
          out.delta_cv_energy = cv.corr_energy - val.corr_energy;
          if (options.compute_forces) {
            out.mp2_valence_forces = val.corr_forces;
            out.mp2_cv_forces = cv.corr_forces;
            out.delta_cv_forces.resize(cv.corr_forces.size());
            for (std::size_t c = 0; c < cv.corr_forces.size(); ++c) {
              out.delta_cv_forces[c] = cv.corr_forces[c] - val.corr_forces[c];
            }
            out.execution_backends =
                F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                                     core::kHybridCudaBackend, core::kHybridCudaBackend};
          } else {
            out.execution_backends =
                F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                     core::kCpuReferenceBackend};
          }
        }
      } else {
        const auto ref = solve_closed_shell_df_rhf_cuda(
            ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
            one_e.nuclear_repulsion, one_e.nuclear_repulsion_derivative, one_e.overlap,
            one_e.overlap_derivative, one_e.hcore, one_e.hcore_derivative, options);

        integrals::DensityFittingIntegralData df_corr_owned;
        integrals::DensityFittingMetricFactor j_spec_corr_owned;
        std::vector<double> b_mo_corr_owned;
        if (separate_jk_corr) {
          df_corr_owned = integrals::supports_df_i_cuda(obs_system, df_aux_system)
                              ? integrals::build_density_fitting_integrals_cuda(
                                    device_id, obs_system, df_aux_system, true, true)
                              : integrals::build_density_fitting_integrals(
                                    obs_system, df_aux_system, false, 0.0);
          j_spec_corr_owned = build_metric_spectral_gpu(
              df_corr_owned.metric, df_corr_owned.naux, options.metric_relative_threshold,
              options.compute_forces, options.linalg_plan);
          const auto d_b_ao_c = build_whitened_b_ao_gpu(device_id, ops, stream, df_corr_owned,
                                                        j_spec_corr_owned, nbf);
          b_mo_corr_owned = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref.c_mo, df_corr_owned.naux,
                                                nbf, ref.n_mo);
        }
        const auto& df_corr = separate_jk_corr ? df_corr_owned : df_jk;
        const auto& j_spec_corr = separate_jk_corr ? j_spec_corr_owned : j_spec_jk;
        const auto& b_mo_corr = separate_jk_corr ? b_mo_corr_owned : ref.b_mo;

        const auto frz_val = resolve_cuda_correction_frozen_indices(
            obs_system, one_e.overlap, ref.c_mo, ref.eps, ref.n_occ, options.frozen_valence_indices,
            options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "rhf");
        const auto frz_cv = resolve_cuda_correction_frozen_indices(
            obs_system, one_e.overlap, ref.c_mo, ref.eps, ref.n_occ, options.frozen_cv_indices,
            options.n_frozen_cv, options.cv_frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "rhf");
        for (std::size_t idx : frz_cv) {
          if (!std::binary_search(frz_val.begin(), frz_val.end(), idx)) {
            throw std::invalid_argument(
                "CUDA ΔCV requires frozen CV orbitals to form a subset of the valence frozen core");
          }
        }

        out.hf_energy = ref.hf_energy;
        out.n_occ = ref.n_occ;
        out.n_occ_alpha = ref.n_occ;
        out.n_occ_beta = ref.n_occ;
        out.n_obs_ao = ref.nbf;
        out.n_frozen_valence = frz_val.size();
        out.n_frozen_cv = frz_cv.size();
        out.mo_coefficients_obs = ref.c_mo;
        out.frozen_valence_indices = frz_val;
        out.frozen_cv_indices = frz_cv;
        if (const auto gap = measure_frozen_core_boundary_gap_eh(ref.eps, ref.n_occ, frz_val);
            gap.has_value()) {
          out.has_boundary_shell_gap = true;
          out.boundary_shell_gap_eh = *gap;
        }
        out.stability_restarts = ref.stability_restarts;
        out.internal_stability = ref.internal_stability;
        if (frz_cv == frz_val) {
          const auto val = evaluate_frozen_core_df_mp2_cuda(
              ops, stream, obs_system, jk_aux_system, df_aux_system, ref, df_jk, j_spec_jk,
              d_b_ao_jk, df_corr, j_spec_corr, b_mo_corr, separate_jk_corr,
              one_e.overlap_derivative, one_e.hcore_derivative, frz_val, options.compute_forces,
              options.linalg_plan);
          out.mp2_valence_energy = val.corr_energy;
          out.mp2_cv_energy = val.corr_energy;
          out.delta_cv_energy = 0.0;
          if (options.compute_forces) {
            out.mp2_valence_forces = val.corr_forces;
            out.mp2_cv_forces = val.corr_forces;
            out.delta_cv_forces.assign(val.corr_forces.size(), 0.0);
            out.execution_backends =
                F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                                     core::kCudaBackend, core::kHybridCudaBackend};
          } else {
            out.execution_backends =
                F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                     core::kCpuReferenceBackend};
          }
        } else {
          const auto val = evaluate_frozen_core_df_mp2_cuda(
              ops, stream, obs_system, jk_aux_system, df_aux_system, ref, df_jk, j_spec_jk,
              d_b_ao_jk, df_corr, j_spec_corr, b_mo_corr, separate_jk_corr,
              one_e.overlap_derivative, one_e.hcore_derivative, frz_val, options.compute_forces,
              options.linalg_plan);
          const auto cv = evaluate_frozen_core_df_mp2_cuda(
              ops, stream, obs_system, jk_aux_system, df_aux_system, ref, df_jk, j_spec_jk,
              d_b_ao_jk, df_corr, j_spec_corr, b_mo_corr, separate_jk_corr,
              one_e.overlap_derivative, one_e.hcore_derivative, frz_cv, options.compute_forces,
              options.linalg_plan);
          out.mp2_valence_energy = val.corr_energy;
          out.mp2_cv_energy = cv.corr_energy;
          out.delta_cv_energy = cv.corr_energy - val.corr_energy;
          if (options.compute_forces) {
            out.mp2_valence_forces = val.corr_forces;
            out.mp2_cv_forces = cv.corr_forces;
            out.delta_cv_forces.resize(cv.corr_forces.size());
            for (std::size_t c = 0; c < cv.corr_forces.size(); ++c) {
              out.delta_cv_forces[c] = cv.corr_forces[c] - val.corr_forces[c];
            }
            out.execution_backends =
                F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                                     core::kCudaBackend, core::kHybridCudaBackend};
          } else {
            out.execution_backends =
                F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                     core::kCpuReferenceBackend};
          }
        }
      }
      ops.detach_borrowed();
      blas_ctx.reset();
      cudaStreamDestroy(stream);
      return out;
    } catch (...) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      throw;
    }
  } catch (const CudaOomFallback&) {
    return compute_delta_cv_df_mp2_cpu(obs_system, df_aux_system, options);
  }
}

DeltaSrResult compute_delta_sr_df_mp2_cuda_device(const core::System& obs_system,
                                                  const core::System& df_aux_system, int device_id,
                                                  const F12CorrectionOptions& options) {
  try {
    auto cuda_throw = [](cudaError_t err) { check_cuda_corr(err, "CUDA ΔSR device scope"); };
    runtime::CudaDeviceScope device_scope(device_id, cuda_throw);
    runtime::CudaStackGrowthScope stack_growth;
    static_cast<void>(stack_growth.begin());

    cudaStream_t stream = nullptr;
    check_cuda_corr(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags");
    try {
      tensor::CudaContractionContext blas_ctx;
      if (!blas_ctx.prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
          blas_ctx.handle() == nullptr) {
        throw CudaOomFallback("failed to prepare budgeted 4 MiB cuBLAS context for ΔSR");
      }
      tensor::CudaDenseOperations ops;
      ops.attach_borrowed(blas_ctx.handle());

      integrals::X2c1eState owned_x2c;
      const integrals::X2c1eState* x2c_ptr = options.retained_x2c_state;
      if (x2c_ptr == nullptr) {
        auto x2c_opts = options.x2c;
        x2c_opts.linalg_plan = options.linalg_plan;
        owned_x2c = integrals::build_x2c_1e_state(obs_system, options.compute_forces, x2c_opts);
        x2c_ptr = &owned_x2c;
      } else if (options.compute_forces && x2c_ptr->hcore_x2c_derivative.empty()) {
        throw std::invalid_argument(
            "retained X2c1eState passed to CUDA ΔSR with compute_forces=true lacks derivatives");
      }
      const integrals::X2c1eState& x2c = *x2c_ptr;
      const bool separate_jk_corr = (options.df_jk_aux_system != nullptr);
      const core::System& jk_aux_system =
          separate_jk_corr ? *options.df_jk_aux_system : df_aux_system;
      {
        const std::size_t nbf_est = x2c.nbf;
        const std::size_t max_naux =
            std::max(molecule::ao_count(jk_aux_system), molecule::ao_count(df_aux_system));
        // Host preflight counts the AO three-center staging panels only; device preflight
        // charges one whitening set (d_jinv, d_raw_a, d_b_ao) per distinct auxiliary basis.
        const std::size_t host_req_bytes = sizeof(double) * 2 * nbf_est * nbf_est * max_naux;
        const std::size_t one_set_bytes =
            sizeof(double) * (2 * nbf_est * nbf_est * max_naux + max_naux * max_naux);
        const std::size_t dev_req_bytes = separate_jk_corr ? 2 * one_set_bytes : one_set_bytes;
        if (options.host_memory_budget_bytes > 0 &&
            host_req_bytes > options.host_memory_budget_bytes) {
          throw generativeqc::Error(
              GENERATIVEQC_STATUS_OUT_OF_MEMORY,
              "F12 host budget exceeded in f12_delta_sr_cuda_host: required " +
                  std::to_string(host_req_bytes) + " bytes > budget " +
                  std::to_string(options.host_memory_budget_bytes) + " bytes");
        }
        if (options.device_memory_budget_bytes > 0 &&
            dev_req_bytes > options.device_memory_budget_bytes) {
          throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                    "CUDA ΔSR device memory budget exceeded: required " +
                                        std::to_string(dev_req_bytes) + " bytes > budget " +
                                        std::to_string(options.device_memory_budget_bytes) +
                                        " bytes");
        }
      }
      const auto df_jk =
          integrals::supports_df_i_cuda(obs_system, jk_aux_system)
              ? integrals::build_density_fitting_integrals_cuda(device_id, obs_system,
                                                                jk_aux_system, true, true)
              : integrals::build_density_fitting_integrals(obs_system, jk_aux_system, false, 0.0);
      const std::size_t nbf = x2c.nbf;
      const std::size_t naux_jk = df_jk.naux;
      const auto j_spec_jk =
          build_metric_spectral_gpu(df_jk.metric, naux_jk, options.metric_relative_threshold,
                                    options.compute_forces, options.linalg_plan);

      const auto d_b_ao_jk = build_whitened_b_ao_gpu(device_id, ops, stream, df_jk, j_spec_jk, nbf);

      const bool use_uhf = options.unrestricted || (obs_system.multiplicity != 1);
      DeltaSrResult out;
      if (use_uhf) {
        const auto ref_nr = solve_open_shell_df_uhf_cuda(
            ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
            x2c.nuclear_repulsion, x2c.nuclear_repulsion_derivative, x2c.overlap,
            x2c.overlap_derivative, x2c.hcore_nonrel, x2c.hcore_nonrel_derivative, options);

        F12CorrectionOptions x2c_scf_opts = options;
        x2c_scf_opts.initial_density_alpha = ref_nr.d_alpha;
        x2c_scf_opts.initial_density_beta = ref_nr.d_beta;
        GpuDfUhfState ref_x2c;
        bool x2c_warm_used = true;
        try {
          ref_x2c = solve_open_shell_df_uhf_cuda(
              ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
              x2c.nuclear_repulsion, x2c.nuclear_repulsion_derivative, x2c.overlap,
              x2c.overlap_derivative, x2c.hcore_x2c, x2c.hcore_x2c_derivative, x2c_scf_opts);
        } catch (const std::runtime_error&) {
          x2c_warm_used = false;
          x2c_scf_opts.initial_density_alpha.clear();
          x2c_scf_opts.initial_density_beta.clear();
          ref_x2c = solve_open_shell_df_uhf_cuda(
              ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
              x2c.nuclear_repulsion, x2c.nuclear_repulsion_derivative, x2c.overlap,
              x2c.overlap_derivative, x2c.hcore_x2c, x2c.hcore_x2c_derivative, x2c_scf_opts);
        }

        integrals::DensityFittingIntegralData df_corr_owned;
        integrals::DensityFittingMetricFactor j_spec_corr_owned;
        std::vector<double> b_mo_nr_a, b_mo_nr_b, b_mo_x2c_a, b_mo_x2c_b;
        if (separate_jk_corr) {
          df_corr_owned = integrals::supports_df_i_cuda(obs_system, df_aux_system)
                              ? integrals::build_density_fitting_integrals_cuda(
                                    device_id, obs_system, df_aux_system, true, true)
                              : integrals::build_density_fitting_integrals(
                                    obs_system, df_aux_system, false, 0.0);
          j_spec_corr_owned = build_metric_spectral_gpu(
              df_corr_owned.metric, df_corr_owned.naux, options.metric_relative_threshold,
              options.compute_forces, options.linalg_plan);
          const auto d_b_ao_c = build_whitened_b_ao_gpu(device_id, ops, stream, df_corr_owned,
                                                        j_spec_corr_owned, nbf);
          b_mo_nr_a = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref_nr.c_alpha, df_corr_owned.naux,
                                          nbf, ref_nr.n_mo);
          b_mo_nr_b = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref_nr.c_beta, df_corr_owned.naux,
                                          nbf, ref_nr.n_mo);
          b_mo_x2c_a = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref_x2c.c_alpha,
                                           df_corr_owned.naux, nbf, ref_x2c.n_mo);
          b_mo_x2c_b = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref_x2c.c_beta,
                                           df_corr_owned.naux, nbf, ref_x2c.n_mo);
        }
        const auto& df_corr = separate_jk_corr ? df_corr_owned : df_jk;
        const auto& j_spec_corr = separate_jk_corr ? j_spec_corr_owned : j_spec_jk;

        const auto& val_b_expl = options.frozen_valence_indices_beta.empty()
                                     ? options.frozen_valence_indices
                                     : options.frozen_valence_indices_beta;
        const auto frz_nr_a = resolve_cuda_correction_frozen_indices(
            obs_system, x2c.overlap, ref_nr.c_alpha, ref_nr.eps_alpha, ref_nr.n_occ_alpha,
            options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "alpha-nr");
        const auto frz_nr_b = resolve_cuda_correction_frozen_indices(
            obs_system, x2c.overlap, ref_nr.c_beta, ref_nr.eps_beta, ref_nr.n_occ_beta, val_b_expl,
            options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "beta-nr");
        const auto frz_x2c_a = resolve_cuda_correction_frozen_indices(
            obs_system, x2c.overlap, ref_x2c.c_alpha, ref_x2c.eps_alpha, ref_x2c.n_occ_alpha,
            options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "alpha-x2c");
        const auto frz_x2c_b = resolve_cuda_correction_frozen_indices(
            obs_system, x2c.overlap, ref_x2c.c_beta, ref_x2c.eps_beta, ref_x2c.n_occ_beta,
            val_b_expl, options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "beta-x2c");

        const auto mp2_nr = evaluate_frozen_core_df_ump2_cuda(
            ops, blas_ctx.handle(), stream, obs_system, jk_aux_system, df_aux_system, ref_nr, df_jk,
            j_spec_jk, d_b_ao_jk, df_corr, j_spec_corr,
            separate_jk_corr ? b_mo_nr_a : ref_nr.b_mo_alpha,
            separate_jk_corr ? b_mo_nr_b : ref_nr.b_mo_beta, separate_jk_corr,
            x2c.overlap_derivative, x2c.hcore_nonrel_derivative, frz_nr_a, frz_nr_b,
            options.compute_forces, options.linalg_plan);
        const auto mp2_x2c = evaluate_frozen_core_df_ump2_cuda(
            ops, blas_ctx.handle(), stream, obs_system, jk_aux_system, df_aux_system, ref_x2c,
            df_jk, j_spec_jk, d_b_ao_jk, df_corr, j_spec_corr,
            separate_jk_corr ? b_mo_x2c_a : ref_x2c.b_mo_alpha,
            separate_jk_corr ? b_mo_x2c_b : ref_x2c.b_mo_beta, separate_jk_corr,
            x2c.overlap_derivative, x2c.hcore_x2c_derivative, frz_x2c_a, frz_x2c_b,
            options.compute_forces, options.linalg_plan);

        out.is_unrestricted = true;
        out.n_occ = ref_nr.n_occ_alpha;
        out.n_occ_alpha = ref_nr.n_occ_alpha;
        out.n_occ_beta = ref_nr.n_occ_beta;
        out.n_obs_ao = ref_nr.nbf;
        out.mo_coefficients_obs_nonrel = ref_nr.c_alpha;
        out.mo_coefficients_obs_nonrel_beta = ref_nr.c_beta;
        out.mo_coefficients_obs_x2c = ref_x2c.c_alpha;
        out.mo_coefficients_obs_x2c_beta = ref_x2c.c_beta;
        out.frozen_indices_nonrel = frz_nr_a;
        out.frozen_indices_nonrel_beta = frz_nr_b;
        out.frozen_indices_x2c = frz_x2c_a;
        out.frozen_indices_x2c_beta = frz_x2c_b;
        auto combine_cuda_gaps = [](std::optional<double> a, std::optional<double> b, bool& has_out,
                                    double& val_out) {
          if (a.has_value() && b.has_value()) {
            has_out = true;
            val_out = std::min(*a, *b);
          } else if (a.has_value()) {
            has_out = true;
            val_out = *a;
          } else if (b.has_value()) {
            has_out = true;
            val_out = *b;
          }
        };
        combine_cuda_gaps(
            measure_frozen_core_boundary_gap_eh(ref_nr.eps_alpha, ref_nr.n_occ_alpha, frz_nr_a),
            measure_frozen_core_boundary_gap_eh(ref_nr.eps_beta, ref_nr.n_occ_beta, frz_nr_b),
            out.has_boundary_shell_gap_nonrel, out.boundary_shell_gap_eh_nonrel);
        combine_cuda_gaps(
            measure_frozen_core_boundary_gap_eh(ref_x2c.eps_alpha, ref_x2c.n_occ_alpha, frz_x2c_a),
            measure_frozen_core_boundary_gap_eh(ref_x2c.eps_beta, ref_x2c.n_occ_beta, frz_x2c_b),
            out.has_boundary_shell_gap_x2c, out.boundary_shell_gap_eh_x2c);
        out.stability_restarts_nonrel = ref_nr.stability_restarts;
        out.internal_stability_nonrel = ref_nr.internal_stability;
        out.stability_restarts_x2c = ref_x2c.stability_restarts;
        out.internal_stability_x2c = ref_x2c.internal_stability;
        out.x2c_used_warm_start = x2c_warm_used;
        out.hf_nonrel_energy = ref_nr.hf_energy;
        out.hf_x2c_energy = ref_x2c.hf_energy;
        out.delta_sr_hf_energy = ref_x2c.hf_energy - ref_nr.hf_energy;
        out.mp2_nonrel_energy = mp2_nr.corr_energy;
        out.mp2_x2c_energy = mp2_x2c.corr_energy;
        out.delta_sr_mp2_corr_energy = mp2_x2c.corr_energy - mp2_nr.corr_energy;
        out.delta_sr_total_energy = out.delta_sr_hf_energy + out.delta_sr_mp2_corr_energy;
        out.scf_iterations_nonrel = ref_nr.scf_iterations;
        out.scf_iterations_x2c = ref_x2c.scf_iterations;
        if (options.compute_forces) {
          const std::size_t ncoord = ref_nr.hf_forces.size();
          out.delta_sr_hf_forces.resize(ncoord);
          out.total_nonrel_forces.resize(ncoord);
          out.total_x2c_forces.resize(ncoord);
          out.delta_sr_total_forces.resize(ncoord);
          for (std::size_t c = 0; c < ncoord; ++c) {
            out.delta_sr_hf_forces[c] = ref_x2c.hf_forces[c] - ref_nr.hf_forces[c];
            out.total_nonrel_forces[c] = ref_nr.hf_forces[c] + mp2_nr.corr_forces[c];
            out.total_x2c_forces[c] = ref_x2c.hf_forces[c] + mp2_x2c.corr_forces[c];
            out.delta_sr_total_forces[c] = out.total_x2c_forces[c] - out.total_nonrel_forces[c];
          }
          out.execution_backends =
              F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend,
                                   core::kHybridCudaBackend, core::kHybridCudaBackend};
        } else {
          out.execution_backends =
              F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                   core::kCpuReferenceBackend};
        }
      } else {
        // Solve NR DF-RHF on GPU, then warm-start X2C DF-RHF from NR's converged density (#3531).
        const auto ref_nr = solve_closed_shell_df_rhf_cuda(
            ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
            x2c.nuclear_repulsion, x2c.nuclear_repulsion_derivative, x2c.overlap,
            x2c.overlap_derivative, x2c.hcore_nonrel, x2c.hcore_nonrel_derivative, options);

        F12CorrectionOptions x2c_scf_opts = options;
        x2c_scf_opts.initial_density = ref_nr.d_hf;
        GpuDfRhfState ref_x2c;
        bool x2c_warm_used = true;
        try {
          ref_x2c = solve_closed_shell_df_rhf_cuda(
              ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
              x2c.nuclear_repulsion, x2c.nuclear_repulsion_derivative, x2c.overlap,
              x2c.overlap_derivative, x2c.hcore_x2c, x2c.hcore_x2c_derivative, x2c_scf_opts);
        } catch (const std::runtime_error&) {
          x2c_warm_used = false;
          x2c_scf_opts.initial_density.clear();
          ref_x2c = solve_closed_shell_df_rhf_cuda(
              ops, stream, obs_system, jk_aux_system, df_jk, j_spec_jk, d_b_ao_jk, nbf,
              x2c.nuclear_repulsion, x2c.nuclear_repulsion_derivative, x2c.overlap,
              x2c.overlap_derivative, x2c.hcore_x2c, x2c.hcore_x2c_derivative, x2c_scf_opts);
        }

        integrals::DensityFittingIntegralData df_corr_owned;
        integrals::DensityFittingMetricFactor j_spec_corr_owned;
        std::vector<double> b_mo_nr_own, b_mo_x2c_own;
        if (separate_jk_corr) {
          df_corr_owned = integrals::supports_df_i_cuda(obs_system, df_aux_system)
                              ? integrals::build_density_fitting_integrals_cuda(
                                    device_id, obs_system, df_aux_system, true, true)
                              : integrals::build_density_fitting_integrals(
                                    obs_system, df_aux_system, false, 0.0);
          j_spec_corr_owned = build_metric_spectral_gpu(
              df_corr_owned.metric, df_corr_owned.naux, options.metric_relative_threshold,
              options.compute_forces, options.linalg_plan);
          const auto d_b_ao_c = build_whitened_b_ao_gpu(device_id, ops, stream, df_corr_owned,
                                                        j_spec_corr_owned, nbf);
          b_mo_nr_own = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref_nr.c_mo, df_corr_owned.naux,
                                            nbf, ref_nr.n_mo);
          b_mo_x2c_own = build_corr_b_mo_gpu(ops, stream, d_b_ao_c, ref_x2c.c_mo,
                                             df_corr_owned.naux, nbf, ref_x2c.n_mo);
        }
        const auto& df_corr = separate_jk_corr ? df_corr_owned : df_jk;
        const auto& j_spec_corr = separate_jk_corr ? j_spec_corr_owned : j_spec_jk;

        const auto frz_nr = resolve_cuda_correction_frozen_indices(
            obs_system, x2c.overlap, ref_nr.c_mo, ref_nr.eps, ref_nr.n_occ,
            options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "rhf-nr");
        const auto frz_x2c = resolve_cuda_correction_frozen_indices(
            obs_system, x2c.overlap, ref_x2c.c_mo, ref_x2c.eps, ref_x2c.n_occ,
            options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
            options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
            options.linalg_plan, "rhf-x2c");

        const auto mp2_nr = evaluate_frozen_core_df_mp2_cuda(
            ops, stream, obs_system, jk_aux_system, df_aux_system, ref_nr, df_jk, j_spec_jk,
            d_b_ao_jk, df_corr, j_spec_corr, separate_jk_corr ? b_mo_nr_own : ref_nr.b_mo,
            separate_jk_corr, x2c.overlap_derivative, x2c.hcore_nonrel_derivative, frz_nr,
            options.compute_forces, options.linalg_plan);
        const auto mp2_x2c = evaluate_frozen_core_df_mp2_cuda(
            ops, stream, obs_system, jk_aux_system, df_aux_system, ref_x2c, df_jk, j_spec_jk,
            d_b_ao_jk, df_corr, j_spec_corr, separate_jk_corr ? b_mo_x2c_own : ref_x2c.b_mo,
            separate_jk_corr, x2c.overlap_derivative, x2c.hcore_x2c_derivative, frz_x2c,
            options.compute_forces, options.linalg_plan);

        out.is_unrestricted = false;
        out.n_occ = ref_nr.n_occ;
        out.n_occ_alpha = ref_nr.n_occ;
        out.n_occ_beta = ref_nr.n_occ;
        out.n_obs_ao = ref_nr.nbf;
        out.mo_coefficients_obs_nonrel = ref_nr.c_mo;
        out.mo_coefficients_obs_x2c = ref_x2c.c_mo;
        out.frozen_indices_nonrel = frz_nr;
        out.frozen_indices_x2c = frz_x2c;
        if (const auto gap = measure_frozen_core_boundary_gap_eh(ref_nr.eps, ref_nr.n_occ, frz_nr);
            gap.has_value()) {
          out.has_boundary_shell_gap_nonrel = true;
          out.boundary_shell_gap_eh_nonrel = *gap;
        }
        if (const auto gap =
                measure_frozen_core_boundary_gap_eh(ref_x2c.eps, ref_x2c.n_occ, frz_x2c);
            gap.has_value()) {
          out.has_boundary_shell_gap_x2c = true;
          out.boundary_shell_gap_eh_x2c = *gap;
        }
        out.stability_restarts_nonrel = ref_nr.stability_restarts;
        out.internal_stability_nonrel = ref_nr.internal_stability;
        out.stability_restarts_x2c = ref_x2c.stability_restarts;
        out.internal_stability_x2c = ref_x2c.internal_stability;
        out.x2c_used_warm_start = x2c_warm_used;
        out.hf_nonrel_energy = ref_nr.hf_energy;
        out.hf_x2c_energy = ref_x2c.hf_energy;
        out.delta_sr_hf_energy = ref_x2c.hf_energy - ref_nr.hf_energy;
        out.mp2_nonrel_energy = mp2_nr.corr_energy;
        out.mp2_x2c_energy = mp2_x2c.corr_energy;
        out.delta_sr_mp2_corr_energy = mp2_x2c.corr_energy - mp2_nr.corr_energy;
        out.delta_sr_total_energy = out.delta_sr_hf_energy + out.delta_sr_mp2_corr_energy;
        out.scf_iterations_nonrel = ref_nr.scf_iterations;
        out.scf_iterations_x2c = ref_x2c.scf_iterations;

        if (options.compute_forces) {
          const std::size_t ncoord = ref_nr.hf_forces.size();
          out.delta_sr_hf_forces.resize(ncoord);
          out.total_nonrel_forces.resize(ncoord);
          out.total_x2c_forces.resize(ncoord);
          out.delta_sr_total_forces.resize(ncoord);
          for (std::size_t c = 0; c < ncoord; ++c) {
            out.delta_sr_hf_forces[c] = ref_x2c.hf_forces[c] - ref_nr.hf_forces[c];
            out.total_nonrel_forces[c] = ref_nr.hf_forces[c] + mp2_nr.corr_forces[c];
            out.total_x2c_forces[c] = ref_x2c.hf_forces[c] + mp2_x2c.corr_forces[c];
            out.delta_sr_total_forces[c] = out.total_x2c_forces[c] - out.total_nonrel_forces[c];
          }
          out.execution_backends =
              F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                   core::kHybridCudaBackend};
        } else {
          out.execution_backends =
              F12ExecutionBackends{core::kCudaBackend, core::kCudaBackend, core::kCudaBackend,
                                   core::kCpuReferenceBackend};
        }
      }
      ops.detach_borrowed();
      blas_ctx.reset();
      cudaStreamDestroy(stream);
      out.executed_on_cuda = true;
      return out;
    } catch (...) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      throw;
    }
  } catch (const CudaOomFallback&) {
    return compute_delta_sr_df_mp2_cpu(obs_system, df_aux_system, options);
  }
}

}  // namespace generativeqc::f12
