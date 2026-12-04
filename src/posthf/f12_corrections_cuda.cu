#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/f12_corrections.hpp"
#include "response/resident_krylov.hpp"
#include "response/resident_minres.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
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

CorrDeviceBuffer<double> upload_host_vec(std::span<const double> host, cudaStream_t stream) {
  CorrDeviceBuffer<double> dev(host.size());
  if (!host.empty()) {
    check_cuda_corr(cudaMemcpyAsync(dev.data(), host.data(), host.size() * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync H2D");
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

void copy_d2h_sync(std::span<double> dst, const double* src, cudaStream_t stream) {
  if (!dst.empty()) {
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

bool solve_diis_system_host(std::vector<double> a, std::vector<double>& b, std::size_t n) {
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
    if (!std::isfinite(best) || best < 1.0e-14) return false;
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

struct MetricSpectralGpu {
  std::size_t naux{0};
  std::vector<double> values;
  std::vector<double> vectors;
  std::vector<double> inv_sqrt;
  std::vector<bool> kept;
};

MetricSpectralGpu build_metric_spectral_gpu(const std::vector<double>& metric, std::size_t naux,
                                            double rel_threshold,
                                            const tensor::CpuLinalgPlan& plan) {
  std::vector<double> sym(naux * naux, 0.0);
  for (std::size_t i = 0; i < naux; ++i) {
    for (std::size_t j = 0; j < naux; ++j) {
      sym[i * naux + j] = 0.5 * (metric[i * naux + j] + metric[j * naux + i]);
    }
  }
  auto eig = tensor::cpu_symmetric_eigen(std::move(sym), naux, plan);
  double max_ev = 0.0;
  for (double v : eig.values) max_ev = std::max(max_ev, v);
  if (!std::isfinite(max_ev) || max_ev <= 0.0) {
    throw std::runtime_error("DF Coulomb metric has no positive eigenvalues");
  }
  const double cutoff = std::max(1.0e-15, rel_threshold * max_ev);
  MetricSpectralGpu info;
  info.naux = naux;
  info.values = std::move(eig.values);
  info.vectors = std::move(eig.vectors);
  info.kept.assign(naux, false);
  info.inv_sqrt.assign(naux * naux, 0.0);
  std::size_t kept_count = 0;
  for (std::size_t k = 0; k < naux; ++k) {
    if (info.values[k] <= cutoff) continue;
    info.kept[k] = true;
    ++kept_count;
    const double w = 1.0 / std::sqrt(info.values[k]);
    for (std::size_t i = 0; i < naux; ++i) {
      const double uik = info.vectors[i * naux + k] * w;
      for (std::size_t j = 0; j < naux; ++j) {
        info.inv_sqrt[i * naux + j] += uik * info.vectors[j * naux + k];
      }
    }
  }
  if (kept_count == 0) {
    throw std::runtime_error(
        "DF Coulomb metric retained zero auxiliary modes above metric_relative_threshold");
  }
  return info;
}

void accumulate_df_b_derivative_gpu(const core::System& obs_system,
                                    const core::System& df_aux_system,
                                    const std::vector<double>& y_b,
                                    const std::vector<double>& raw_a,
                                    const MetricSpectralGpu& j_spec, std::size_t nbf,
                                    std::vector<double>& grad, const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = j_spec.naux;
  const std::size_t nbf_sq = nbf * nbf;

  std::vector<double> bar_a(naux * nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'N', naux, nbf_sq, naux, j_spec.inv_sqrt.data(), y_b.data(), bar_a.data(),
                   1.0, 0.0, plan);

  std::vector<double> bar_w(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, nbf_sq, y_b.data(), raw_a.data(), bar_w.data(), 1.0, 0.0,
                   plan);
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = p + 1; q < naux; ++q) {
      const double sym = 0.5 * (bar_w[p * naux + q] + bar_w[q * naux + p]);
      bar_w[p * naux + q] = sym;
      bar_w[q * naux + p] = sym;
    }
  }
  std::vector<double> tmp(naux * naux, 0.0), w_eig(naux * naux, 0.0);
  tensor::cpu_gemm('T', 'N', naux, naux, naux, j_spec.vectors.data(), bar_w.data(), tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'N', naux, naux, naux, tmp.data(), j_spec.vectors.data(), w_eig.data(), 1.0,
                   0.0, plan);
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = 0; q < naux; ++q) {
      double coeff = 0.0;
      if (j_spec.kept[p] && j_spec.kept[q]) {
        const double lp = j_spec.values[p];
        const double lq = j_spec.values[q];
        const double fp = 1.0 / std::sqrt(lp);
        const double fq = 1.0 / std::sqrt(lq);
        const double diff = lp - lq;
        coeff = (std::abs(diff) > 1.0e-12 * std::max(lp, lq))
                    ? ((fp - fq) / diff)
                    : (-0.5 * std::pow(0.5 * (lp + lq), -1.5));
      } else if (j_spec.kept[p] != j_spec.kept[q]) {
        const double lp = j_spec.values[p];
        const double lq = j_spec.values[q];
        const double diff = lp - lq;
        const double scale = std::max({std::abs(lp), std::abs(lq), 1.0e-15});
        if (std::abs(diff) <= 1.0e-12 * scale) {
          throw std::runtime_error(
              "DF Coulomb metric derivative is ill-conditioned across metric_relative_threshold");
        }
        const double fp = j_spec.kept[p] ? (1.0 / std::sqrt(lp)) : 0.0;
        const double fq = j_spec.kept[q] ? (1.0 / std::sqrt(lq)) : 0.0;
        coeff = (fp - fq) / diff;
      }
      w_eig[p * naux + q] *= coeff;
    }
  }
  std::vector<double> bar_j(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, naux, j_spec.vectors.data(), w_eig.data(), tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', naux, naux, naux, tmp.data(), j_spec.vectors.data(), bar_j.data(), 1.0,
                   0.0, plan);

  std::vector<double> bar_a_ao_aux(nbf_sq * naux, 0.0);
  for (std::size_t q = 0; q < naux; ++q) {
    const double* src = bar_a.data() + q * nbf_sq;
    for (std::size_t ij = 0; ij < nbf_sq; ++ij) {
      bar_a_ao_aux[ij * naux + q] = src[ij];
    }
  }
  const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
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
        d_ones_(upload_host_vec(std::vector<double>(naux, 1.0), stream)),
        d_q_(naux),
        d_u_ov_(naux * dim_),
        d_v_ov_(naux * dim_),
        d_t_oo_(naux * n_occ * n_occ) {
    std::vector<double> inv_diag(dim_, 0.0);
    for (std::size_t i = 0; i < dim_; ++i) {
      inv_diag[i] = 1.0 / std::max(std::abs(diag_host[i]), 1.0e-2);
    }
    copy_h2d(d_diag_.data(), diag_host, stream_);
    copy_h2d(d_inv_diag_.data(), inv_diag, stream_);
  }

  std::size_t dimension() const noexcept override { return dim_; }
  std::size_t vector_slots() const noexcept override { return response::kMinresVectorSlots; }
  std::size_t owned_resident_bytes() const noexcept override {
    return sizeof(double) * (d_slots_.size() + d_diag_.size() + d_inv_diag_.size() +
                             d_b_oo_.size() + d_b_ov_.size() + d_b_vv_.size() + d_ones_.size() +
                             d_q_.size() + d_u_ov_.size() + d_v_ov_.size() + d_t_oo_.size());
  }

  void upload(std::size_t slot, std::span<const double> values) override {
    copy_h2d(slot_ptr(slot), values, stream_);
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
  std::vector<double> c_mo;
  std::vector<double> eps;
  std::vector<double> d_hf;
  std::vector<double> b_mo;
  std::vector<double> hf_forces;
};

// Solve closed-shell DF-RHF on GPU with optional warm-start AO density (NR -> SR warm-start)
// using device-resident B_ao [naux, nbf*nbf] and batched cuBLAS J/K builds (#3531).
GpuDfRhfState solve_closed_shell_df_rhf_cuda(
    const tensor::CudaDenseOperations& handle, cudaStream_t stream, const core::System& obs_system,
    const core::System& df_aux_system, const integrals::DensityFittingIntegralData& df,
    const MetricSpectralGpu& j_spec, const CorrDeviceBuffer<double>& d_b_ao, std::size_t nbf,
    double nuclear_repulsion, const std::vector<double>& nuclear_repulsion_deriv,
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
  std::vector<double> scaled_s(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] <= 1.0e-10) continue;
    kept.push_back(k);
    const double w = 1.0 / std::sqrt(s_eig.values[k]);
    for (std::size_t i = 0; i < nbf; ++i) scaled_s[i * nbf + k] = s_eig.vectors[i * nbf + k] * w;
  }
  std::vector<double> sym_inv_sqrt(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, scaled_s.data(), s_eig.vectors.data(),
                   sym_inv_sqrt.data(), 1.0, 0.0, plan);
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
    std::vector<double> tmp(nbf * n_mo, 0.0), fo(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, f.data(), ortho.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), fo.data(), 1.0, 0.0,
                     plan);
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
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c.data(), 1.0,
                     0.0, plan);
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

  CorrDeviceBuffer<double> d_dens(nbf_sq);
  CorrDeviceBuffer<double> d_cocc(nbf * n_occ);
  CorrDeviceBuffer<double> d_aux_q(naux);
  CorrDeviceBuffer<double> d_jmat(nbf_sq);
  CorrDeviceBuffer<double> d_kmat(nbf_sq);
  // Batched half-exchange H[p, i, nu] = sum_mu C_occ[mu, i] B_ao[p, mu, nu] -> [naux*n_occ, nbf].
  CorrDeviceBuffer<double> d_half_k(naux * n_occ * nbf);

  std::vector<double> c_mo, eps, c_occ, d_hf;
  std::vector<double> j_host(nbf_sq, 0.0), k_host(nbf_sq, 0.0), fock(nbf_sq, 0.0);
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
    CorrDeviceBuffer<double> d_ones(upload_host_vec(std::vector<double>(naux, 1.0), stream));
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
  std::vector<std::vector<double>> diis_f, diis_e;
  double prev_e = std::numeric_limits<double>::quiet_NaN();
  bool converged = false;
  std::size_t scf_iters = 0;
  const long long sq_stride = static_cast<long long>(nbf_sq);
  const long long occ_stride = static_cast<long long>(n_occ * nbf);

  for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
    copy_h2d(d_dens.data(), d_hf, stream);
    copy_h2d(d_cocc.data(), c_occ, stream);
    // J = B^T (2 * B * D) on GPU.
    gpu_rm_gemv(handle, false, naux, nbf_sq, 2.0, d_b_ao.data(), d_dens.data(), 0.0,
                d_aux_q.data());
    gpu_rm_gemv(handle, true, naux, nbf_sq, 1.0, d_b_ao.data(), d_aux_q.data(), 0.0, d_jmat.data());
    // K = sum_p (C_occ^T B_p)^T (C_occ^T B_p) in ONE batched GEMM + ONE tall-skinny GEMM!
    gpu_rm_gemm_batched(handle, true, false, n_occ, nbf, nbf, 1.0, d_cocc.data(), 0, d_b_ao.data(),
                        sq_stride, 0.0, d_half_k.data(), occ_stride, naux);
    gpu_rm_gemm(handle, true, false, nbf, nbf, naux * n_occ, 1.0, d_half_k.data(), d_half_k.data(),
                0.0, d_kmat.data());
    copy_d2h_sync(j_host, d_jmat.data(), stream);
    copy_d2h_sync(k_host, d_kmat.data(), stream);

    double elec = 0.0;
    for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
      fock[idx] = hcore[idx] + j_host[idx] - k_host[idx];
      elec += d_hf[idx] * (hcore[idx] + fock[idx]);
    }
    const double energy = nuclear_repulsion + elec;

    // Orthonormal commutator error S^{-1/2} (F D S - S D F) S^{-1/2}.
    std::vector<double> fd(nbf_sq, 0.0), fds(nbf_sq, 0.0), cm(nbf_sq, 0.0), t1(nbf_sq, 0.0),
        err(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fock.data(), d_hf.data(), fd.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fd.data(), overlap.data(), fds.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < nbf; ++j) cm[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
    }
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, cm.data(), sym_inv_sqrt.data(), t1.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, sym_inv_sqrt.data(), t1.data(), err.data(), 1.0, 0.0,
                     plan);
    double comm = 0.0;
    for (double v : err) comm = std::max(comm, std::abs(v));
    const double de = std::isfinite(prev_e) ? std::abs(energy - prev_e) : 1.0;
    prev_e = energy;

    if (iter > 1 && de < options.scf_energy_tolerance && comm < options.scf_commutator_tolerance) {
      std::vector<double> c_cand, eps_cand, c_occ_cand, d_cand;
      diag_fock(fock, c_cand, eps_cand);
      build_d(c_cand, c_occ_cand, d_cand);
      double max_d_diff = 0.0;
      for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
        max_d_diff = std::max(max_d_diff, std::abs(d_cand[idx] - d_hf[idx]));
      }
      const double aufbau_tol = std::max(1.0e-9, 10.0 * options.scf_commutator_tolerance);
      if (std::isfinite(max_d_diff) && max_d_diff <= aufbau_tol) {
        c_mo = std::move(c_cand);
        eps = std::move(eps_cand);
        c_occ = std::move(c_occ_cand);
        d_hf = std::move(d_cand);
        scf_iters = iter;
        converged = true;
        break;
      }
    }

    if (diis_f.size() == kMaxDiis) {
      diis_f.erase(diis_f.begin());
      diis_e.erase(diis_e.begin());
    }
    diis_f.push_back(fock);
    diis_e.push_back(std::move(err));
    std::vector<double> f_use = fock;
    if (diis_f.size() >= 2) {
      const std::size_t m = diis_f.size();
      const std::size_t dim = m + 1;
      std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
      double max_diag = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i; j < m; ++j) {
          double dot = 0.0;
          for (std::size_t k = 0; k < nbf_sq; ++k) dot += diis_e[i][k] * diis_e[j][k];
          bmat[i * dim + j] = dot;
          bmat[j * dim + i] = dot;
        }
        max_diag = std::max(max_diag, std::abs(bmat[i * dim + i]));
      }
      const double inv_scale = (max_diag > 1.0e-30) ? (1.0 / max_diag) : 1.0;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
        bmat[i * dim + m] = -1.0;
        bmat[m * dim + i] = -1.0;
      }
      rhs[m] = -1.0;
      if (solve_diis_system_host(bmat, rhs, dim)) {
        std::fill(f_use.begin(), f_use.end(), 0.0);
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t k = 0; k < nbf_sq; ++k) f_use[k] += rhs[i] * diis_f[i][k];
        }
      }
    }
    diag_fock(f_use, c_mo, eps);
    build_d(c_mo, c_occ, d_hf);
  }
  if (!converged) {
    throw std::runtime_error("closed-shell CUDA DF-RHF failed to converge");
  }

  // Batched MO transform B_mo[p] = C_mo^T B_ao[p] C_mo on GPU!
  const auto d_cmo = upload_host_vec(c_mo, stream);
  CorrDeviceBuffer<double> d_half_mo(naux * nbf * n_mo);
  CorrDeviceBuffer<double> d_b_mo(naux * n_mo * n_mo);
  gpu_rm_gemm_batched(handle, false, false, nbf, n_mo, nbf, 1.0, d_b_ao.data(), sq_stride,
                      d_cmo.data(), 0, 0.0, d_half_mo.data(), static_cast<long long>(nbf * n_mo),
                      naux);
  gpu_rm_gemm_batched(handle, true, false, n_mo, n_mo, nbf, 1.0, d_cmo.data(), 0, d_half_mo.data(),
                      static_cast<long long>(nbf * n_mo), 0.0, d_b_mo.data(),
                      static_cast<long long>(n_mo * n_mo), naux);
  std::vector<double> b_mo(naux * n_mo * n_mo, 0.0);
  copy_d2h_sync(b_mo, d_b_mo.data(), stream);

  GpuDfRhfState out;
  out.hf_energy = prev_e;
  out.nbf = nbf;
  out.n_mo = n_mo;
  out.n_occ = n_occ;
  out.naux = naux;
  out.scf_iterations = scf_iters;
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
    accumulate_df_b_derivative_gpu(obs_system, df_aux_system, y_hf, df.three_center, j_spec, nbf,
                                   grad, plan);
    out.hf_forces.resize(ncoord);
    for (std::size_t c = 0; c < ncoord; ++c) out.hf_forces[c] = -grad[c];
  }
  return out;
}

struct GpuDfMp2CorrResult {
  double corr_energy{0.0};
  std::vector<double> corr_forces;
};

// Evaluate frozen-core DF-MP2 energy + analytic nuclear forces using device-resident cuBLAS
// pair contractions and device-resident Paige-Saunders preconditioned MINRES CPHF (#3531).
GpuDfMp2CorrResult evaluate_frozen_core_df_mp2_cuda(
    const tensor::CudaDenseOperations& handle, cudaStream_t stream, const core::System& obs_system,
    const core::System& df_aux_system, const GpuDfRhfState& ref,
    const integrals::DensityFittingIntegralData& df, const MetricSpectralGpu& j_spec,
    const CorrDeviceBuffer<double>& d_b_ao, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore_deriv, std::size_t n_frozen, bool compute_forces,
    const tensor::CpuLinalgPlan& plan) {
  if (n_frozen >= ref.n_occ) {
    throw std::invalid_argument("n_frozen must be strictly less than n_occ");
  }
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_act = n_occ - n_frozen;
  const std::size_t n_vir = n_mo - n_occ;
  const std::size_t naux = ref.naux;
  const std::size_t av = n_act * n_vir;
  const std::size_t vv = n_vir * n_vir;

  std::vector<double> b_av(naux * av, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bp = ref.b_mo.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        b_av[(p * n_act + i) * n_vir + a] = bp[(n_frozen + i) * n_mo + (n_occ + a)];
      }
    }
  }
  // Compute full active (ia|jb) = B_av^T * B_av [av, av] on GPU in ONE cuBLAS DGEMM!
  const auto d_b_av = upload_host_vec(b_av, stream);
  CorrDeviceBuffer<double> d_g_full(av * av);
  gpu_rm_gemm(handle, true, false, av, av, naux, 1.0, d_b_av.data(), d_b_av.data(), 0.0,
              d_g_full.data());
  std::vector<double> g_full(av * av, 0.0);
  copy_d2h_sync(g_full, d_g_full.data(), stream);

  GpuDfMp2CorrResult res;
  if (!compute_forces) {
    double e_mp2 = 0.0;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        const double e_ij = ref.eps[n_frozen + i] + ref.eps[n_frozen + j];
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
      const double e_ij = ref.eps[n_frozen + i] + ref.eps[n_frozen + j];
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
  CorrDeviceBuffer<double> d_gamma_ov(naux * av);
  gpu_rm_gemm(handle, false, false, naux, av, av, 2.0, d_b_av.data(), d_l2_mat.data(), 0.0,
              d_gamma_ov.data());
  std::vector<double> gamma_ov(naux * av, 0.0);
  copy_d2h_sync(gamma_ov, d_gamma_ov.data(), stream);

  std::vector<double> p2(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = 0; j < n_act; ++j) {
      double acc = 0.0;
      for (std::size_t k = 0; k < n_act; ++k) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            acc += t2_full[(i * n_act + k) * vv + a * n_vir + b] *
                   l2_full[(j * n_act + k) * vv + a * n_vir + b];
          }
        }
      }
      p2[(n_frozen + i) * n_mo + (n_frozen + j)] = -2.0 * acc;
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      double acc = 0.0;
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = 0; j < n_act; ++j) {
          for (std::size_t c = 0; c < n_vir; ++c) {
            acc += t2_full[(i * n_act + j) * vv + a * n_vir + c] *
                   l2_full[(i * n_act + j) * vv + b * n_vir + c];
          }
        }
      }
      p2[(n_occ + a) * n_mo + (n_occ + b)] = 2.0 * acc;
    }
  }

  // Non-separable Lagrangian M[q, r] via B_mo and Gamma_ov.
  std::vector<double> m_mat(n_mo * n_mo, 0.0);
  std::vector<double> b_qa(n_mo * n_vir, 0.0), b_qi(n_mo * n_act, 0.0);
  std::vector<double> m_q_act(n_mo * n_act, 0.0), m_q_vir(n_mo * n_vir, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bp = ref.b_mo.data() + p * n_mo * n_mo;
    const double* gp = gamma_ov.data() + p * av;
    for (std::size_t q = 0; q < n_mo; ++q) {
      for (std::size_t a = 0; a < n_vir; ++a) b_qa[q * n_vir + a] = bp[q * n_mo + (n_occ + a)];
      for (std::size_t i = 0; i < n_act; ++i) b_qi[q * n_act + i] = bp[q * n_mo + (n_frozen + i)];
    }
    tensor::cpu_gemm('N', 'T', n_mo, n_act, n_vir, b_qa.data(), gp, m_q_act.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_vir, n_act, b_qi.data(), gp, m_q_vir.data(), 1.0, 0.0, plan);
    for (std::size_t q = 0; q < n_mo; ++q) {
      for (std::size_t i = 0; i < n_act; ++i)
        m_mat[q * n_mo + (n_frozen + i)] += m_q_act[q * n_act + i];
      for (std::size_t a = 0; a < n_vir; ++a)
        m_mat[q * n_mo + (n_occ + a)] += m_q_vir[q * n_vir + a];
    }
  }
  for (std::size_t f = 0; f < n_frozen; ++f) {
    for (std::size_t i = 0; i < n_act; ++i) {
      const std::size_t ai = n_frozen + i;
      const double denom = ref.eps[f] - ref.eps[ai];
      if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
        throw std::runtime_error("degenerate frozen-active orbital gap in CUDA DF-MP2 gradient");
      }
      const double val = (m_mat[ai * n_mo + f] - m_mat[f * n_mo + ai]) / denom;
      p2[f * n_mo + ai] = val;
      p2[ai * n_mo + f] = val;
    }
  }

  // Batched MO-space Fock response G_mo(d_mo) on GPU.
  const auto d_b_mo = upload_host_vec(ref.b_mo, stream);
  const auto d_ones = upload_host_vec(std::vector<double>(naux, 1.0), stream);
  auto build_fock_response_mo_gpu = [&](const std::vector<double>& d_mo) {
    const auto d_dmo = upload_host_vec(d_mo, stream);
    const std::size_t mo_sq = n_mo * n_mo;
    const long long mo_stride = static_cast<long long>(mo_sq);
    CorrDeviceBuffer<double> d_q(naux);
    CorrDeviceBuffer<double> d_g(mo_sq);
    CorrDeviceBuffer<double> d_t1(naux * mo_sq);
    CorrDeviceBuffer<double> d_t2(naux * mo_sq);
    gpu_rm_gemv(handle, false, naux, mo_sq, 2.0, d_b_mo.data(), d_dmo.data(), 0.0, d_q.data());
    gpu_rm_gemv(handle, true, naux, mo_sq, 1.0, d_b_mo.data(), d_q.data(), 0.0, d_g.data());
    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_b_mo.data(), mo_stride,
                        d_dmo.data(), 0, 0.0, d_t1.data(), mo_stride, naux);
    gpu_rm_gemm_batched(handle, false, false, n_mo, n_mo, n_mo, 1.0, d_t1.data(), mo_stride,
                        d_b_mo.data(), mo_stride, 0.0, d_t2.data(), mo_stride, naux);
    gpu_rm_gemv(handle, true, naux, mo_sq, -1.0, d_t2.data(), d_ones.data(), 1.0, d_g.data());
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

  // Extract DF MO blocks and solve CPHF Z-vector completely device-resident via MINRES (#3531).
  std::vector<double> b_oo(naux * n_occ * n_occ, 0.0);
  std::vector<double> b_ov_full(naux * n_ov, 0.0);
  std::vector<double> b_vv(naux * vv, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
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

  CudaCphfMinresBackend minres_backend(handle, stream, n_occ, n_vir, naux, diag_precond, b_oo,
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

  // Batched GPU assembly of separable + non-separable DF B-derivative weights Y_mp2!
  const auto d_dhf = upload_host_vec(ref.d_hf, stream);
  const auto d_p2ao = upload_host_vec(p2_ao, stream);
  CorrDeviceBuffer<double> d_qd(naux), d_qp2(naux);
  gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_dhf.data(), 0.0, d_qd.data());
  gpu_rm_gemv(handle, false, naux, nbf_sq, 1.0, d_b_ao.data(), d_p2ao.data(), 0.0, d_qp2.data());
  std::vector<double> q_d(naux, 0.0), q_p2(naux, 0.0);
  copy_d2h_sync(q_d, d_qd.data(), stream);
  copy_d2h_sync(q_p2, d_qp2.data(), stream);

  std::vector<double> c_act(nbf * n_act, 0.0), c_vir(nbf * n_vir, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_act; ++i)
      c_act[mu * n_act + i] = ref.c_mo[mu * n_mo + n_frozen + i];
    for (std::size_t a = 0; a < n_vir; ++a) c_vir[mu * n_vir + a] = ref.c_mo[mu * n_mo + n_occ + a];
  }
  const auto d_c_act = upload_host_vec(c_act, stream);
  const auto d_c_vir = upload_host_vec(c_vir, stream);

  const long long sq_stride = static_cast<long long>(nbf_sq);
  CorrDeviceBuffer<double> d_db(naux * nbf_sq), d_dbp(naux * nbf_sq);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_dhf.data(), 0, d_b_ao.data(),
                      sq_stride, 0.0, d_db.data(), sq_stride, naux);
  gpu_rm_gemm_batched(handle, false, false, nbf, nbf, nbf, 1.0, d_db.data(), sq_stride,
                      d_p2ao.data(), 0, 0.0, d_dbp.data(), sq_stride, naux);

  CorrDeviceBuffer<double> d_tmp_ga(naux * nbf * n_vir), d_nonsep(naux * nbf_sq);
  gpu_rm_gemm_batched(handle, false, false, nbf, n_vir, n_act, 1.0, d_c_act.data(), 0,
                      d_gamma_ov.data(), static_cast<long long>(av), 0.0, d_tmp_ga.data(),
                      static_cast<long long>(nbf * n_vir), naux);
  gpu_rm_gemm_batched(handle, false, true, nbf, nbf, n_vir, 1.0, d_tmp_ga.data(),
                      static_cast<long long>(nbf * n_vir), d_c_vir.data(), 0, 0.0, d_nonsep.data(),
                      sq_stride, naux);

  std::vector<double> dbp_host(naux * nbf_sq, 0.0), nonsep_host(naux * nbf_sq, 0.0);
  copy_d2h_sync(dbp_host, d_dbp.data(), stream);
  copy_d2h_sync(nonsep_host, d_nonsep.data(), stream);

  std::vector<double> y_mp2(naux * nbf_sq, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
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
  accumulate_df_b_derivative_gpu(obs_system, df_aux_system, y_mp2, df.three_center, j_spec, nbf,
                                 grad, plan);

  res.corr_forces.resize(ncoord);
  for (std::size_t c = 0; c < ncoord; ++c) res.corr_forces[c] = -grad[c];
  return res;
}

}  // namespace

DeltaCvResult compute_delta_cv_df_mp2_cuda_device(const core::System& obs_system,
                                                  const core::System& df_aux_system, int device_id,
                                                  const F12CorrectionOptions& options) {
  if (options.n_frozen_cv > options.n_frozen_valence) {
    throw std::invalid_argument("ΔCV requires n_frozen_cv <= n_frozen_valence");
  }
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
      const auto one_e = integrals::build_integrals(obs_system, options.compute_forces, false);
      const auto df =
          integrals::build_density_fitting_integrals(obs_system, df_aux_system, false, 0.0);
      const std::size_t nbf = one_e.nbf;
      const std::size_t naux = df.naux;
      const auto j_spec = build_metric_spectral_gpu(
          df.metric, naux, options.metric_relative_threshold, options.linalg_plan);

      // Build whitened B_ao = J^{-1/2} A^T on GPU in one CudaDenseOperations product.
      const auto d_jinv = upload_host_vec(j_spec.inv_sqrt, stream);
      const auto d_raw_a = upload_host_vec(df.three_center, stream);
      CorrDeviceBuffer<double> d_b_ao(naux * nbf * nbf);
      gpu_rm_gemm(ops, false, true, naux, nbf * nbf, naux, 1.0, d_jinv.data(), d_raw_a.data(), 0.0,
                  d_b_ao.data());

      const auto ref = solve_closed_shell_df_rhf_cuda(
          ops, stream, obs_system, df_aux_system, df, j_spec, d_b_ao, nbf, one_e.nuclear_repulsion,
          one_e.nuclear_repulsion_derivative, one_e.overlap, one_e.overlap_derivative, one_e.hcore,
          one_e.hcore_derivative, options);

      DeltaCvResult out;
      out.hf_energy = ref.hf_energy;
      out.n_occ = ref.n_occ;
      out.n_frozen_valence = options.n_frozen_valence;
      out.n_frozen_cv = options.n_frozen_cv;
      if (options.n_frozen_cv == options.n_frozen_valence) {
        const auto val = evaluate_frozen_core_df_mp2_cuda(
            ops, stream, obs_system, df_aux_system, ref, df, j_spec, d_b_ao,
            one_e.overlap_derivative, one_e.hcore_derivative, options.n_frozen_valence, false,
            options.linalg_plan);
        out.mp2_valence_energy = val.corr_energy;
        out.mp2_cv_energy = val.corr_energy;
        out.delta_cv_energy = 0.0;
        if (options.compute_forces) {
          const std::size_t ncoord = obs_system.atoms.size() * 3;
          out.mp2_valence_forces.assign(ncoord, 0.0);
          out.mp2_cv_forces.assign(ncoord, 0.0);
          out.delta_cv_forces.assign(ncoord, 0.0);
        }
      } else {
        const auto val = evaluate_frozen_core_df_mp2_cuda(
            ops, stream, obs_system, df_aux_system, ref, df, j_spec, d_b_ao,
            one_e.overlap_derivative, one_e.hcore_derivative, options.n_frozen_valence,
            options.compute_forces, options.linalg_plan);
        const auto cv = evaluate_frozen_core_df_mp2_cuda(
            ops, stream, obs_system, df_aux_system, ref, df, j_spec, d_b_ao,
            one_e.overlap_derivative, one_e.hcore_derivative, options.n_frozen_cv,
            options.compute_forces, options.linalg_plan);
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
      const auto df =
          integrals::build_density_fitting_integrals(obs_system, df_aux_system, false, 0.0);
      const std::size_t nbf = x2c.nbf;
      const std::size_t naux = df.naux;
      const auto j_spec = build_metric_spectral_gpu(
          df.metric, naux, options.metric_relative_threshold, options.linalg_plan);

      const auto d_jinv = upload_host_vec(j_spec.inv_sqrt, stream);
      const auto d_raw_a = upload_host_vec(df.three_center, stream);
      CorrDeviceBuffer<double> d_b_ao(naux * nbf * nbf);
      gpu_rm_gemm(ops, false, true, naux, nbf * nbf, naux, 1.0, d_jinv.data(), d_raw_a.data(), 0.0,
                  d_b_ao.data());

      // Solve NR DF-RHF on GPU, then warm-start X2C DF-RHF from NR's converged density (#3531).
      const auto ref_nr = solve_closed_shell_df_rhf_cuda(
          ops, stream, obs_system, df_aux_system, df, j_spec, d_b_ao, nbf, x2c.nuclear_repulsion,
          x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_nonrel,
          x2c.hcore_nonrel_derivative, options);

      F12CorrectionOptions x2c_scf_opts = options;
      x2c_scf_opts.initial_density = ref_nr.d_hf;
      GpuDfRhfState ref_x2c;
      try {
        ref_x2c = solve_closed_shell_df_rhf_cuda(
            ops, stream, obs_system, df_aux_system, df, j_spec, d_b_ao, nbf, x2c.nuclear_repulsion,
            x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_x2c,
            x2c.hcore_x2c_derivative, x2c_scf_opts);
      } catch (const std::runtime_error&) {
        x2c_scf_opts.initial_density.clear();
        ref_x2c = solve_closed_shell_df_rhf_cuda(
            ops, stream, obs_system, df_aux_system, df, j_spec, d_b_ao, nbf, x2c.nuclear_repulsion,
            x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_x2c,
            x2c.hcore_x2c_derivative, x2c_scf_opts);
      }

      const auto mp2_nr = evaluate_frozen_core_df_mp2_cuda(
          ops, stream, obs_system, df_aux_system, ref_nr, df, j_spec, d_b_ao,
          x2c.overlap_derivative, x2c.hcore_nonrel_derivative, options.n_frozen_valence,
          options.compute_forces, options.linalg_plan);
      const auto mp2_x2c = evaluate_frozen_core_df_mp2_cuda(
          ops, stream, obs_system, df_aux_system, ref_x2c, df, j_spec, d_b_ao,
          x2c.overlap_derivative, x2c.hcore_x2c_derivative, options.n_frozen_valence,
          options.compute_forces, options.linalg_plan);

      DeltaSrResult out;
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
    return compute_delta_sr_df_mp2_cpu(obs_system, df_aux_system, options);
  }
}

}  // namespace generativeqc::f12
