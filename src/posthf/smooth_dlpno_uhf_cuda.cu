#include "posthf/smooth_dlpno_uhf.hpp"

#if GENERATIVEQC_HAS_CUDA

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_smooth_uhf_pno_cpu.hpp"
#include "f12/generated_smooth_uhf_pno_cuda.cuh"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {
namespace {

namespace cpu_aot = generativeqc::cc::smooth_uhf_pno_aot;
namespace gpu_aot = generativeqc::cc::smooth_uhf_pno_cuda_aot;

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ > 0) {
      check_cuda(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
    }
  }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) {
        (void)cudaFree(ptr_);
      }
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

DeviceBuffer<double> upload(const std::vector<double>& host, cudaStream_t stream) {
  DeviceBuffer<double> dev(host.size());
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(dev.data(), host.data(), host.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
  }
  return dev;
}

std::vector<double> download(const double* dev, std::size_t count, cudaStream_t stream) {
  std::vector<double> host(count, 0.0);
  if (count > 0) {
    check_cuda(
        cudaMemcpyAsync(host.data(), dev, count * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync D2H");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  }
  return host;
}

void dispatch_cpu_gemm(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k, double alpha,
                       const double* a, std::size_t lda, const double* b, std::size_t ldb,
                       double beta, double* c, std::size_t ldc) {
  (void)lda;
  (void)ldb;
  (void)ldc;
  const tensor::CpuLinalgPlan plan{};
  tensor::cpu_gemm(ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k, a, b, c, alpha, beta, plan);
}

double max_abs_diff(const double* a, const std::vector<double>& b) {
  double m = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

}  // namespace

double verify_smooth_uhf_pno_cuda_kernels_device(cublasHandle_t handle, cudaStream_t stream,
                                                 std::size_t n_va, std::size_t n_vb) {
  if (handle == nullptr || n_va == 0 || n_vb == 0) {
    throw std::invalid_argument(
        "verify_smooth_uhf_pno_cuda_kernels_device requires non-null handle and positive "
        "n_va/n_vb");
  }

  std::vector<double> w_a(n_va * n_va, 0.0), w_b(n_vb * n_vb, 0.0);
  for (std::size_t a = 0; a < n_va; ++a) {
    for (std::size_t b = 0; b < n_va; ++b) {
      const double v = 0.11 * std::sin(static_cast<double>(a * 7 + b * 3 + 1));
      w_a[a * n_va + b] = (a == b) ? (0.65 + 0.1 * v) : v;
    }
  }
  for (std::size_t a = 0; a < n_va; ++a) {
    for (std::size_t b = a + 1; b < n_va; ++b) {
      const double s = 0.5 * (w_a[a * n_va + b] + w_a[b * n_va + a]);
      w_a[a * n_va + b] = w_a[b * n_va + a] = s;
    }
  }
  for (std::size_t a = 0; a < n_vb; ++a) {
    for (std::size_t b = 0; b < n_vb; ++b) {
      const double v = 0.09 * std::cos(static_cast<double>(a * 5 + b * 11 + 2));
      w_b[a * n_vb + b] = (a == b) ? (0.55 + 0.1 * v) : v;
    }
  }
  for (std::size_t a = 0; a < n_vb; ++a) {
    for (std::size_t b = a + 1; b < n_vb; ++b) {
      const double s = 0.5 * (w_b[a * n_vb + b] + w_b[b * n_vb + a]);
      w_b[a * n_vb + b] = w_b[b * n_vb + a] = s;
    }
  }

  const std::size_t vab = n_va * n_vb;
  std::vector<double> x(vab), bar_y(vab), r_ccsd(vab), t(vab), t0(vab), bar_res(vab);
  for (std::size_t i = 0; i < vab; ++i) {
    const double d = static_cast<double>(i + 1);
    x[i] = 0.3 * std::sin(0.21 * d);
    bar_y[i] = 0.25 * std::cos(0.17 * d);
    r_ccsd[i] = 0.2 * std::sin(0.31 * d + 0.4);
    t[i] = 0.18 * std::cos(0.13 * d + 0.2);
    t0[i] = 0.15 * std::sin(0.29 * d - 0.3);
    bar_res[i] = 0.22 * std::cos(0.23 * d + 0.1);
  }
  std::vector<double> bar_da(n_va * n_va), bar_db(n_vb * n_vb);
  for (std::size_t i = 0; i < bar_da.size(); ++i) bar_da[i] = 0.19 * std::sin(0.15 * (i + 1));
  for (std::size_t i = 0; i < bar_db.size(); ++i) bar_db[i] = 0.17 * std::cos(0.19 * (i + 1));
  const double kappa = 1.15;
  const std::vector<double> kappa_vec = {kappa};

  const std::size_t cpu_sz = std::max({
      cpu_aot::smooth_uhf_ab_filter_arena_elements(n_va, n_vb),
      cpu_aot::smooth_uhf_ab_filter_vjp_arena_elements(n_va, n_vb),
      cpu_aot::smooth_uhf_ab_weighted_residual_arena_elements(n_va, n_vb),
      cpu_aot::smooth_uhf_ab_weighted_residual_vjp_arena_elements(n_va, n_vb),
      cpu_aot::smooth_uhf_ab_pair_densities_arena_elements(n_va, n_vb),
      cpu_aot::smooth_uhf_ab_pair_densities_vjp_arena_elements(n_va, n_vb),
  });
  const std::size_t gpu_sz = std::max({
      gpu_aot::smooth_uhf_ab_filter_arena_elements(n_va, n_vb),
      gpu_aot::smooth_uhf_ab_filter_vjp_arena_elements(n_va, n_vb),
      gpu_aot::smooth_uhf_ab_weighted_residual_arena_elements(n_va, n_vb),
      gpu_aot::smooth_uhf_ab_weighted_residual_vjp_arena_elements(n_va, n_vb),
      gpu_aot::smooth_uhf_ab_pair_densities_arena_elements(n_va, n_vb),
      gpu_aot::smooth_uhf_ab_pair_densities_vjp_arena_elements(n_va, n_vb),
  });

  std::vector<double> cpu_arena(cpu_sz, 0.0);
  DeviceBuffer<double> gpu_arena(gpu_sz);
  DeviceBuffer<int> nonfinite_flag(1);
  check_cuda(cudaMemsetAsync(nonfinite_flag.data(), 0, sizeof(int), stream), "cudaMemsetAsync");

  auto d_wa = upload(w_a, stream);
  auto d_wb = upload(w_b, stream);
  auto d_x = upload(x, stream);
  auto d_by = upload(bar_y, stream);
  auto d_r = upload(r_ccsd, stream);
  auto d_t = upload(t, stream);
  auto d_t0 = upload(t0, stream);
  auto d_br = upload(bar_res, stream);
  auto d_k = upload(kappa_vec, stream);
  auto d_bda = upload(bar_da, stream);
  auto d_bdb = upload(bar_db, stream);

  double max_err = 0.0;

  // 1. smooth_uhf_ab_filter
  {
    const auto co = cpu_aot::run_smooth_uhf_ab_filter_cpu(
        n_va, n_vb, {w_a.data(), w_b.data(), x.data()}, cpu_arena.data(), cpu_arena.size(),
        &dispatch_cpu_gemm);
    const auto go = gpu_aot::run_smooth_uhf_ab_filter_cuda(
        n_va, n_vb, {d_wa.data(), d_wb.data(), d_x.data()}, gpu_arena.data(), gpu_arena.size(),
        handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.y, download(go.y, vab, stream)));
  }

  // 2. smooth_uhf_ab_filter_vjp
  {
    const auto co = cpu_aot::run_smooth_uhf_ab_filter_vjp_cpu(
        n_va, n_vb, {bar_y.data(), w_a.data(), w_b.data(), x.data()}, cpu_arena.data(),
        cpu_arena.size(), &dispatch_cpu_gemm);
    const auto go = gpu_aot::run_smooth_uhf_ab_filter_vjp_cuda(
        n_va, n_vb, {d_by.data(), d_wa.data(), d_wb.data(), d_x.data()}, gpu_arena.data(),
        gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err =
        std::max(max_err, max_abs_diff(co.bar_w_a, download(go.bar_w_a, n_va * n_va, stream)));
    max_err =
        std::max(max_err, max_abs_diff(co.bar_w_b, download(go.bar_w_b, n_vb * n_vb, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_x, download(go.bar_x, vab, stream)));
  }

  // 3. smooth_uhf_ab_weighted_residual + vjp
  {
    const auto co = cpu_aot::run_smooth_uhf_ab_weighted_residual_cpu(
        n_va, n_vb,
        cpu_aot::smooth_uhf_ab_weighted_residual_Inputs{.kappa = &kappa,
                                                        .r_ccsd = r_ccsd.data(),
                                                        .t = t.data(),
                                                        .t0 = t0.data(),
                                                        .w_a = w_a.data(),
                                                        .w_b = w_b.data()},
        cpu_arena.data(), cpu_arena.size(), &dispatch_cpu_gemm);
    const auto go = gpu_aot::run_smooth_uhf_ab_weighted_residual_cuda(
        n_va, n_vb,
        gpu_aot::smooth_uhf_ab_weighted_residual_Inputs{.kappa = d_k.data(),
                                                        .r_ccsd = d_r.data(),
                                                        .t = d_t.data(),
                                                        .t0 = d_t0.data(),
                                                        .w_a = d_wa.data(),
                                                        .w_b = d_wb.data()},
        gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.residual, download(go.residual, vab, stream)));

    const auto cv = cpu_aot::run_smooth_uhf_ab_weighted_residual_vjp_cpu(
        n_va, n_vb,
        cpu_aot::smooth_uhf_ab_weighted_residual_vjp_Inputs{.bar_residual = bar_res.data(),
                                                            .kappa = &kappa,
                                                            .r_ccsd = r_ccsd.data(),
                                                            .t = t.data(),
                                                            .t0 = t0.data(),
                                                            .w_a = w_a.data(),
                                                            .w_b = w_b.data()},
        cpu_arena.data(), cpu_arena.size(), &dispatch_cpu_gemm);
    const auto gv = gpu_aot::run_smooth_uhf_ab_weighted_residual_vjp_cuda(
        n_va, n_vb,
        gpu_aot::smooth_uhf_ab_weighted_residual_vjp_Inputs{.bar_residual = d_br.data(),
                                                            .kappa = d_k.data(),
                                                            .r_ccsd = d_r.data(),
                                                            .t = d_t.data(),
                                                            .t0 = d_t0.data(),
                                                            .w_a = d_wa.data(),
                                                            .w_b = d_wb.data()},
        gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err =
        std::max(max_err, max_abs_diff(cv.bar_w_a, download(gv.bar_w_a, n_va * n_va, stream)));
    max_err =
        std::max(max_err, max_abs_diff(cv.bar_w_b, download(gv.bar_w_b, n_vb * n_vb, stream)));
    max_err = std::max(max_err, max_abs_diff(cv.bar_r_ccsd, download(gv.bar_r_ccsd, vab, stream)));
    max_err = std::max(max_err, max_abs_diff(cv.bar_t, download(gv.bar_t, vab, stream)));
    max_err = std::max(max_err, max_abs_diff(cv.bar_t0, download(gv.bar_t0, vab, stream)));
  }

  // 4. smooth_uhf_ab_pair_densities + vjp
  {
    const auto co = cpu_aot::run_smooth_uhf_ab_pair_densities_cpu(
        n_va, n_vb, {t0.data()}, cpu_arena.data(), cpu_arena.size(), &dispatch_cpu_gemm);
    const auto go = gpu_aot::run_smooth_uhf_ab_pair_densities_cuda(
        n_va, n_vb, {d_t0.data()}, gpu_arena.data(), gpu_arena.size(), handle, stream,
        nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.d_a, download(go.d_a, n_va * n_va, stream)));
    max_err = std::max(max_err, max_abs_diff(co.d_b, download(go.d_b, n_vb * n_vb, stream)));

    const auto cv = cpu_aot::run_smooth_uhf_ab_pair_densities_vjp_cpu(
        n_va, n_vb, {bar_da.data(), bar_db.data(), t0.data()}, cpu_arena.data(), cpu_arena.size(),
        &dispatch_cpu_gemm);
    const auto gv = gpu_aot::run_smooth_uhf_ab_pair_densities_vjp_cuda(
        n_va, n_vb, {d_bda.data(), d_bdb.data(), d_t0.data()}, gpu_arena.data(), gpu_arena.size(),
        handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(cv.bar_t_ab, download(gv.bar_t_ab, vab, stream)));
  }

  int host_nonfinite = 0;
  check_cuda(cudaMemcpyAsync(&host_nonfinite, nonfinite_flag.data(), sizeof(int),
                             cudaMemcpyDeviceToHost, stream),
             "cudaMemcpyAsync nonfinite_flag");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  if (host_nonfinite != 0) {
    throw std::runtime_error(
        "verify_smooth_uhf_pno_cuda_kernels_device observed non-finite output");
  }
  return max_err;
}

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_HAS_CUDA
