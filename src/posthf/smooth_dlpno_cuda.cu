#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_smooth_pno_cpu.hpp"
#include "f12/generated_smooth_pno_cuda.cuh"
#include "posthf/smooth_dlpno.hpp"

namespace generativeqc::local_cc {
namespace {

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
  ~DeviceBuffer() noexcept {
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

double max_abs_diff(const double* a, const std::vector<double>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      throw std::runtime_error("verify_smooth_pno_cuda_kernels_device: non-finite output");
    }
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

}  // namespace

double verify_smooth_pno_cuda_kernels_device(cublasHandle_t handle, cudaStream_t stream,
                                             std::size_t n_vir) {
  if (handle == nullptr) {
    throw std::invalid_argument("verify_smooth_pno_cuda_kernels_device requires non-null handle");
  }
  if (n_vir == 0) {
    throw std::invalid_argument("verify_smooth_pno_cuda_kernels_device requires n_vir > 0");
  }

  const std::size_t vv = n_vir * n_vir;
  std::vector<double> t(vv, 0.0);
  std::vector<double> t0(vv, 0.0);
  std::vector<double> r_ccsd(vv, 0.0);
  std::vector<double> filt(vv, 0.0);
  std::vector<double> bar_d(vv, 0.0);
  std::vector<double> bar_res(vv, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      const double idx = static_cast<double>(a * n_vir + b + 1);
      t[a * n_vir + b] = 0.03 * std::sin(0.7 * idx) + 0.01 * std::cos(0.3 * idx);
      t0[a * n_vir + b] = 0.025 * std::sin(0.7 * idx) - 0.005 * std::cos(0.5 * idx);
      r_ccsd[a * n_vir + b] = 0.02 * std::cos(0.4 * idx) + 0.007 * std::sin(1.1 * idx);
      bar_d[a * n_vir + b] = 0.1 * std::sin(0.9 * idx);
      bar_res[a * n_vir + b] = 0.15 * std::cos(0.6 * idx);
    }
  }
  // Construct symmetric filter matrix with eigenvalues in [0, 1].
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = a; b < n_vir; ++b) {
      const double v = (a == b) ? (0.4 + 0.4 * std::sin(static_cast<double>(a + 1)))
                                : (0.04 * std::cos(static_cast<double>(a + 2 * b + 1)));
      filt[a * n_vir + b] = v;
      filt[b * n_vir + a] = v;
    }
  }
  const std::vector<double> inv_sym{0.5};
  const std::vector<double> kappa{1.25};

  namespace cpu_aot = generativeqc::cc::smooth_pno_aot;
  namespace cuda_aot = generativeqc::cc::smooth_pno_cuda_aot;

  const std::size_t cpu_arena_sz = std::max({
      cpu_aot::smooth_pno_pair_density_arena_elements(n_vir),
      cpu_aot::smooth_pno_pair_density_vjp_arena_elements(n_vir),
      cpu_aot::smooth_pno_weighted_residual_arena_elements(n_vir),
      cpu_aot::smooth_pno_weighted_residual_vjp_arena_elements(n_vir),
  });
  const std::size_t gpu_arena_sz = std::max({
      cuda_aot::smooth_pno_pair_density_arena_elements(n_vir),
      cuda_aot::smooth_pno_pair_density_vjp_arena_elements(n_vir),
      cuda_aot::smooth_pno_weighted_residual_arena_elements(n_vir),
      cuda_aot::smooth_pno_weighted_residual_vjp_arena_elements(n_vir),
  });

  std::vector<double> cpu_arena(cpu_arena_sz, 0.0);
  DeviceBuffer<double> gpu_arena(gpu_arena_sz);
  DeviceBuffer<int> nonfinite_flag(1);
  check_cuda(cudaMemsetAsync(nonfinite_flag.data(), 0, sizeof(int), stream),
             "cudaMemsetAsync flag");

  const auto d_t = upload(t, stream);
  const auto d_t0 = upload(t0, stream);
  const auto d_r = upload(r_ccsd, stream);
  const auto d_f = upload(filt, stream);
  const auto d_bd = upload(bar_d, stream);
  const auto d_br = upload(bar_res, stream);
  const auto d_inv = upload(inv_sym, stream);
  const auto d_kap = upload(kappa, stream);

  double max_err = 0.0;

  // 1. Pair density primal.
  {
    cpu_aot::smooth_pno_pair_density_Inputs ci{inv_sym.data(), t.data()};
    const auto co =
        cpu_aot::run_smooth_pno_pair_density_cpu(n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_pno_pair_density_Inputs gi{d_inv.data(), d_t.data()};
    const auto go = cuda_aot::run_smooth_pno_pair_density_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.density, download(go.density, vv, stream)));
  }

  // 2. Pair density VJP.
  {
    cpu_aot::smooth_pno_pair_density_vjp_Inputs ci{bar_d.data(), inv_sym.data(), t.data()};
    const auto co =
        cpu_aot::run_smooth_pno_pair_density_vjp_cpu(n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_pno_pair_density_vjp_Inputs gi{d_bd.data(), d_inv.data(), d_t.data()};
    const auto go = cuda_aot::run_smooth_pno_pair_density_vjp_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.bar_t, download(go.bar_t, vv, stream)));
  }

  // 3. Weighted residual primal.
  {
    cpu_aot::smooth_pno_weighted_residual_Inputs ci{filt.data(), kappa.data(), r_ccsd.data(),
                                                    t.data(), t0.data()};
    const auto co = cpu_aot::run_smooth_pno_weighted_residual_cpu(n_vir, ci, cpu_arena.data(),
                                                                  cpu_arena.size());
    cuda_aot::smooth_pno_weighted_residual_Inputs gi{d_f.data(), d_kap.data(), d_r.data(),
                                                     d_t.data(), d_t0.data()};
    const auto go = cuda_aot::run_smooth_pno_weighted_residual_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.residual, download(go.residual, vv, stream)));
  }

  // 4. Weighted residual VJP.
  {
    cpu_aot::smooth_pno_weighted_residual_vjp_Inputs ci{bar_res.data(), filt.data(), kappa.data(),
                                                        r_ccsd.data(),  t.data(),    t0.data()};
    const auto co = cpu_aot::run_smooth_pno_weighted_residual_vjp_cpu(n_vir, ci, cpu_arena.data(),
                                                                      cpu_arena.size());
    cuda_aot::smooth_pno_weighted_residual_vjp_Inputs gi{d_br.data(), d_f.data(), d_kap.data(),
                                                         d_r.data(),  d_t.data(), d_t0.data()};
    const auto go = cuda_aot::run_smooth_pno_weighted_residual_vjp_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.bar_filter, download(go.bar_filter, vv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_r_ccsd, download(go.bar_r_ccsd, vv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_t, download(go.bar_t, vv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_t0, download(go.bar_t0, vv, stream)));
  }

  int host_flag = 0;
  check_cuda(cudaMemcpyAsync(&host_flag, nonfinite_flag.data(), sizeof(int), cudaMemcpyDeviceToHost,
                             stream),
             "cudaMemcpyAsync flag D2H");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize flag");
  if (host_flag != 0) {
    throw std::runtime_error("verify_smooth_pno_cuda_kernels_device: non-finite device audit flag");
  }
  return max_err;
}

}  // namespace generativeqc::local_cc
