#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_smooth_spatial_cpu.hpp"
#include "f12/generated_smooth_spatial_cuda.cuh"
#include "posthf/smooth_dlpno_spatial.hpp"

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
      throw std::runtime_error("verify_smooth_spatial_cuda_kernels_device: non-finite output");
    }
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

}  // namespace

double verify_smooth_spatial_cuda_kernels_device(cublasHandle_t handle, cudaStream_t stream,
                                                 std::size_t n_ao, std::size_t n_vir) {
  if (handle == nullptr) {
    throw std::invalid_argument(
        "verify_smooth_spatial_cuda_kernels_device requires non-null handle");
  }
  if (n_ao == 0 || n_vir == 0) {
    throw std::invalid_argument(
        "verify_smooth_spatial_cuda_kernels_device requires positive dimensions");
  }
  constexpr std::size_t kMaxElems = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (n_vir > kMaxElems / n_vir || n_ao > kMaxElems / n_vir) {
    throw std::invalid_argument(
        "verify_smooth_spatial_cuda_kernels_device dimensions overflow buffer sizes");
  }

  const std::size_t vv = n_vir * n_vir;
  std::vector<double> u_v(n_ao * n_vir, 0.0);
  std::vector<double> w_pao(n_ao, 0.0);
  std::vector<double> bar_gram(vv, 0.0);
  std::vector<double> f_sp(vv, 0.0);
  std::vector<double> w_pno(vv, 0.0);
  std::vector<double> bar_w_eff(vv, 0.0);
  const std::vector<double> w_pair{0.73};

  for (std::size_t mu = 0; mu < n_ao; ++mu) {
    w_pao[mu] = 0.5 + 0.45 * std::sin(0.5 * static_cast<double>(mu + 1));
    for (std::size_t a = 0; a < n_vir; ++a) {
      u_v[mu * n_vir + a] = 0.2 * std::cos(0.3 * static_cast<double>(mu * n_vir + a + 1));
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      const double idx = static_cast<double>(a * n_vir + b + 1);
      bar_gram[a * n_vir + b] = 0.12 * std::sin(0.7 * idx);
      bar_w_eff[a * n_vir + b] = 0.09 * std::cos(0.5 * idx);
    }
    for (std::size_t b = a; b < n_vir; ++b) {
      const double vf =
          (a == b) ? (0.6 + 0.2 * std::cos(static_cast<double>(a + 1))) : (0.03 * std::sin(a + b));
      const double vw = (a == b) ? (0.5 + 0.3 * std::sin(static_cast<double>(a + 2)))
                                 : (0.02 * std::cos(a + 2 * b));
      f_sp[a * n_vir + b] = f_sp[b * n_vir + a] = vf;
      w_pno[a * n_vir + b] = w_pno[b * n_vir + a] = vw;
    }
  }

  namespace cpu_aot = generativeqc::cc::smooth_spatial_aot;
  namespace cuda_aot = generativeqc::cc::smooth_spatial_cuda_aot;

  const std::size_t cpu_sz = std::max({
      cpu_aot::smooth_spatial_pao_gram_arena_elements(n_ao, n_vir),
      cpu_aot::smooth_spatial_pao_gram_vjp_arena_elements(n_ao, n_vir),
      cpu_aot::smooth_spatial_combine_filter_arena_elements(n_ao, n_vir),
      cpu_aot::smooth_spatial_combine_filter_vjp_arena_elements(n_ao, n_vir),
  });
  const std::size_t gpu_sz = std::max({
      cuda_aot::smooth_spatial_pao_gram_arena_elements(n_ao, n_vir),
      cuda_aot::smooth_spatial_pao_gram_vjp_arena_elements(n_ao, n_vir),
      cuda_aot::smooth_spatial_combine_filter_arena_elements(n_ao, n_vir),
      cuda_aot::smooth_spatial_combine_filter_vjp_arena_elements(n_ao, n_vir),
  });

  std::vector<double> cpu_arena(cpu_sz, 0.0);
  DeviceBuffer<double> gpu_arena(gpu_sz);
  DeviceBuffer<int> nonfinite_flag(1);
  check_cuda(cudaMemsetAsync(nonfinite_flag.data(), 0, sizeof(int), stream), "cudaMemsetAsync");

  const auto d_uv = upload(u_v, stream);
  const auto d_wpao = upload(w_pao, stream);
  const auto d_bg = upload(bar_gram, stream);
  const auto d_fsp = upload(f_sp, stream);
  const auto d_wpno = upload(w_pno, stream);
  const auto d_wpair = upload(w_pair, stream);
  const auto d_bweff = upload(bar_w_eff, stream);

  double max_err = 0.0;

  // 1. PAO Gram primal.
  {
    cpu_aot::smooth_spatial_pao_gram_Inputs ci{u_v.data(), w_pao.data()};
    const auto co = cpu_aot::run_smooth_spatial_pao_gram_cpu(n_ao, n_vir, ci, cpu_arena.data(),
                                                             cpu_arena.size());
    cuda_aot::smooth_spatial_pao_gram_Inputs gi{d_uv.data(), d_wpao.data()};
    const auto go = cuda_aot::run_smooth_spatial_pao_gram_cuda(
        n_ao, n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.gram, download(go.gram, vv, stream)));
  }

  // 2. PAO Gram VJP.
  {
    cpu_aot::smooth_spatial_pao_gram_vjp_Inputs ci{bar_gram.data(), u_v.data(), w_pao.data()};
    const auto co = cpu_aot::run_smooth_spatial_pao_gram_vjp_cpu(n_ao, n_vir, ci, cpu_arena.data(),
                                                                 cpu_arena.size());
    cuda_aot::smooth_spatial_pao_gram_vjp_Inputs gi{d_bg.data(), d_uv.data(), d_wpao.data()};
    const auto go = cuda_aot::run_smooth_spatial_pao_gram_vjp_cuda(
        n_ao, n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err =
        std::max(max_err, max_abs_diff(co.bar_u_v, download(go.bar_u_v, n_ao * n_vir, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_w_pao, download(go.bar_w_pao, n_ao, stream)));
  }

  // 3. Combine filter primal.
  {
    cpu_aot::smooth_spatial_combine_filter_Inputs ci{f_sp.data(), w_pair.data(), w_pno.data()};
    const auto co = cpu_aot::run_smooth_spatial_combine_filter_cpu(
        n_ao, n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_spatial_combine_filter_Inputs gi{d_fsp.data(), d_wpair.data(), d_wpno.data()};
    const auto go = cuda_aot::run_smooth_spatial_combine_filter_cuda(
        n_ao, n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.w_eff, download(go.w_eff, vv, stream)));
  }

  // 4. Combine filter VJP.
  {
    cpu_aot::smooth_spatial_combine_filter_vjp_Inputs ci{bar_w_eff.data(), f_sp.data(),
                                                         w_pair.data(), w_pno.data()};
    const auto co = cpu_aot::run_smooth_spatial_combine_filter_vjp_cpu(
        n_ao, n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_spatial_combine_filter_vjp_Inputs gi{d_bweff.data(), d_fsp.data(),
                                                          d_wpair.data(), d_wpno.data()};
    const auto go = cuda_aot::run_smooth_spatial_combine_filter_vjp_cuda(
        n_ao, n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.bar_f_sp, download(go.bar_f_sp, vv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_w_pno, download(go.bar_w_pno, vv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_w_pair, download(go.bar_w_pair, 1, stream)));
  }

  int host_flag = 0;
  check_cuda(cudaMemcpyAsync(&host_flag, nonfinite_flag.data(), sizeof(int), cudaMemcpyDeviceToHost,
                             stream),
             "cudaMemcpyAsync flag D2H");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize flag");
  if (host_flag != 0) {
    throw std::runtime_error(
        "verify_smooth_spatial_cuda_kernels_device: non-finite device audit flag");
  }
  return max_err;
}

}  // namespace generativeqc::local_cc
