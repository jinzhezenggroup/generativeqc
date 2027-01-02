#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_smooth_local_triples_cpu.hpp"
#include "f12/generated_smooth_local_triples_cuda.cuh"
#include "posthf/f12_ccsd_cuda_common.cuh"
#include "posthf/smooth_dlpno_triples.hpp"

namespace generativeqc::local_cc {
namespace {

using f12::detail::cc_cuda::CcDeviceBuffer;
using f12::detail::cc_cuda::check_cuda;
using f12::detail::cc_cuda::download_sync;
using f12::detail::cc_cuda::upload_span;

double max_abs_diff(const double* a, const std::vector<double>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      throw std::runtime_error(
          "verify_smooth_local_triples_cuda_kernels_device: non-finite output");
    }
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

}  // namespace

double verify_smooth_local_triples_cuda_kernels_device(cublasHandle_t handle, cudaStream_t stream,
                                                       std::size_t n_vir) {
  if (handle == nullptr) {
    throw std::invalid_argument(
        "verify_smooth_local_triples_cuda_kernels_device requires non-null handle");
  }
  if (n_vir == 0) {
    throw std::invalid_argument(
        "verify_smooth_local_triples_cuda_kernels_device requires n_vir > 0");
  }
  const std::size_t vv = n_vir * n_vir;
  const std::size_t vvv = vv * n_vir;
  std::vector<double> q(vv, 0.0), x(vvv, 0.0), bar_y(vvv, 0.0), t(vvv, 0.0), v(vvv, 0.0);
  const std::vector<double> bar_e{1.15};
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = a; b < n_vir; ++b) {
      const double val = (a == b) ? (0.55 + 0.3 * std::sin(static_cast<double>(a + 1)))
                                  : (0.04 * std::cos(a + 2 * b));
      q[a * n_vir + b] = q[b * n_vir + a] = val;
    }
  }
  for (std::size_t k = 0; k < vvv; ++k) {
    const double idx = static_cast<double>(k + 1);
    x[k] = 0.08 * std::sin(0.5 * idx);
    bar_y[k] = 0.07 * std::cos(0.4 * idx);
    t[k] = 0.05 * std::sin(0.7 * idx);
    v[k] = 0.06 * std::cos(0.3 * idx);
  }

  namespace cpu_aot = generativeqc::cc::smooth_local_triples_aot;
  namespace cuda_aot = generativeqc::cc::smooth_local_triples_cuda_aot;

  const std::size_t cpu_sz = std::max({
      cpu_aot::smooth_triples_apply_q_arena_elements(n_vir),
      cpu_aot::smooth_triples_apply_q_vjp_arena_elements(n_vir),
      cpu_aot::smooth_triples_spin_energy_arena_elements(n_vir),
      cpu_aot::smooth_triples_spin_energy_vjp_arena_elements(n_vir),
  });
  const std::size_t gpu_sz = std::max({
      cuda_aot::smooth_triples_apply_q_arena_elements(n_vir),
      cuda_aot::smooth_triples_apply_q_vjp_arena_elements(n_vir),
      cuda_aot::smooth_triples_spin_energy_arena_elements(n_vir),
      cuda_aot::smooth_triples_spin_energy_vjp_arena_elements(n_vir),
  });

  std::vector<double> cpu_arena(cpu_sz, 0.0);
  CcDeviceBuffer<double> gpu_arena(gpu_sz);
  CcDeviceBuffer<int> nonfinite_flag(1);
  check_cuda(cudaMemsetAsync(nonfinite_flag.data(), 0, sizeof(int), stream), "cudaMemsetAsync");

  const auto d_q = upload_span(q, stream);
  const auto d_x = upload_span(x, stream);
  const auto d_by = upload_span(bar_y, stream);
  const auto d_t = upload_span(t, stream);
  const auto d_v = upload_span(v, stream);
  const auto d_be = upload_span(bar_e, stream);

  double max_err = 0.0;

  // 1. Apply Q primal.
  {
    cpu_aot::smooth_triples_apply_q_Inputs ci{q.data(), x.data()};
    const auto co =
        cpu_aot::run_smooth_triples_apply_q_cpu(n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_triples_apply_q_Inputs gi{d_q.data(), d_x.data()};
    const auto go = cuda_aot::run_smooth_triples_apply_q_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.y, download_sync(go.y, vvv, stream)));
  }

  // 2. Apply Q VJP.
  {
    cpu_aot::smooth_triples_apply_q_vjp_Inputs ci{bar_y.data(), q.data(), x.data()};
    const auto co =
        cpu_aot::run_smooth_triples_apply_q_vjp_cpu(n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_triples_apply_q_vjp_Inputs gi{d_by.data(), d_q.data(), d_x.data()};
    const auto go = cuda_aot::run_smooth_triples_apply_q_vjp_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.bar_q, download_sync(go.bar_q, vv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_x, download_sync(go.bar_x, vvv, stream)));
  }

  // 3. Spin-adapted energy primal.
  {
    cpu_aot::smooth_triples_spin_energy_Inputs ci{t.data(), v.data()};
    const auto co =
        cpu_aot::run_smooth_triples_spin_energy_cpu(n_vir, ci, cpu_arena.data(), cpu_arena.size());
    cuda_aot::smooth_triples_spin_energy_Inputs gi{d_t.data(), d_v.data()};
    const auto go = cuda_aot::run_smooth_triples_spin_energy_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.energy, download_sync(go.energy, 1, stream)));
  }

  // 4. Spin-adapted energy VJP.
  {
    cpu_aot::smooth_triples_spin_energy_vjp_Inputs ci{bar_e.data(), t.data(), v.data()};
    const auto co = cpu_aot::run_smooth_triples_spin_energy_vjp_cpu(n_vir, ci, cpu_arena.data(),
                                                                    cpu_arena.size());
    cuda_aot::smooth_triples_spin_energy_vjp_Inputs gi{d_be.data(), d_t.data(), d_v.data()};
    const auto go = cuda_aot::run_smooth_triples_spin_energy_vjp_cuda(
        n_vir, gi, gpu_arena.data(), gpu_arena.size(), handle, stream, nonfinite_flag.data());
    max_err = std::max(max_err, max_abs_diff(co.bar_t, download_sync(go.bar_t, vvv, stream)));
    max_err = std::max(max_err, max_abs_diff(co.bar_v, download_sync(go.bar_v, vvv, stream)));
  }

  int host_flag = 0;
  check_cuda(cudaMemcpyAsync(&host_flag, nonfinite_flag.data(), sizeof(int), cudaMemcpyDeviceToHost,
                             stream),
             "cudaMemcpyAsync flag D2H");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize flag");
  if (host_flag != 0) {
    throw std::runtime_error(
        "verify_smooth_local_triples_cuda_kernels_device: non-finite device audit flag");
  }
  return max_err;
}

}  // namespace generativeqc::local_cc
