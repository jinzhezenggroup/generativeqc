#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_cabs_singles_cuda.cuh"
#include "f12/generated_f12_ccsd_v_tile_cuda.cuh"
#include "f12/generated_f12_coulomb_fit_cuda.cuh"
#include "f12/generated_f12_focal_combine_cuda.cuh"
#include "f12/generated_f12_tplus_cuda.cuh"
#include "posthf/f12_cabs_singles_refine.hpp"
#include "posthf/f12_device_nonfinite.hpp"
#include "posthf/f12_runtime.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "tensor/cuda_contraction.cuh"

namespace generativeqc::f12 {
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
    if (count_ == 0) {
      return;
    }
    if (count_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("DeviceBuffer byte size overflow");
    }
    check_cuda(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
  }
  ~DeviceBuffer() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) {
        cudaFree(ptr_);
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

DeviceBuffer<double> upload_span(std::span<const double> host, cudaStream_t stream) {
  DeviceBuffer<double> device(host.size());
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
  }
  return device;
}

class StreamSyncOnExit {
 public:
  explicit StreamSyncOnExit(cudaStream_t stream) noexcept : stream_(stream) {}
  ~StreamSyncOnExit() noexcept {
    if (armed_) {
      (void)cudaStreamSynchronize(stream_);
    }
  }
  StreamSyncOnExit(const StreamSyncOnExit&) = delete;
  StreamSyncOnExit& operator=(const StreamSyncOnExit&) = delete;
  void disarm() noexcept { armed_ = false; }

 private:
  cudaStream_t stream_;
  bool armed_{true};
};

void enqueue_download(std::vector<double>& host, const double* device_ptr, cudaStream_t stream) {
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(host.data(), device_ptr, host.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync D2H");
  }
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* context) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::length_error(std::string(context) + ": size overflow");
  }
  return a * b;
}

std::size_t checked_mul3(std::size_t a, std::size_t b, std::size_t c, const char* context) {
  return checked_mul(checked_mul(a, b, context), c, context);
}

void require_handle(cublasHandle_t handle, const char* context) {
  if (handle == nullptr) {
    throw std::invalid_argument(std::string(context) + " requires a non-null cublasHandle_t");
  }
}

void require_size(std::span<const double> data, std::size_t expected, const char* name) {
  if (data.size() != expected) {
    throw std::invalid_argument(std::string(name) + " has size " + std::to_string(data.size()) +
                                ", expected " + std::to_string(expected));
  }
}

void require_finite_inputs(std::span<const double> data, const char* name) {
  for (double value : data) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(std::string(name) + " contains non-finite values");
    }
  }
}

void audit_device_nonfinite(DeviceBuffer<int>& flag, cudaStream_t stream, const char* context) {
  int host_flag = 0;
  check_cuda(cudaMemcpyAsync(&host_flag, flag.data(), sizeof(int), cudaMemcpyDeviceToHost, stream),
             "cudaMemcpyAsync nonfinite flag");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  if (host_flag != 0) {
    // Clear the sticky device flag before throwing so any reused buffer/stream starts clean.
    check_cuda(cudaMemsetAsync(flag.data(), 0, sizeof(int), stream), "reset runtime nonfinite");
    check_cuda(cudaStreamSynchronize(stream), "drain runtime nonfinite reset");
    throw detail::DeviceNonfinite(std::string(context) + " produced non-finite values on device");
  }
}

std::vector<double> extract_symmetric_block(std::span<const double> matrix, std::size_t dim,
                                            std::size_t offset, std::size_t block_size) {
  std::vector<double> block(checked_mul(block_size, block_size, "extract_symmetric_block"), 0.0);
  for (std::size_t i = 0; i < block_size; ++i) {
    for (std::size_t j = 0; j < block_size; ++j) {
      const double fij = matrix[(offset + i) * dim + (offset + j)];
      const double fji = matrix[(offset + j) * dim + (offset + i)];
      block[i * block_size + j] = 0.5 * (fij + fji);
    }
  }
  return block;
}

}  // namespace

CabsSinglesResult solve_cabs_singles_cuda(std::size_t n_occ, std::size_t n_ri,
                                          std::span<const double> fock, cublasHandle_t handle,
                                          cudaStream_t stream, bool compute_fock_vjp,
                                          const tensor::CpuLinalgPlan& eigen_plan) {
  require_handle(handle, "solve_cabs_singles_cuda");
  if (n_occ == 0 || n_ri <= n_occ) {
    throw std::invalid_argument("solve_cabs_singles_cuda requires 0 < n_occ < n_ri");
  }
  const std::size_t n_ext = n_ri - n_occ;
  const std::size_t ri_sq = checked_mul(n_ri, n_ri, "solve_cabs_singles_cuda");
  const std::size_t occ_ext = checked_mul(n_occ, n_ext, "solve_cabs_singles_cuda");
  require_size(fock, ri_sq, "fock");
  require_finite_inputs(fock, "fock");

  // Diagonalize small F_oo and F_ee blocks on host and execute all tensor
  // contractions, residual checks, and Fock VJP reductions on device.
  auto f_oo = extract_symmetric_block(fock, n_ri, 0, n_occ);
  auto f_ee = extract_symmetric_block(fock, n_ri, n_occ, n_ext);
  const auto eig_occ = tensor::cpu_symmetric_eigen(std::move(f_oo), n_occ, eigen_plan);
  const auto eig_ext = tensor::cpu_symmetric_eigen(std::move(f_ee), n_ext, eigen_plan);

  CabsSinglesResult result;
  std::vector<double> energy_vec(1, 0.0);
  result.amplitudes.assign(occ_ext, 0.0);
  result.residual.assign(occ_ext, 0.0);
  if (compute_fock_vjp) {
    result.bar_fock.assign(ri_sq, 0.0);
    result.bar_fock_sym.assign(ri_sq, 0.0);
  }
  const double bar_energy = 1.0;

  // Drain the stream on any exception before host H2D sources (`eig_occ`,
  // `eig_ext`, `bar_energy`) or D2H destination vectors leave scope.
  StreamSyncOnExit host_drain(stream);

  namespace aot = generativeqc::f12::cabs_cuda_generated;
  constexpr std::size_t kUnusedAux = 1;
  const std::size_t solve_arena = aot::cabs_singles_solve_arena_elements(n_occ, n_ext, kUnusedAux);
  const std::size_t eval_arena = aot::cabs_singles_eval_arena_elements(n_occ, n_ext, kUnusedAux);
  const std::size_t vjp_arena =
      compute_fock_vjp ? aot::cabs_singles_fock_vjp_arena_elements(n_occ, n_ext, kUnusedAux) : 0;

  DeviceBuffer<double> d_arena(std::max({solve_arena, eval_arena, vjp_arena}));
  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  const auto d_fock = upload_span(fock, stream);
  const auto d_eps_occ = upload_span(eig_occ.values, stream);
  const auto d_eps_ext = upload_span(eig_ext.values, stream);
  const auto d_u_occ = upload_span(eig_occ.vectors, stream);
  const auto d_u_ext = upload_span(eig_ext.vectors, stream);
  // Keep `d_bar_energy` alive across `audit_device_nonfinite` so it is not freed
  // while the async Fock VJP kernel or its H2D upload is still executing.
  DeviceBuffer<double> d_bar_energy;
  if (compute_fock_vjp) {
    d_bar_energy = upload_span(std::span<const double>(&bar_energy, 1), stream);
  }
  DeviceBuffer<double> d_amplitudes(occ_ext);
  // Drain the stream before any DeviceBuffer is freed on an exception.
  StreamSyncOnExit device_drain(stream);

  aot::cabs_singles_solve_Inputs solve_in{};
  solve_in.eps_ext = d_eps_ext.data();
  solve_in.eps_occ = d_eps_occ.data();
  solve_in.fock = d_fock.data();
  solve_in.u_ext = d_u_ext.data();
  solve_in.u_occ = d_u_occ.data();
  const auto solve_out =
      aot::run_cabs_singles_solve_cuda(n_occ, n_ext, kUnusedAux, solve_in, d_arena.data(),
                                       d_arena.size(), handle, stream, d_nonfinite.data());

  // Copy amplitudes into a dedicated device buffer before reusing d_arena for eval/VJP.
  check_cuda(cudaMemcpyAsync(d_amplitudes.data(), solve_out.amplitudes, occ_ext * sizeof(double),
                             cudaMemcpyDeviceToDevice, stream),
             "cudaMemcpyAsync amplitudes D2D");

  enqueue_download(energy_vec, solve_out.energy, stream);
  enqueue_download(result.amplitudes, d_amplitudes.data(), stream);
  result.contraction_work = aot::cabs_singles_solve_contraction_work(n_occ, n_ext, kUnusedAux);

  aot::cabs_singles_eval_Inputs eval_in{};
  eval_in.amplitudes = d_amplitudes.data();
  eval_in.fock = d_fock.data();
  const auto eval_out =
      aot::run_cabs_singles_eval_cuda(n_occ, n_ext, kUnusedAux, eval_in, d_arena.data(),
                                      d_arena.size(), handle, stream, d_nonfinite.data());
  enqueue_download(result.residual, eval_out.residual, stream);
  result.contraction_work += aot::cabs_singles_eval_contraction_work(n_occ, n_ext, kUnusedAux);

  // The initial residual is needed for the same refinement decision as on CPU.
  audit_device_nonfinite(d_nonfinite, stream, "solve_cabs_singles_cuda");
  result.energy = energy_vec[0];
  const bool refined =
      detail::refine_cabs_singles_if_needed(n_occ, n_ri, fock, eig_occ, eig_ext, result);

  if (compute_fock_vjp) {
    if (refined) {
      check_cuda(cudaMemcpyAsync(d_amplitudes.data(), result.amplitudes.data(),
                                 occ_ext * sizeof(double), cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync refined amplitudes H2D");
    }
    aot::cabs_singles_fock_vjp_Inputs vjp_in{};
    vjp_in.amplitudes = d_amplitudes.data();
    vjp_in.bar_energy = d_bar_energy.data();
    const auto vjp_out =
        aot::run_cabs_singles_fock_vjp_cuda(n_occ, n_ext, kUnusedAux, vjp_in, d_arena.data(),
                                            d_arena.size(), handle, stream, d_nonfinite.data());
    enqueue_download(result.bar_fock, vjp_out.bar_fock, stream);
    enqueue_download(result.bar_fock_sym, vjp_out.bar_fock_sym, stream);
    result.contraction_work +=
        aot::cabs_singles_fock_vjp_contraction_work(n_occ, n_ext, kUnusedAux);
    audit_device_nonfinite(d_nonfinite, stream, "solve_cabs_singles_cuda");
  }

  device_drain.disarm();
  host_drain.disarm();
  return result;
}

CoulombFitResponseResult evaluate_coulomb_fit_response_cuda(std::size_t n_aux, std::size_t n_pairs,
                                                            std::span<const double> fit_bar,
                                                            std::span<const double> metric_whitener,
                                                            std::span<const double> three_center,
                                                            cublasHandle_t handle,
                                                            cudaStream_t stream) {
  require_handle(handle, "evaluate_coulomb_fit_response_cuda");
  if (n_aux == 0 || n_pairs == 0) {
    throw std::invalid_argument("evaluate_coulomb_fit_response_cuda requires positive dimensions");
  }
  const std::size_t aux_pairs = checked_mul(n_aux, n_pairs, "evaluate_coulomb_fit_response_cuda");
  const std::size_t aux_sq = checked_mul(n_aux, n_aux, "evaluate_coulomb_fit_response_cuda");
  require_size(fit_bar, aux_pairs, "fit_bar");
  require_size(metric_whitener, aux_sq, "metric_whitener");
  require_size(three_center, aux_pairs, "three_center");
  require_finite_inputs(fit_bar, "fit_bar");
  require_finite_inputs(metric_whitener, "metric_whitener");
  require_finite_inputs(three_center, "three_center");

  CoulombFitResponseResult result;
  result.fit.assign(aux_pairs, 0.0);
  result.metric_bar.assign(aux_sq, 0.0);
  result.three_center_bar.assign(aux_pairs, 0.0);
  StreamSyncOnExit host_drain(stream);

  namespace aot = generativeqc::f12::coulomb_fit_cuda_aot;
  DeviceBuffer<double> d_arena(aot::coulomb_fit_response_arena_elements(n_aux, n_pairs));
  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  const auto d_fit_bar = upload_span(fit_bar, stream);
  const auto d_whitener = upload_span(metric_whitener, stream);
  const auto d_three_center = upload_span(three_center, stream);
  StreamSyncOnExit device_drain(stream);

  aot::coulomb_fit_response_Inputs inputs{};
  inputs.fit_bar = d_fit_bar.data();
  inputs.metric_whitener = d_whitener.data();
  inputs.three_center = d_three_center.data();
  const auto out = aot::run_coulomb_fit_response_cuda(
      n_aux, n_pairs, inputs, d_arena.data(), d_arena.size(), handle, stream, d_nonfinite.data());

  enqueue_download(result.fit, out.fit, stream);
  enqueue_download(result.metric_bar, out.metric_bar, stream);
  enqueue_download(result.three_center_bar, out.three_center_bar, stream);
  result.contraction_work = aot::coulomb_fit_response_contraction_work(n_aux, n_pairs);
  audit_device_nonfinite(d_nonfinite, stream, "evaluate_coulomb_fit_response_cuda");
  device_drain.disarm();
  host_drain.disarm();
  return result;
}

CcsdF12VTileResult evaluate_ccsd_f12_v_tile_cuda(std::size_t n_obs, std::size_t n_aux,
                                                 std::size_t n_left, std::size_t n_right,
                                                 std::span<const double> fit_left,
                                                 std::span<const double> geminal_coulomb,
                                                 std::span<const double> geminal_obs,
                                                 std::span<const double> raw_coulomb_right,
                                                 cublasHandle_t handle, cudaStream_t stream) {
  require_handle(handle, "evaluate_ccsd_f12_v_tile_cuda");
  if (n_obs == 0 || n_aux == 0 || n_left == 0 || n_right == 0) {
    throw std::invalid_argument("evaluate_ccsd_f12_v_tile_cuda requires positive dimensions");
  }
  const std::size_t fit_left_size = checked_mul3(n_aux, n_left, n_obs, "ccsd_f12_v_tile_cuda");
  const std::size_t lr_size = checked_mul(n_left, n_right, "ccsd_f12_v_tile_cuda");
  const std::size_t obs_sq = checked_mul(n_obs, n_obs, "ccsd_f12_v_tile_cuda");
  const std::size_t raw_right_size = checked_mul3(n_aux, n_right, n_obs, "ccsd_f12_v_tile_cuda");
  require_size(fit_left, fit_left_size, "fit_left");
  require_size(geminal_coulomb, lr_size, "geminal_coulomb");
  require_size(geminal_obs, obs_sq, "geminal_obs");
  require_size(raw_coulomb_right, raw_right_size, "raw_coulomb_right");
  require_finite_inputs(fit_left, "fit_left");
  require_finite_inputs(geminal_coulomb, "geminal_coulomb");
  require_finite_inputs(geminal_obs, "geminal_obs");
  require_finite_inputs(raw_coulomb_right, "raw_coulomb_right");

  CcsdF12VTileResult result;
  result.v.assign(lr_size, 0.0);
  StreamSyncOnExit host_drain(stream);

  namespace aot = generativeqc::f12::cc_v_tile_cuda_generated;
  DeviceBuffer<double> d_arena(aot::cc_f12_v_tile_arena_elements(n_obs, n_aux, n_left, n_right));
  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  const auto d_fit_left = upload_span(fit_left, stream);
  const auto d_geminal_coulomb = upload_span(geminal_coulomb, stream);
  const auto d_geminal_obs = upload_span(geminal_obs, stream);
  const auto d_raw_right = upload_span(raw_coulomb_right, stream);
  StreamSyncOnExit device_drain(stream);

  aot::cc_f12_v_tile_Inputs inputs{};
  inputs.fit_left = d_fit_left.data();
  inputs.geminal_coulomb = d_geminal_coulomb.data();
  inputs.geminal_obs = d_geminal_obs.data();
  inputs.raw_coulomb_right = d_raw_right.data();
  const auto out =
      aot::run_cc_f12_v_tile_cuda(n_obs, n_aux, n_left, n_right, inputs, d_arena.data(),
                                  d_arena.size(), handle, stream, d_nonfinite.data());

  enqueue_download(result.v, out.v, stream);
  result.contraction_work = aot::cc_f12_v_tile_contraction_work(n_obs, n_aux, n_left, n_right);
  audit_device_nonfinite(d_nonfinite, stream, "evaluate_ccsd_f12_v_tile_cuda");
  device_drain.disarm();
  host_drain.disarm();
  return result;
}

CcsdF12VTileVjpResult pullback_ccsd_f12_v_tile_cuda(std::size_t n_obs, std::size_t n_aux,
                                                    std::size_t n_left, std::size_t n_right,
                                                    std::span<const double> bar_v,
                                                    std::span<const double> fit_left,
                                                    std::span<const double> geminal_obs,
                                                    std::span<const double> raw_coulomb_right,
                                                    cublasHandle_t handle, cudaStream_t stream) {
  require_handle(handle, "pullback_ccsd_f12_v_tile_cuda");
  if (n_obs == 0 || n_aux == 0 || n_left == 0 || n_right == 0) {
    throw std::invalid_argument("pullback_ccsd_f12_v_tile_cuda requires positive dimensions");
  }
  const std::size_t fit_left_size = checked_mul3(n_aux, n_left, n_obs, "ccsd_f12_v_tile_vjp_cuda");
  const std::size_t lr_size = checked_mul(n_left, n_right, "ccsd_f12_v_tile_vjp_cuda");
  const std::size_t obs_sq = checked_mul(n_obs, n_obs, "ccsd_f12_v_tile_vjp_cuda");
  const std::size_t raw_right_size =
      checked_mul3(n_aux, n_right, n_obs, "ccsd_f12_v_tile_vjp_cuda");
  require_size(bar_v, lr_size, "bar_v");
  require_size(fit_left, fit_left_size, "fit_left");
  require_size(geminal_obs, obs_sq, "geminal_obs");
  require_size(raw_coulomb_right, raw_right_size, "raw_coulomb_right");
  require_finite_inputs(bar_v, "bar_v");
  require_finite_inputs(fit_left, "fit_left");
  require_finite_inputs(geminal_obs, "geminal_obs");
  require_finite_inputs(raw_coulomb_right, "raw_coulomb_right");

  CcsdF12VTileVjpResult result;
  result.bar_fit_left.assign(fit_left_size, 0.0);
  result.bar_geminal_coulomb.assign(lr_size, 0.0);
  result.bar_geminal_obs.assign(obs_sq, 0.0);
  result.bar_raw_coulomb_right.assign(raw_right_size, 0.0);
  StreamSyncOnExit host_drain(stream);

  namespace aot = generativeqc::f12::cc_v_tile_cuda_generated;
  DeviceBuffer<double> d_arena(
      aot::cc_f12_v_tile_vjp_arena_elements(n_obs, n_aux, n_left, n_right));
  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  const auto d_bar_v = upload_span(bar_v, stream);
  const auto d_fit_left = upload_span(fit_left, stream);
  const auto d_geminal_obs = upload_span(geminal_obs, stream);
  const auto d_raw_right = upload_span(raw_coulomb_right, stream);
  StreamSyncOnExit device_drain(stream);

  aot::cc_f12_v_tile_vjp_Inputs inputs{};
  inputs.bar_v = d_bar_v.data();
  inputs.fit_left = d_fit_left.data();
  inputs.geminal_obs = d_geminal_obs.data();
  inputs.raw_coulomb_right = d_raw_right.data();
  const auto out =
      aot::run_cc_f12_v_tile_vjp_cuda(n_obs, n_aux, n_left, n_right, inputs, d_arena.data(),
                                      d_arena.size(), handle, stream, d_nonfinite.data());

  enqueue_download(result.bar_fit_left, out.bar_fit_left, stream);
  enqueue_download(result.bar_geminal_coulomb, out.bar_geminal_coulomb, stream);
  enqueue_download(result.bar_geminal_obs, out.bar_geminal_obs, stream);
  enqueue_download(result.bar_raw_coulomb_right, out.bar_raw_coulomb_right, stream);
  result.contraction_work = aot::cc_f12_v_tile_vjp_contraction_work(n_obs, n_aux, n_left, n_right);
  audit_device_nonfinite(d_nonfinite, stream, "pullback_ccsd_f12_v_tile_cuda");
  device_drain.disarm();
  host_drain.disarm();
  return result;
}

TPlusResult evaluate_tplus_cuda(std::span<const double> mp2, std::span<const double> f12_increment,
                                std::span<const double> triples, cublasHandle_t handle,
                                cudaStream_t stream, std::span<const std::uint8_t> inactive,
                                bool compute_cotangents) {
  require_handle(handle, "evaluate_tplus_cuda");
  const std::size_t n_channels = mp2.size();
  if (n_channels == 0) {
    throw std::invalid_argument("evaluate_tplus_cuda requires at least one channel");
  }
  require_size(f12_increment, n_channels, "f12_increment");
  require_size(triples, n_channels, "triples");
  if (!inactive.empty() && inactive.size() != n_channels) {
    throw std::invalid_argument("inactive mask size must match channel count");
  }
  require_finite_inputs(mp2, "mp2");
  require_finite_inputs(f12_increment, "f12_increment");
  require_finite_inputs(triples, "triples");

  std::vector<std::size_t> active_indices;
  active_indices.reserve(n_channels);
  std::vector<double> active_mp2;
  std::vector<double> active_f12;
  std::vector<double> active_triples;
  for (std::size_t c = 0; c < n_channels; ++c) {
    if (!inactive.empty() && inactive[c] != 0) {
      continue;
    }
    if (mp2[c] == 0.0) {
      throw std::invalid_argument("active (T+) channel has zero MP2 denominator");
    }
    active_indices.push_back(c);
    active_mp2.push_back(mp2[c]);
    active_f12.push_back(f12_increment[c]);
    active_triples.push_back(triples[c]);
  }

  TPlusResult result;
  if (compute_cotangents) {
    result.mp2_cotangent.assign(n_channels, 0.0);
    result.f12_cotangent.assign(n_channels, 0.0);
    result.triples_cotangent.assign(n_channels, 0.0);
  }
  result.active_channels = active_indices.size();
  if (active_indices.empty()) {
    return result;
  }

  namespace aot = generativeqc::cc::tplus_cuda_aot;
  const std::size_t n_active = active_indices.size();
  // Pre-allocate all host destinations before enqueuing any async H2D/D2H DMA
  // so `host_drain` drains `stream` before `active_*` or output vectors unwind.
  std::vector<double> energy_vec(1, 0.0);
  std::vector<double> mp2_cot(compute_cotangents ? n_active : 0, 0.0);
  std::vector<double> f12_cot(compute_cotangents ? n_active : 0, 0.0);
  std::vector<double> tri_cot(compute_cotangents ? n_active : 0, 0.0);
  StreamSyncOnExit host_drain(stream);

  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  const auto d_mp2 = upload_span(active_mp2, stream);
  const auto d_f12 = upload_span(active_f12, stream);
  const auto d_triples = upload_span(active_triples, stream);

  if (!compute_cotangents) {
    DeviceBuffer<double> d_arena(aot::tplus_energy_arena_elements(n_active));
    StreamSyncOnExit device_drain(stream);
    aot::tplus_energy_Inputs inputs{};
    inputs.f12_increment = d_f12.data();
    inputs.mp2 = d_mp2.data();
    inputs.triples = d_triples.data();
    const auto out = aot::run_tplus_energy_cuda(n_active, inputs, d_arena.data(), d_arena.size(),
                                                handle, stream, d_nonfinite.data());
    enqueue_download(energy_vec, out.energy, stream);
    audit_device_nonfinite(d_nonfinite, stream, "evaluate_tplus_cuda(energy)");
    device_drain.disarm();
    host_drain.disarm();
    result.energy = energy_vec[0];
    result.contraction_work = aot::tplus_energy_contraction_work(n_active);
    return result;
  }

  DeviceBuffer<double> d_arena(aot::tplus_arena_elements(n_active));
  StreamSyncOnExit device_drain(stream);
  aot::tplus_Inputs inputs{};
  inputs.f12_increment = d_f12.data();
  inputs.mp2 = d_mp2.data();
  inputs.triples = d_triples.data();
  const auto out = aot::run_tplus_cuda(n_active, inputs, d_arena.data(), d_arena.size(), handle,
                                       stream, d_nonfinite.data());

  enqueue_download(energy_vec, out.energy, stream);
  enqueue_download(mp2_cot, out.mp2_cotangent, stream);
  enqueue_download(f12_cot, out.f12_cotangent, stream);
  enqueue_download(tri_cot, out.triples_cotangent, stream);
  audit_device_nonfinite(d_nonfinite, stream, "evaluate_tplus_cuda");
  device_drain.disarm();
  host_drain.disarm();

  result.energy = energy_vec[0];
  for (std::size_t k = 0; k < n_active; ++k) {
    const std::size_t c = active_indices[k];
    result.mp2_cotangent[c] = mp2_cot[k];
    result.f12_cotangent[c] = f12_cot[k];
    result.triples_cotangent[c] = tri_cot[k];
  }
  result.contraction_work = aot::tplus_contraction_work(n_active);
  return result;
}

FocalCombineResult combine_focal_components_cuda(std::span<const double> weights,
                                                 std::span<const double> component_energies,
                                                 std::span<const double> component_forces,
                                                 std::size_t n_coords, cublasHandle_t handle,
                                                 cudaStream_t stream) {
  require_handle(handle, "combine_focal_components_cuda");
  const std::size_t n_components = weights.size();
  if (n_components == 0 || n_coords == 0) {
    throw std::invalid_argument("combine_focal_components_cuda requires positive dimensions");
  }
  const std::size_t forces_size =
      checked_mul(n_components, n_coords, "combine_focal_components_cuda");
  require_size(component_energies, n_components, "component_energies");
  require_size(component_forces, forces_size, "component_forces");
  require_finite_inputs(weights, "weights");
  require_finite_inputs(component_energies, "component_energies");
  require_finite_inputs(component_forces, "component_forces");

  std::vector<double> energy_vec(1, 0.0);
  FocalCombineResult result;
  result.total_force.assign(n_coords, 0.0);
  StreamSyncOnExit host_drain(stream);

  namespace aot = generativeqc::method::f12_focal_cuda_aot;
  DeviceBuffer<double> d_arena(aot::f12_focal_combine_arena_elements(n_components, n_coords));
  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  const auto d_weights = upload_span(weights, stream);
  const auto d_energies = upload_span(component_energies, stream);
  const auto d_forces = upload_span(component_forces, stream);
  StreamSyncOnExit device_drain(stream);

  aot::f12_focal_combine_Inputs inputs{};
  inputs.component_energies = d_energies.data();
  inputs.component_forces = d_forces.data();
  inputs.weights = d_weights.data();
  const auto out =
      aot::run_f12_focal_combine_cuda(n_components, n_coords, inputs, d_arena.data(),
                                      d_arena.size(), handle, stream, d_nonfinite.data());

  enqueue_download(energy_vec, out.total_energy, stream);
  enqueue_download(result.total_force, out.total_force, stream);
  result.contraction_work = aot::f12_focal_combine_contraction_work(n_components, n_coords);
  audit_device_nonfinite(d_nonfinite, stream, "combine_focal_components_cuda");
  device_drain.disarm();
  host_drain.disarm();
  result.total_energy = energy_vec[0];
  return result;
}

FocalCombineResult combine_focal_components_cuda_device(std::span<const double> weights,
                                                        std::span<const double> component_energies,
                                                        std::span<const double> component_forces,
                                                        std::size_t n_coords, int device_id) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CUDA device scope"); };
  runtime::CudaDeviceScope device_scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
  try {
    tensor::CudaContractionContext blas_ctx;
    if (!blas_ctx.prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
        blas_ctx.handle() == nullptr) {
      throw std::runtime_error("failed to prepare CUDA contraction context for focal combine");
    }
    const auto result = combine_focal_components_cuda(weights, component_energies, component_forces,
                                                      n_coords, blas_ctx.handle(), stream);
    blas_ctx.reset();
    cudaStreamDestroy(stream);
    return result;
  } catch (...) {
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    throw;
  }
}

}  // namespace generativeqc::f12
