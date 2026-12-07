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
#include "f12/generated_f12_mp2_molecular_pair_cuda.cuh"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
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

DeviceBuffer<double> upload_vec(const std::vector<double>& host, cudaStream_t stream) {
  DeviceBuffer<double> dev(host.size());
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(dev.data(), host.data(), host.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
  }
  return dev;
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

void enqueue_download(std::vector<double>& host, const double* dev_ptr, cudaStream_t stream) {
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(host.data(), dev_ptr, host.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync D2H");
  }
}

}  // namespace

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cuda(const core::System& obs_system,
                                                          const core::System& cabs_system,
                                                          const core::System& df_aux_system,
                                                          cublasHandle_t handle,
                                                          cudaStream_t stream,
                                                          const MolecularDfMp2F12Options& options) {
  if (handle == nullptr) {
    throw std::invalid_argument("compute_molecular_df_mp2_f12_cuda requires a non-null handle");
  }
  if (options.unrestricted || obs_system.multiplicity != 1) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_cuda supports only restricted closed-shell references");
  }
  if (!options.active_occupied_rotation.empty() || !options.reference_active_occ_mo.empty() ||
      static_cast<bool>(options.f12_orbital_weight_callback)) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_cuda does not support "
        "active_occupied_rotation, reference_active_occ_mo, or f12_orbital_weight_callback");
  }
  const auto state = prepare_molecular_df_mp2_f12(obs_system, cabs_system, df_aux_system, options);
  const std::size_t n_occ = state.n_occ;
  const auto occ_space = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs, state.orbital_energies_obs, n_occ,
      options.n_frozen_core, options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_cuda", false, "rhf");
  const auto& active_occ = occ_space.active_indices;
  validate_frozen_core_orbital_gap(n_occ, active_occ, state.orbital_energies_obs, 1,
                                   "compute_molecular_df_mp2_f12_cuda");
  const std::size_t n_act = active_occ.size();
  const std::size_t n_frz = occ_space.frozen_indices.size();
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;

  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  // 1. Extended DF Fock and exchange in RI space on GPU.
  namespace cabs_aot = generativeqc::f12::cabs_cuda_generated;
  DeviceBuffer<double> d_fock_arena(
      cabs_aot::extended_df_fock_arena_elements(n_occ, n_ext, n_aux_jk));
  const auto d_hcore = upload_vec(state.hcore_ri, stream);
  const auto d_raw_all = upload_vec(state.raw_coulomb_all, stream);
  const auto d_fit_occ = upload_vec(state.fit_occ, stream);

  cabs_aot::extended_df_fock_Inputs fock_in{};
  fock_in.fit = d_fit_occ.data();
  fock_in.hcore = d_hcore.data();
  fock_in.raw_coulomb_all = d_raw_all.data();
  const auto fock_out =
      cabs_aot::run_extended_df_fock_cuda(n_occ, n_ext, n_aux_jk, fock_in, d_fock_arena.data(),
                                          d_fock_arena.size(), handle, stream, d_nonfinite.data());

  DeviceBuffer<double> d_fock_ri(n_ri * n_ri);
  DeviceBuffer<double> d_exchange_ri(n_ri * n_ri);
  check_cuda(cudaMemcpyAsync(d_fock_ri.data(), fock_out.fock, n_ri * n_ri * sizeof(double),
                             cudaMemcpyDeviceToDevice, stream),
             "cudaMemcpyAsync fock D2D");
  check_cuda(cudaMemcpyAsync(d_exchange_ri.data(), fock_out.exchange, n_ri * n_ri * sizeof(double),
                             cudaMemcpyDeviceToDevice, stream),
             "cudaMemcpyAsync exchange D2D");
  std::vector<double> fock_ri_host(n_ri * n_ri, 0.0);
  {
    StreamSyncOnExit sync_guard(stream);
    enqueue_download(fock_ri_host, d_fock_ri.data(), stream);
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize extended_df_fock");
    sync_guard.disarm();
  }
  validate_and_symmetrize_extended_df_fock_cpu(fock_ri_host, n_ri, n_occ,
                                               state.orbital_energies_obs);

  std::size_t total_work = cabs_aot::extended_df_fock_contraction_work(n_occ, n_ext, n_aux_jk);

  // 2. Solve CABS singles on GPU (#3199).
  const auto cabs = solve_cabs_singles_cuda(n_occ, n_ri, fock_ri_host, handle, stream, false,
                                            options.linalg_plan);
  total_work += cabs.contraction_work;
  double cabs_max_res = 0.0;
  for (double r : cabs.residual) {
    cabs_max_res = std::max(cabs_max_res, std::abs(r));
  }

  // 3. Upload shared F12 metrics and per-occupied-orbital slices once, then run all i <= j pairs.
  const auto d_metric_f12 = upload_vec(state.metric_f12, stream);
  const auto d_metric_f12_sq = upload_vec(state.metric_f12_squared, stream);
  const auto d_metric_f12_over_r = upload_vec(state.metric_f12_over_coulomb, stream);
  const auto d_metric_comm = upload_vec(state.metric_double_commutator, stream);

  std::vector<DeviceBuffer<double>> d_fit_by_occ;
  std::vector<DeviceBuffer<double>> d_raw_coul_by_occ;
  std::vector<DeviceBuffer<double>> d_raw_f12_by_occ;
  std::vector<DeviceBuffer<double>> d_raw_f12_sq_by_occ;
  std::vector<DeviceBuffer<double>> d_raw_f12_over_r_by_occ;
  std::vector<DeviceBuffer<double>> d_raw_comm_by_occ;
  std::vector<DeviceBuffer<double>> d_select;
  d_fit_by_occ.reserve(n_occ);
  d_raw_coul_by_occ.reserve(n_occ);
  d_raw_f12_by_occ.reserve(n_occ);
  d_raw_f12_sq_by_occ.reserve(n_occ);
  d_raw_f12_over_r_by_occ.reserve(n_occ);
  d_raw_comm_by_occ.reserve(n_occ);
  d_select.reserve(n_occ);
  std::vector<std::vector<double>> select_host(n_occ, std::vector<double>(n_occ, 0.0));
  for (std::size_t i = 0; i < n_occ; ++i) {
    d_fit_by_occ.push_back(upload_vec(state.fit_by_occ[i], stream));
    d_raw_coul_by_occ.push_back(upload_vec(state.raw_coulomb_by_occ[i], stream));
    d_raw_f12_by_occ.push_back(upload_vec(state.raw_f12_by_occ[i], stream));
    d_raw_f12_sq_by_occ.push_back(upload_vec(state.raw_f12_squared_by_occ[i], stream));
    d_raw_f12_over_r_by_occ.push_back(upload_vec(state.raw_f12_over_coulomb_by_occ[i], stream));
    d_raw_comm_by_occ.push_back(upload_vec(state.raw_double_commutator_by_occ[i], stream));
    select_host[i][i] = 1.0;
    d_select.push_back(upload_vec(select_host[i], stream));
  }

  namespace pair_aot = generativeqc::f12::mp2_pair_cuda_generated;
  const std::size_t diag_arena = pair_aot::mp2_f12_diag_arena_elements(n_occ, n_vir, n_cabs, n_aux);
  const std::size_t offdiag_arena =
      (n_occ > 1) ? pair_aot::mp2_f12_offdiag_arena_elements(n_occ, n_vir, n_cabs, n_aux) : 0;
  DeviceBuffer<double> d_pair_arena(std::max(diag_arena, offdiag_arena));

  double mp2_energy = 0.0;
  double f12_energy = 0.0;
  const std::size_t vir_sq = n_vir * n_vir;
  // Pre-allocate host staging buffers once so no allocation can throw between
  // enqueued async D2H copies and the stream synchronization barrier.
  std::vector<double> pe_host(1, 0.0);
  std::vector<double> g_host(vir_sq, 0.0);
  std::vector<double> inv_gap_host(vir_sq, 0.0);

  for (std::size_t ia = 0; ia < n_act; ++ia) {
    const std::size_t i = active_occ[ia];
    pair_aot::mp2_f12_diag_Inputs din{};
    din.exchange = d_exchange_ri.data();
    din.fit_i = d_fit_by_occ[i].data();
    din.fock = d_fock_ri.data();
    din.metric_double_commutator = d_metric_comm.data();
    din.metric_f12 = d_metric_f12.data();
    din.metric_f12_over_coulomb = d_metric_f12_over_r.data();
    din.metric_f12_squared = d_metric_f12_sq.data();
    din.raw_coulomb_i = d_raw_coul_by_occ[i].data();
    din.raw_double_commutator_i = d_raw_comm_by_occ[i].data();
    din.raw_f12_i = d_raw_f12_by_occ[i].data();
    din.raw_f12_over_coulomb_i = d_raw_f12_over_r_by_occ[i].data();
    din.raw_f12_squared_i = d_raw_f12_sq_by_occ[i].data();
    din.select_i = d_select[i].data();

    const auto dout =
        pair_aot::run_mp2_f12_diag_cuda(n_occ, n_vir, n_cabs, n_aux, din, d_pair_arena.data(),
                                        d_pair_arena.size(), handle, stream, d_nonfinite.data());
    {
      StreamSyncOnExit sync_guard(stream);
      enqueue_download(pe_host, dout.pair_energy, stream);
      enqueue_download(g_host, dout.g, stream);
      enqueue_download(inv_gap_host, dout.inverse_gap, stream);
      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize mp2_f12_diag");
      sync_guard.disarm();
    }

    f12_energy += pe_host[0];
    total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ, n_vir, n_cabs, n_aux);
    for (std::size_t ab = 0; ab < vir_sq; ++ab) {
      mp2_energy -= g_host[ab] * g_host[ab] * inv_gap_host[ab];
    }

    for (std::size_t ja = ia + 1; ja < n_act; ++ja) {
      const std::size_t j = active_occ[ja];
      pair_aot::mp2_f12_offdiag_Inputs oin{};
      oin.exchange = d_exchange_ri.data();
      oin.fit_i = d_fit_by_occ[i].data();
      oin.fit_j = d_fit_by_occ[j].data();
      oin.fock = d_fock_ri.data();
      oin.metric_double_commutator = d_metric_comm.data();
      oin.metric_f12 = d_metric_f12.data();
      oin.metric_f12_over_coulomb = d_metric_f12_over_r.data();
      oin.metric_f12_squared = d_metric_f12_sq.data();
      oin.raw_coulomb_j = d_raw_coul_by_occ[j].data();
      oin.raw_double_commutator_i = d_raw_comm_by_occ[i].data();
      oin.raw_double_commutator_j = d_raw_comm_by_occ[j].data();
      oin.raw_f12_i = d_raw_f12_by_occ[i].data();
      oin.raw_f12_j = d_raw_f12_by_occ[j].data();
      oin.raw_f12_over_coulomb_i = d_raw_f12_over_r_by_occ[i].data();
      oin.raw_f12_over_coulomb_j = d_raw_f12_over_r_by_occ[j].data();
      oin.raw_f12_squared_i = d_raw_f12_sq_by_occ[i].data();
      oin.raw_f12_squared_j = d_raw_f12_sq_by_occ[j].data();
      oin.select_i = d_select[i].data();
      oin.select_j = d_select[j].data();

      const auto oout = pair_aot::run_mp2_f12_offdiag_cuda(n_occ, n_vir, n_cabs, n_aux, oin,
                                                           d_pair_arena.data(), d_pair_arena.size(),
                                                           handle, stream, d_nonfinite.data());
      {
        StreamSyncOnExit sync_guard(stream);
        enqueue_download(pe_host, oout.pair_energy, stream);
        enqueue_download(g_host, oout.g, stream);
        enqueue_download(inv_gap_host, oout.inverse_gap, stream);
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize mp2_f12_offdiag");
        sync_guard.disarm();
      }

      f12_energy += pe_host[0];
      total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ, n_vir, n_cabs, n_aux);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double gab = g_host[a * n_vir + b];
          const double gba = g_host[b * n_vir + a];
          const double d = inv_gap_host[a * n_vir + b];
          mp2_energy -= 2.0 * (2.0 * gab - gba) * gab * d;
        }
      }
    }
  }

  int host_nonfinite = 0;
  check_cuda(cudaMemcpyAsync(&host_nonfinite, d_nonfinite.data(), sizeof(int),
                             cudaMemcpyDeviceToHost, stream),
             "cudaMemcpyAsync nonfinite");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize final");
  if (host_nonfinite != 0) {
    throw std::runtime_error("compute_molecular_df_mp2_f12_cuda produced non-finite device values");
  }

  MolecularDfMp2F12Result result;
  result.hf_energy = state.hf_energy;
  result.cabs_singles_energy = cabs.energy;
  result.mp2_ordinary_energy = mp2_energy;
  result.f12_correction_energy = f12_energy;
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.n_occ = n_occ;
  result.n_vir = n_vir;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.n_aux_jk = n_aux_jk;
  result.n_obs_ao = state.n_obs_ao;
  result.n_frozen_core = n_frz;
  result.frozen_occupied_indices = occ_space.frozen_indices;
  result.scf_iterations = state.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.contraction_work = total_work;
  result.mo_coefficients_obs = state.mo_coefficients_obs;
  result.obs_overlap = state.obs_overlap;
  result.aux_tile_count_jk = state.aux_tile_count_jk;
  result.aux_tile_count_corr = state.aux_tile_count_corr;
  result.orbital_energies_obs = state.orbital_energies_obs;
  result.homo_energy = state.homo_energy;
  result.lumo_energy = state.lumo_energy;
  result.stability_restarts = state.stability_restarts;
  result.internal_stability = state.internal_stability;
  result.external_stability = state.external_stability;
  if (options.compute_forces) {
    const auto cpu_forces =
        compute_molecular_df_mp2_f12_cpu(obs_system, cabs_system, df_aux_system, options);
    result.contraction_work += cpu_forces.contraction_work;
    result.hf_forces = cpu_forces.hf_forces;
    result.cabs_singles_forces = cpu_forces.cabs_singles_forces;
    result.mp2_ordinary_forces = cpu_forces.mp2_ordinary_forces;
    result.f12_correction_forces = cpu_forces.f12_correction_forces;
    result.total_forces = cpu_forces.total_forces;
    result.used_ozaki_cabs_cotangent = cpu_forces.used_ozaki_cabs_cotangent;
  }
  return result;
}

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id, const MolecularDfMp2F12Options& options) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CUDA device scope"); };
  runtime::CudaDeviceScope device_scope(device_id, cuda_throw);
  // Reclaim any launch-time per-thread CUDA stack growth above entry/lease floors
  // after all F12 device work drains on this device (#3531).
  runtime::CudaStackGrowthScope stack_growth;
  static_cast<void>(stack_growth.begin());

  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
  try {
    tensor::CudaContractionContext blas_ctx;
    // Bind a budgeted 4 MiB cuBLAS workspace pool (with automatic 0-byte fallback
    // on allocation pressure) to avoid split-K serialization (#3531).
    if (!blas_ctx.prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
        blas_ctx.handle() == nullptr) {
      throw std::runtime_error("failed to prepare CUDA contraction context for DF-MP2-F12");
    }
    const auto result = compute_molecular_df_mp2_f12_cuda(obs_system, cabs_system, df_aux_system,
                                                          blas_ctx.handle(), stream, options);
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
