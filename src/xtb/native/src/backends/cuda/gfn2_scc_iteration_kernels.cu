// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.
// Device kernels extracted from gfn2_scc_iteration.cu,
// gfn2_scc_iteration_initialize.cu, and gfn2_scc_setup_eigensolver.cu so their
// host validation and orchestration layers compile with the host C++ compiler.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/gfn2_scc_iteration_test.cuh"

namespace generativeqc::xtb::detail::cuda::scc_iteration_kernels {
namespace {

__global__ void open_stage_sequence_kernel(std::uint32_t* sequence_active) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *sequence_active = 1u;
  }
}

template <typename T>
__device__ void copy_device_range(const T* source, T* destination, std::int64_t begin,
                                  std::int64_t end) {
  for (std::int64_t index = begin + threadIdx.x; index < end; index += blockDim.x) {
    destination[index] = source[index];
  }
}

/*
 * The CPU driver clones mixer history before every transition. Mirroring that
 * transaction is essential after a failed publication or replay: staged
 * scratch may be dirty while the public history is still authoritative.
 */
__global__ void stage_active_mixer_kernel(Gfn2WavefunctionLayoutView wavefunction_layout,
                                          std::int64_t history_size,
                                          Gfn2SccIterationDeviceActivity activity,
                                          Gfn2SccMixerDeviceState source,
                                          Gfn2SccMixerDeviceState destination) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (*activity.sequence_active != 1u || activity.active_mask[system] != 1u) {
    return;
  }
  /* Mixer vectors contain every charge/magnetization qsh, dipole, and
   * quadrupole channel. Physical topology offsets are therefore insufficient
   * for a mixed-spin batch: use the canonical nspin-expanded partitions.
   * Restricted layouts carry identical physical and spin-aware offsets, so
   * this preserves the historical byte ranges exactly. */
  const std::int64_t vector_begin = wavefunction_layout.spin_shell_offsets[system] +
                                    9 * wavefunction_layout.spin_atom_offsets[system];
  const std::int64_t vector_end = wavefunction_layout.spin_shell_offsets[system + 1] +
                                  9 * wavefunction_layout.spin_atom_offsets[system + 1];
  const std::int64_t history_begin = vector_begin * history_size;
  const std::int64_t history_end = vector_end * history_size;
  const std::int64_t omega_begin = system * history_size;
  const std::int64_t omega_end = omega_begin + history_size;

  copy_device_range(source.current_inputs, destination.current_inputs, vector_begin, vector_end);
  copy_device_range(source.previous_inputs, destination.previous_inputs, vector_begin, vector_end);
  copy_device_range(source.previous_residuals, destination.previous_residuals, vector_begin,
                    vector_end);
  copy_device_range(source.df_history, destination.df_history, history_begin, history_end);
  copy_device_range(source.u_history, destination.u_history, history_begin, history_end);
  copy_device_range(source.omega, destination.omega, omega_begin, omega_end);
  __syncthreads();
  if (threadIdx.x == 0) {
    destination.residual_rms[system] = source.residual_rms[system];
    destination.residual_maximum[system] = source.residual_maximum[system];
    destination.iterations[system] = source.iterations[system];
    destination.restart_counts[system] = source.restart_counts[system];
    destination.system_statuses[system] = source.system_statuses[system];
    destination.initialized[system] = source.initialized[system];
    destination.residual_converged[system] = source.residual_converged[system];
  }
}

#if defined(GENERATIVEQC_XTB_CUDA_TEST_HOOKS)
__global__ void inject_test_stage_fault_kernel(Gfn2SccStageDeviceReport report, std::int64_t system,
                                               std::uint32_t raw_code) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  if (report.system_code_format == Gfn2SccStageCodeFormat::kGenerativeQCXtbStatus) {
    auto* statuses = const_cast<generativeqc_xtb_status_t*>(
        static_cast<const generativeqc_xtb_status_t*>(report.system_codes));
    statuses[system] = static_cast<generativeqc_xtb_status_t>(raw_code);
  } else {
    auto* codes =
        const_cast<std::uint32_t*>(static_cast<const std::uint32_t*>(report.system_codes));
    codes[system] = raw_code;
  }
}
#endif

__global__ void restore_initial_state_if_admitted_kernel(const std::byte* source,
                                                         std::byte* destination, std::size_t bytes,
                                                         const std::uint32_t* request_error) {
  if (*request_error != 0u) return;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  constexpr std::size_t kWordBytes = sizeof(uint4);
  const std::size_t word_count = bytes / kWordBytes;
  const auto* source_words = reinterpret_cast<const uint4*>(source);
  auto* destination_words = reinterpret_cast<uint4*>(destination);
  for (std::size_t word = index; word < word_count; word += stride) {
    destination_words[word] = source_words[word];
  }
  /* Arena images are 256-byte aligned today, but retaining a byte tail keeps
   * the copy correct if a future compatible checkpoint has a shorter suffix. */
  for (std::size_t byte = word_count * kWordBytes + index; byte < bytes; byte += stride) {
    destination[byte] = source[byte];
  }
}

__global__ void snapshot_refactor_activity_kernel(std::int64_t batch_size,
                                                  const std::uint8_t* source,
                                                  const std::uint32_t* request_error,
                                                  std::uint8_t* destination) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (system < batch_size) {
    destination[system] = request_error != nullptr && *request_error != 0u ? 0u : source[system];
  }
}

}  // namespace

cudaError_t launch_open_stage_sequence(const Gfn2SccStageDeviceReport& report,
                                       cudaStream_t stream) noexcept {
  open_stage_sequence_kernel<<<1, 1, 0, stream>>>(
      const_cast<std::uint32_t*>(report.stage_sequence_active));
  return cudaPeekAtLastError();
}

cudaError_t launch_stage_active_mixer(const Gfn2SccIterationBinding& binding,
                                      cudaStream_t stream) noexcept {
  stage_active_mixer_kernel<<<static_cast<unsigned int>(binding.plan.topology.batch_size), 256, 0,
                              stream>>>(
      binding.plan.wavefunction_layout, binding.plan.mixer_policy.history_size,
      binding.workspace.activity, binding.state.mixer, binding.workspace.staged_mixer);
  return cudaPeekAtLastError();
}

#if defined(GENERATIVEQC_XTB_CUDA_TEST_HOOKS)
cudaError_t launch_inject_test_stage_fault(const Gfn2SccStageDeviceReport& report,
                                           const Gfn2SccIterationTestFault& fault,
                                           cudaStream_t stream) noexcept {
  inject_test_stage_fault_kernel<<<1, 1, 0, stream>>>(report, fault.system, fault.raw_code);
  return cudaPeekAtLastError();
}
#endif

cudaError_t launch_restore_initial_state_if_admitted(const void* source, void* destination,
                                                     std::size_t bytes,
                                                     const std::uint32_t* request_error,
                                                     cudaStream_t stream) noexcept {
  constexpr int kThreads = 256;
  constexpr std::size_t kWordBytes = sizeof(uint4);
  const std::size_t work_items = std::max<std::size_t>((bytes + kWordBytes - 1u) / kWordBytes, 1u);
  const auto blocks = static_cast<unsigned int>(
      std::min<std::size_t>((work_items + kThreads - 1u) / kThreads, 65535u));
  restore_initial_state_if_admitted_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::byte*>(source), static_cast<std::byte*>(destination), bytes,
      request_error);
  return cudaPeekAtLastError();
}

cudaError_t launch_snapshot_refactor_activity(std::int64_t batch_size, const std::uint8_t* source,
                                              const std::uint32_t* request_error,
                                              std::uint8_t* destination,
                                              cudaStream_t stream) noexcept {
  constexpr int kActivityThreads = 256;
  const auto activity_blocks =
      static_cast<unsigned int>((batch_size + kActivityThreads - 1) / kActivityThreads);
  snapshot_refactor_activity_kernel<<<activity_blocks, kActivityThreads, 0, stream>>>(
      batch_size, source, request_error, destination);
  return cudaPeekAtLastError();
}

}  // namespace generativeqc::xtb::detail::cuda::scc_iteration_kernels
