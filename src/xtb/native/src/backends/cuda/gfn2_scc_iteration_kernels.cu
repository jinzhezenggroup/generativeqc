// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.
// Device kernels extracted from gfn2_scc_iteration.cu so the ~3,930-LOC host
// binding validation and orchestration layer compiles with the host C++ compiler.

#include <cuda_runtime_api.h>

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

}  // namespace generativeqc::xtb::detail::cuda::scc_iteration_kernels
