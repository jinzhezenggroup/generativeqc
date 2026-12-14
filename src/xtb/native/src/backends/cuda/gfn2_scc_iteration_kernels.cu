// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.
// Device kernels extracted from gfn2_scc_iteration.cu,
// gfn2_scc_iteration_initialize.cu, gfn2_scc_setup_eigensolver.cu,
// gfn2_post_scc_potential.cu, and gfn2_cuda_topology_staging.cu so their
// host validation and orchestration layers compile with the host C++ compiler.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/gfn2_post_scc_potential.cuh"
#include "backends/cuda/gfn2_scc_iteration_test.cuh"
#include "runtime/gfn2_cuda_topology_staging.hpp"
#include "runtime/gfn2_cuda_topology_staging_kernels.hpp"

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

namespace {

constexpr std::uint32_t kPostSccInvalidRequestedMask = 1u;
constexpr std::uint32_t kPostSccIneligibleGeometry = 2u;
constexpr std::uint32_t kPostSccStaleGeometry = 3u;
constexpr std::uint32_t kPostSccInvalidGeometryEpoch = 4u;
constexpr std::uint32_t kPostSccInvalidEligibilityMask = 5u;
constexpr std::uint32_t kPostSccClosedStageWithoutCode = 0x00fffffeu;

__global__ void post_scc_initialize_activity_kernel(Gfn2ForceDeviceActivity source,
                                                    Gfn2GeometryEpochConsumerDevice geometry,
                                                    int dynamic_epoch, std::uint8_t* active_mask,
                                                    std::uint32_t* sequence_active,
                                                    std::uint32_t* system_errors,
                                                    std::uint32_t* device_error) {
  __shared__ std::uint64_t epoch;
  __shared__ int invalid_geometry;
  if (threadIdx.x == 0) {
    *sequence_active = 1u;
    epoch = dynamic_epoch != 0 ? *geometry.epoch.value : 0u;
    invalid_geometry = dynamic_epoch != 0 && epoch == 0u ? 1 : 0;
  }
  __syncthreads();
  for (std::int64_t system = threadIdx.x; system < source.batch_elements; system += blockDim.x) {
    active_mask[system] = 0u;
    const std::uint8_t requested = source.requested_mask[system];
    if (requested > 1u) {
      system_errors[system] = gfn2_post_scc_potential_error(Gfn2PostSccPotentialStage::kActivity,
                                                            kPostSccInvalidRequestedMask);
    } else if (requested == 1u &&
               source.system_statuses[system] == GENERATIVEQC_XTB_STATUS_SUCCESS) {
      if (dynamic_epoch == 0) {
        active_mask[system] = 1u;
        continue;
      }
      const std::uint8_t eligible = geometry.eligible_mask[system];
      if (eligible > 1u) {
        atomicExch(&invalid_geometry, 1);
      } else if (eligible == 0u) {
        system_errors[system] = gfn2_post_scc_potential_error(Gfn2PostSccPotentialStage::kActivity,
                                                              kPostSccIneligibleGeometry);
      } else if (geometry.committed_generations[system] != epoch) {
        system_errors[system] = gfn2_post_scc_potential_error(Gfn2PostSccPotentialStage::kActivity,
                                                              kPostSccStaleGeometry);
      } else {
        active_mask[system] = 1u;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && invalid_geometry != 0) {
    const std::uint32_t raw =
        epoch == 0u ? kPostSccInvalidGeometryEpoch : kPostSccInvalidEligibilityMask;
    atomicCAS(device_error, 0u,
              gfn2_post_scc_potential_error(Gfn2PostSccPotentialStage::kActivity, raw));
    atomicExch(sequence_active, 0u);
  }
}

__global__ void post_scc_merge_stage_kernel(
    std::int64_t batch_size, Gfn2PostSccPotentialStage stage,
    const std::uint32_t* stage_system_errors, const std::uint32_t* stage_device_error,
    const std::uint32_t* stage_sequence_active, int plan_only_code, std::uint8_t* active_mask,
    std::uint32_t* sequence_active, std::uint32_t* system_errors, std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (system < batch_size) {
    const std::uint32_t raw = stage_system_errors[system];
    if (raw != 0u && active_mask[system] == 1u) {
      atomicCAS(system_errors + system, 0u, gfn2_post_scc_potential_error(stage, raw));
      active_mask[system] = 0u;
    }
  }
  if (system != 0) {
    return;
  }

  const std::uint32_t raw_device = atomicAdd(const_cast<std::uint32_t*>(stage_device_error), 0u);
  bool peer_summary = false;
  if (raw_device != 0u && plan_only_code == 0) {
    for (std::int64_t peer = 0; peer < batch_size; ++peer) {
      if (stage_system_errors[peer] == raw_device) {
        peer_summary = true;
        break;
      }
    }
  }
  const bool stage_closed = stage_sequence_active != nullptr &&
                            atomicAdd(const_cast<std::uint32_t*>(stage_sequence_active), 0u) != 1u;
  if ((raw_device != 0u && !peer_summary) || stage_closed) {
    const std::uint32_t raw = raw_device == 0u ? kPostSccClosedStageWithoutCode : raw_device;
    atomicCAS(device_error, 0u, gfn2_post_scc_potential_error(stage, raw));
    atomicExch(sequence_active, 0u);
  }
}

__global__ void post_scc_publish_results_kernel(Gfn2SccPotentialDeviceBatch batch,
                                                const std::uint8_t* active_mask,
                                                const std::uint32_t* sequence_active,
                                                Gfn2SccPotentialDeviceResults staged,
                                                const double* staged_shell_scalar,
                                                Gfn2SccPotentialDeviceResults results,
                                                double* shell_scalar) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (atomicAdd(const_cast<std::uint32_t*>(sequence_active), 0u) != 1u ||
      active_mask[system] != 1u) {
    return;
  }
  const std::int64_t shell_begin = batch.qsh_offsets[system];
  const std::int64_t shell_end = batch.qsh_offsets[system + 1];
  const std::int64_t atom_begin = batch.qat_offsets[system];
  const std::int64_t atom_end = batch.qat_offsets[system + 1];
  const std::int64_t dipole_begin = batch.dipole_offsets[system];
  const std::int64_t dipole_end = batch.dipole_offsets[system + 1];
  const std::int64_t quadrupole_begin = batch.quadrupole_offsets[system];
  const std::int64_t quadrupole_end = batch.quadrupole_offsets[system + 1];
  const std::int64_t topology_shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t topology_shell_end = batch.batch_shell_offsets[system + 1];
  for (std::int64_t index = shell_begin + threadIdx.x; index < shell_end; index += blockDim.x) {
    results.shell[index] = staged.shell[index];
  }
  for (std::int64_t index = atom_begin + threadIdx.x; index < atom_end; index += blockDim.x) {
    results.atomic[index] = staged.atomic[index];
  }
  for (std::int64_t index = dipole_begin + threadIdx.x; index < dipole_end; index += blockDim.x) {
    results.dipole[index] = staged.dipole[index];
  }
  for (std::int64_t index = quadrupole_begin + threadIdx.x; index < quadrupole_end;
       index += blockDim.x) {
    results.quadrupole[index] = staged.quadrupole[index];
  }
  for (std::int64_t index = topology_shell_begin + threadIdx.x; index < topology_shell_end;
       index += blockDim.x) {
    shell_scalar[index] = staged_shell_scalar[index];
  }
}

}  // namespace

cudaError_t launch_post_scc_initialize_activity(Gfn2ForceDeviceActivity source,
                                                Gfn2GeometryEpochConsumerDevice geometry,
                                                int dynamic_epoch, std::uint8_t* active_mask,
                                                std::uint32_t* sequence_active,
                                                std::uint32_t* system_errors,
                                                std::uint32_t* device_error, int threads_per_block,
                                                cudaStream_t stream) noexcept {
  post_scc_initialize_activity_kernel<<<1, threads_per_block, 0, stream>>>(
      source, geometry, dynamic_epoch, active_mask, sequence_active, system_errors, device_error);
  return cudaGetLastError();
}

cudaError_t launch_post_scc_merge_stage(
    unsigned int blocks, int threads_per_block, std::int64_t batch_size,
    Gfn2PostSccPotentialStage stage, const std::uint32_t* stage_system_errors,
    const std::uint32_t* stage_device_error, const std::uint32_t* stage_sequence_active,
    int plan_only_code, std::uint8_t* active_mask, std::uint32_t* sequence_active,
    std::uint32_t* system_errors, std::uint32_t* device_error, cudaStream_t stream) noexcept {
  post_scc_merge_stage_kernel<<<blocks, threads_per_block, 0, stream>>>(
      batch_size, stage, stage_system_errors, stage_device_error, stage_sequence_active,
      plan_only_code, active_mask, sequence_active, system_errors, device_error);
  return cudaGetLastError();
}

cudaError_t launch_post_scc_publish_results(
    unsigned int blocks, int threads_per_block, Gfn2SccPotentialDeviceBatch batch,
    const std::uint8_t* active_mask, const std::uint32_t* sequence_active,
    Gfn2SccPotentialDeviceResults staged, const double* staged_shell_scalar,
    Gfn2SccPotentialDeviceResults results, double* shell_scalar, cudaStream_t stream) noexcept {
  post_scc_publish_results_kernel<<<blocks, threads_per_block, 0, stream>>>(
      batch, active_mask, sequence_active, staged, staged_shell_scalar, results, shell_scalar);
  return cudaGetLastError();
}

}  // namespace generativeqc::xtb::detail::cuda::scc_iteration_kernels

namespace generativeqc::xtb::detail::topology_staging_kernels {
namespace {

using Field = Gfn2CudaTopologyStagingField;

__device__ void set_device_failure(DeviceReport* report, DeviceError error, Field field,
                                   std::int64_t index) {
  report->error = static_cast<std::uint32_t>(error);
  report->field = static_cast<std::uint32_t>(field);
  report->index = index;
  report->matches_committed = 0u;
}

template <typename T>
__device__ bool bitwise_equal(const T* first, const T* second, std::int64_t count) {
  for (std::int64_t index = 0; index < count; ++index) {
    if (first[index] != second[index]) return false;
  }
  return true;
}

template <>
__device__ bool bitwise_equal<double>(const double* first, const double* second,
                                      std::int64_t count) {
  for (std::int64_t index = 0; index < count; ++index) {
    if (__double_as_longlong(first[index]) != __double_as_longlong(second[index])) return false;
  }
  return true;
}

__global__ void validate_and_compare_topology_kernel(
    DeviceKeyView candidate, DeviceKeyView committed, std::int64_t batch_size,
    std::int64_t total_atoms, std::int64_t total_point_charges,
    std::int64_t declared_response_elements, bool point_offsets_supplied,
    bool response_offsets_supplied, bool spin_channels_supplied, bool compare_committed,
    DeviceReport* report) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  *report = {};
  report->index = -1;

  if (candidate.atom_offsets[0] != 0) {
    set_device_failure(report, DeviceError::kInvalidMetadata, Field::kAtomOffsets, 0);
    return;
  }
  if (candidate.atom_offsets[batch_size] != total_atoms) {
    set_device_failure(report, DeviceError::kInvalidMetadata, Field::kAtomOffsets, batch_size);
    return;
  }

  std::int64_t response_prefix = 0;
  if (!response_offsets_supplied) candidate.response_offsets[0] = 0;
  if (response_offsets_supplied && candidate.response_offsets[0] != 0) {
    set_device_failure(report, DeviceError::kInvalidMetadata, Field::kChargeResponseOffsets, 0);
    return;
  }
  for (std::int64_t system = 0; system < batch_size; ++system) {
    const std::int64_t begin = candidate.atom_offsets[system];
    const std::int64_t end = candidate.atom_offsets[system + 1];
    if (begin < 0 || end <= begin || end > total_atoms) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kAtomOffsets, system);
      return;
    }
    const std::int64_t atoms = end - begin;
    if (atoms > INT64_MAX / atoms) {
      set_device_failure(report, DeviceError::kCountOverflow, Field::kChargeResponseOffsets,
                         system);
      return;
    }
    const std::int64_t square = atoms * atoms;
    if (square > INT64_MAX - response_prefix) {
      set_device_failure(report, DeviceError::kCountOverflow, Field::kChargeResponseOffsets,
                         system);
      return;
    }
    const std::int64_t next = response_prefix + square;
    if (response_offsets_supplied && (candidate.response_offsets[system] != response_prefix ||
                                      candidate.response_offsets[system + 1] != next)) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kChargeResponseOffsets,
                         system);
      return;
    }
    if (!response_offsets_supplied) candidate.response_offsets[system + 1] = next;
    response_prefix = next;
  }
  if (response_offsets_supplied && declared_response_elements != response_prefix) {
    set_device_failure(report, DeviceError::kInvalidMetadata, Field::kChargeResponseOffsets,
                       batch_size);
    return;
  }
  if (!response_offsets_supplied && declared_response_elements != 0) {
    set_device_failure(report, DeviceError::kInvalidMetadata, Field::kChargeResponseOffsets,
                       batch_size);
    return;
  }
  report->normalized_response_elements = response_prefix;

  for (std::int64_t atom = 0; atom < total_atoms; ++atom) {
    const std::int32_t atomic_number = candidate.atomic_numbers[atom];
    if (atomic_number < 1 || atomic_number > 118) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kAtomicNumbers, atom);
      return;
    }
  }
  for (std::int64_t system = 0; system < batch_size; ++system) {
    if (!isfinite(candidate.molecular_charges[system])) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kMolecularCharges, system);
      return;
    }
    /* +0.0 and -0.0 are the same molecular charge in the public contract.
     * Canonicalize before the bitwise device-key comparison so alternating
     * signed-zero inputs cannot manufacture spurious topology candidates. */
    if (candidate.molecular_charges[system] == 0.0) {
      candidate.molecular_charges[system] = 0.0;
    }
    if (!spin_channels_supplied) candidate.spin_channels[system] = 1;
    if (candidate.spin_channels[system] != 1 && candidate.spin_channels[system] != 2) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kSpinChannels, system);
      return;
    }
  }

  if (!point_offsets_supplied) {
    for (std::int64_t index = 0; index <= batch_size; ++index) {
      candidate.point_offsets[index] = 0;
    }
  } else {
    if (candidate.point_offsets[0] != 0) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kPointChargeOffsets, 0);
      return;
    }
    for (std::int64_t system = 0; system < batch_size; ++system) {
      const std::int64_t begin = candidate.point_offsets[system];
      const std::int64_t end = candidate.point_offsets[system + 1];
      if (begin < 0 || end < begin || end > total_point_charges) {
        set_device_failure(report, DeviceError::kInvalidMetadata, Field::kPointChargeOffsets,
                           system);
        return;
      }
    }
    if (candidate.point_offsets[batch_size] != total_point_charges) {
      set_device_failure(report, DeviceError::kInvalidMetadata, Field::kPointChargeOffsets,
                         batch_size);
      return;
    }
  }

  bool equal = compare_committed;
  if (equal) {
    equal = bitwise_equal(candidate.atom_offsets, committed.atom_offsets, batch_size + 1) &&
            bitwise_equal(candidate.atomic_numbers, committed.atomic_numbers, total_atoms) &&
            bitwise_equal(candidate.molecular_charges, committed.molecular_charges, batch_size) &&
            bitwise_equal(candidate.unpaired_electrons, committed.unpaired_electrons, batch_size) &&
            bitwise_equal(candidate.spin_channels, committed.spin_channels, batch_size) &&
            bitwise_equal(candidate.point_offsets, committed.point_offsets, batch_size + 1) &&
            bitwise_equal(candidate.response_offsets, committed.response_offsets, batch_size + 1);
  }
  report->matches_committed = equal ? 1u : 0u;
}

}  // namespace

cudaError_t launch_validate_and_compare_topology(
    DeviceKeyView candidate, DeviceKeyView committed, std::int64_t batch_size,
    std::int64_t total_atoms, std::int64_t total_point_charges,
    std::int64_t declared_response_elements, bool point_offsets_supplied,
    bool response_offsets_supplied, bool spin_channels_supplied, bool compare_committed,
    DeviceReport* report, cudaStream_t stream) noexcept {
  validate_and_compare_topology_kernel<<<1, 1, 0, stream>>>(
      candidate, committed, batch_size, total_atoms, total_point_charges,
      declared_response_elements, point_offsets_supplied, response_offsets_supplied,
      spin_channels_supplied, compare_committed, report);
  return cudaGetLastError();
}

}  // namespace generativeqc::xtb::detail::topology_staging_kernels
