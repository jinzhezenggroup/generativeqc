#pragma once

#include <cuda_runtime_api.h>

#include "runtime/cuda_target_info.hpp"

namespace generativeqc::runtime {

/** Query the resource facts used by native contexts and compiler profiles.
 *
 * Every call reads the currently visible device. No ordinal/resource cache is
 * retained across context owners. On NVIDIA/Linux, selected runtime attributes
 * and optional driver name/memory queries avoid expensive unrelated properties.
 * Providers without that complete route retain cudaGetDeviceProperties.
 * Failure clears both outputs; callers never receive a partially qualified GPU.
 */
cudaError_t cuda_device_facts(int device, CudaTargetInfo& target, char (&name)[256]) noexcept;

/** Observe the current device's baseline before preparation can grow its
 * stack. The caller has already selected device. A failed probe leaves
 * acquisition responsible for querying the limit. */
void cuda_record_stack_baseline(int device);

/** Own one stack floor on the current CUDA device. Reacquiring the same
 * request rechecks the current limit. Release after the owner's work drains. */
class CudaStackLease {
 public:
  CudaStackLease() = default;
  ~CudaStackLease() noexcept;
  CudaStackLease(CudaStackLease&&) noexcept;
  CudaStackLease& operator=(CudaStackLease&&) noexcept;
  CudaStackLease(const CudaStackLease&) = delete;
  CudaStackLease& operator=(const CudaStackLease&) = delete;

  cudaError_t acquire(std::size_t minimum_bytes);
  void reset() noexcept;

 private:
  int device_{-1};
  std::size_t minimum_bytes_{};
};

/** Snapshot the current limit immediately before a launch that may grow it.
 * Declare before the stream drain so restoration runs after the drain. */
class CudaStackGrowthScope {
 public:
  CudaStackGrowthScope() = default;
  ~CudaStackGrowthScope() noexcept;
  CudaStackGrowthScope(const CudaStackGrowthScope&) = delete;
  CudaStackGrowthScope& operator=(const CudaStackGrowthScope&) = delete;

  cudaError_t begin();

 private:
  int device_{-1};
  std::size_t recorded_bytes_{};
};

}  // namespace generativeqc::runtime
