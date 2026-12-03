#pragma once

// Host-side lifetime controls for per-device CUDA stack backing.

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace generativeqc::runtime {

/** Observe the current context's baseline before preparation can grow its
 * stack. The caller has already selected device. A failed probe leaves
 * acquisition responsible for querying the limit. */
void cuda_record_stack_baseline(int device);

/** Own one stack floor on the current CUDA context. Reacquiring the same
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
  bool has_context_id_{false};
  std::uint64_t context_id_{};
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
  bool has_context_id_{false};
  std::uint64_t context_id_{};
  std::size_t recorded_bytes_{};
};

}  // namespace generativeqc::runtime
