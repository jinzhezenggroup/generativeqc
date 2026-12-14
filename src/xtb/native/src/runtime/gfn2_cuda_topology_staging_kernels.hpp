#ifndef GENERATIVEQC_XTB_RUNTIME_GFN2_CUDA_TOPOLOGY_STAGING_KERNELS_HPP
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.
#define GENERATIVEQC_XTB_RUNTIME_GFN2_CUDA_TOPOLOGY_STAGING_KERNELS_HPP

#include <cuda_runtime_api.h>

#include <cstdint>

namespace generativeqc::xtb::detail::topology_staging_kernels {

struct DeviceKeyView {
  std::int64_t* atom_offsets = nullptr;
  std::int32_t* atomic_numbers = nullptr;
  double* molecular_charges = nullptr;
  std::int32_t* unpaired_electrons = nullptr;
  std::int32_t* spin_channels = nullptr;
  std::int64_t* point_offsets = nullptr;
  std::int64_t* response_offsets = nullptr;
};

/* The device writes exactly this small record for the ordinary fixed-topology path. */
struct DeviceReport {
  std::uint32_t error = 0u;
  std::uint32_t field = 0u;
  std::int64_t index = -1;
  std::uint8_t matches_committed = 0u;
  std::uint8_t reserved[7]{};
  std::int64_t normalized_response_elements = 0;
};

enum class DeviceError : std::uint32_t {
  kSuccess = 0u,
  kInvalidMetadata = 1u,
  kCountOverflow = 2u,
};

/** Launch the single-thread topology metadata validation and committed-key comparison kernel. */
cudaError_t launch_validate_and_compare_topology(
    DeviceKeyView candidate, DeviceKeyView committed, std::int64_t batch_size,
    std::int64_t total_atoms, std::int64_t total_point_charges,
    std::int64_t declared_response_elements, bool point_offsets_supplied,
    bool response_offsets_supplied, bool spin_channels_supplied, bool compare_committed,
    DeviceReport* report, cudaStream_t stream) noexcept;

}  // namespace generativeqc::xtb::detail::topology_staging_kernels

#endif  // GENERATIVEQC_XTB_RUNTIME_GFN2_CUDA_TOPOLOGY_STAGING_KERNELS_HPP
