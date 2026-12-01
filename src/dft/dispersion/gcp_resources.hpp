#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "generativeqc/generativeqc.h"

#if GENERATIVEQC_HAS_CUDA
#include "dft/dispersion/gcp_cuda.hpp"
#endif

namespace generativeqc::dft::dispersion {

struct GcpResourceUsage {
  std::uint64_t host_bytes{};
  std::uint64_t device_bytes{};
};

/** Bound primal gCP staging and immutable device storage, including gradient
 * staging for an energy-only call. Directional workspace belongs to HVP. */
inline GcpResourceUsage r2scan3c_gcp_resource_usage(generativeqc_backend backend,
                                                    std::size_t atoms) {
  if (!atoms || atoms > std::numeric_limits<int>::max() / 3)
    throw std::invalid_argument("r2SCAN-3c gCP exceeds the coordinate index domain");
  const auto host_bytes =
      static_cast<std::uint64_t>(atoms) * (sizeof(std::int32_t) + 6 * sizeof(double));
  if (backend == GENERATIVEQC_BACKEND_CPU_REFERENCE) return {host_bytes, 0};
#if GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA) return {host_bytes, GcpCudaPlan::numeric_bytes(atoms)};
#endif
  throw std::invalid_argument("r2SCAN-3c gCP requires a supported native backend");
}

}  // namespace generativeqc::dft::dispersion
