#include <climits>
#include <cstdint>

#include "api/error.hpp"
#include "dft/dispersion/gcp_r2scan3c.hpp"
#include "generativeqc/generativeqc.h"

#if GENERATIVEQC_HAS_CUDA
#include "dft/dispersion/gcp_resources.hpp"
#endif

namespace {

generativeqc_status public_status(generativeqc::dft::dispersion::GCPStatus status) {
  using generativeqc::dft::dispersion::GCPStatus;
  switch (status) {
    case GCPStatus::success:
      return GENERATIVEQC_STATUS_SUCCESS;
    case GCPStatus::invalid_argument:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    case GCPStatus::unsupported_element:
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    case GCPStatus::coincident_atoms:
    case GCPStatus::numerical_failure:
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

}  // namespace

extern "C" {

const char* generativeqc_r2scan3c_gcp_provider_identity(void) { return "r2scan3c-gcp-cpu-v1"; }

/** Shape-only quote for the retained CUDA gCP owner used in split planning. */
GENERATIVEQC_API generativeqc_status generativeqc_resource_ks_gcp_cuda_v1(std::uint32_t atoms,
                                                                          std::uint64_t* output,
                                                                          std::size_t count) {
  if (!output || count != 2 || !atoms || atoms > INT_MAX / 3)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  try {
    const auto usage = generativeqc::dft::dispersion::r2scan3c_gcp_resource_usage(
        GENERATIVEQC_BACKEND_CUDA, atoms);
    output[0] = usage.host_bytes;
    output[1] = usage.device_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_r2scan3c_gcp_evaluate(const int32_t* atomic_numbers,
                                                       uint32_t atom_count,
                                                       const double* coordinates,
                                                       uint32_t coordinate_count, double* energy,
                                                       double* gradient, uint32_t gradient_count) {
  // The native kernel indexes xyz/gradient with signed int expressions (3 * n).
  if (!energy || !atomic_numbers || !coordinates || atom_count == 0 ||
      atom_count > static_cast<uint32_t>(INT_MAX / 3) || coordinate_count != 3u * atom_count ||
      ((!gradient && gradient_count != 0) || (gradient && gradient_count != coordinate_count))) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    return public_status(generativeqc::dft::dispersion::evaluate_r2scan3c_gcp(
        static_cast<int>(atom_count), atomic_numbers, coordinates,
        generativeqc::dft::dispersion::r2scan3c_gcp_parameters(), energy, gradient));
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

/** Private linked AOT CPU r2SCAN-3c gCP Hessian-vector product.
 * Transactional: output is left untouched on any error. */
GENERATIVEQC_API generativeqc_status generativeqc_r2scan3c_gcp_hvp_v1(
    const int32_t* atomic_numbers, uint32_t atom_count, const double* coordinates,
    uint32_t coordinate_count, const double* direction, uint32_t direction_count, double* output,
    uint32_t output_count) {
  if (!atomic_numbers || !coordinates || !direction || !output || atom_count == 0 ||
      atom_count > static_cast<uint32_t>(INT_MAX / 3)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const std::uint32_t expected = 3u * atom_count;
  if (coordinate_count != expected || direction_count != expected || output_count != expected) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    return public_status(generativeqc::dft::dispersion::evaluate_r2scan3c_gcp_hvp(
        static_cast<int>(atom_count), atomic_numbers, coordinates, direction,
        generativeqc::dft::dispersion::r2scan3c_gcp_parameters(), output));
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

}  // extern "C"
