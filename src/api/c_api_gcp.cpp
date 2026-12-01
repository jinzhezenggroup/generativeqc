#include <climits>
#include <cstdint>

#include "api/error.hpp"
#include "api/ks_correction_resources.h"
#include "dft/dispersion/d4_resources.hpp"
#include "dft/dispersion/gcp_r2scan3c.hpp"
#include "generativeqc/generativeqc.h"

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

GENERATIVEQC_API generativeqc_status generativeqc_resource_ks_r2scan3c_v1(
    generativeqc_backend backend, const std::uint32_t* atom_counts, std::uint32_t system_count,
    std::uint64_t* output, std::size_t count) {
  if (!atom_counts || !system_count || !output || count != 8)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if !GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  try {
    const auto layout = generativeqc::dft::dispersion::ks_r2scan3c_resource_usage(
        backend, std::span(atom_counts, system_count));
    output[0] = layout.d4.plan_host_bytes;
    output[1] = layout.d4.execution_host_bytes;
    output[2] = layout.d4.device_bytes;
    output[3] = layout.d4.table_bytes;
    output[4] = layout.d4.workspace_bytes;
    output[5] = layout.gcp_host_bytes;
    output[6] = layout.gcp_device_bytes;
    output[7] = layout.minimum_maximum_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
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

}  // extern "C"
