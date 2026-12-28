#ifndef GENERATIVEQC_XTB_RUNTIME_MOLECULAR_REQUEST_HPP
#define GENERATIVEQC_XTB_RUNTIME_MOLECULAR_REQUEST_HPP

#include <string>

#include "runtime/types.hpp"

namespace generativeqc::xtb::detail {

// The native adapter serves GenerativeQC's molecular energy/force/charge and
// QM/MM electrostatic-embedding endpoints (explicit MM point charges plus
// caller-supplied periodic APCE shifts/response matrices, fresh or warm SCC).
// Native lattice PBC and generic interaction-attachment APIs remain rejected
// on the molecular path so unsupported terms are never silently dropped.
inline generativeqc_xtb_status_t validate_molecular_request(
    const generativeqc_xtb_batch_t& batch, const generativeqc_xtb_compute_options_t& options,
    std::string& error) {
  constexpr auto supported = GENERATIVEQC_XTB_COMPUTE_ENERGY | GENERATIVEQC_XTB_COMPUTE_FORCES |
                             GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES |
                             GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES;
  const bool supported_start_mode = options.scc_start_mode == GENERATIVEQC_XTB_SCC_START_FRESH ||
                                    options.scc_start_mode == GENERATIVEQC_XTB_SCC_START_WARM;
  if (batch.batch_size < 1 || options.model != GENERATIVEQC_XTB_MODEL_GFN2_XTB ||
      !supported_start_mode || (options.flags & ~supported) != 0u ||
      batch.total_point_charges < 0 || batch.total_charge_response_elements < 0 ||
      batch.total_interactions != 0 || batch.cell_matrices.data != nullptr ||
      batch.cell_matrices.size_bytes != 0u || batch.periodic_axes.data != nullptr ||
      batch.periodic_axes.size_bytes != 0u || batch.interaction_descriptors.data != nullptr ||
      batch.interaction_descriptors.size_bytes != 0u || batch.interaction_payload.data != nullptr ||
      batch.interaction_payload.size_bytes != 0u) {
    error =
        "native GFN2 supports molecular energy/force/charge and QM/MM embedding batches with fresh "
        "or warm SCC";
    return GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

}  // namespace generativeqc::xtb::detail
#endif
