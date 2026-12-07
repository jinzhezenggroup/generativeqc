#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "api/error.hpp"
#include "dft/scf_diagnostic.hpp"

namespace generativeqc::api {

inline generativeqc_status copy_ks_execution_selection(
    const std::optional<dft::ScfDiagnostic>& source, std::uint64_t* out, std::size_t count) {
  if (!out || count != dft::KsExecutionSelection::field_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!source || !source->execution_selection) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto values = source->execution_selection->values();
  std::copy(values.begin(), values.end(), out);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Unavailable observations never expose their partial/default zeros as evidence. */
inline generativeqc_status copy_ks_coulomb_exchange_work(
    const std::optional<dft::ScfDiagnostic>& source,
    generativeqc_ks_coulomb_exchange_work_v1* out) {
  if (out && !valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!source) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (out) {
    const auto& work = source->coulomb_exchange_work;
    *out = {sizeof(*out), GENERATIVEQC_ABI_VERSION, work.complete ? 1 : 0,
            work.complete ? work.coulomb_applications : 0,
            work.complete ? work.exchange_applications : 0};
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Copy only validated caller-owned descriptors, without allocating another
 * history or changing the method's numerical state. Validate every row before
 * writing any output so a malformed tail row cannot publish a partial result. */
inline generativeqc_status copy_ks_diagnostic(const std::optional<dft::ScfDiagnostic>& source,
                                              generativeqc_ks_diagnostic* out,
                                              generativeqc_ks_iteration* history,
                                              std::uint32_t history_capacity) {
  if (out && !valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!history && history_capacity) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!source) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto& value = *source;
  if (value.history.size() > std::numeric_limits<std::uint32_t>::max())
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  if (history) {
    if (history_capacity < value.history.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t i = 0; i < value.history.size(); ++i)
      if (!valid_descriptor(history + i)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (out) {
    *out = {sizeof(*out),
            GENERATIVEQC_ABI_VERSION,
            value.scf_domain_version,
            static_cast<std::uint32_t>(value.ao_order),
            static_cast<std::uint32_t>(value.history.size()),
            value.initial_density_used ? 1 : 0,
            {value.occupations[0], value.occupations[1]},
            value.grid_points,
            value.tile_points,
            value.fock_builds,
            {value.electrons[0], value.electrons[1]},
            value.components.nuclear,
            value.components.one_electron,
            value.components.hartree,
            value.components.xc + value.components.exact_exchange,
            value.density_change,
            value.physical_residual};
  }
  if (history)
    for (std::size_t i = 0; i < value.history.size(); ++i) {
      const auto& row = value.history[i];
      history[i] = {sizeof(*history),       GENERATIVEQC_ABI_VERSION,
                    row.iteration,          row.occupation_stabilized ? 1 : 0,
                    row.components.nuclear, row.components.one_electron,
                    row.components.hartree, row.components.xc + row.components.exact_exchange,
                    row.energy_change,      row.density_change,
                    row.physical_residual,  {row.electrons[0], row.electrons[1]}};
    }
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace generativeqc::api
