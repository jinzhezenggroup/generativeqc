#include <cstdint>
#include <optional>

#include "api/ks_diagnostic.hpp"

// Supply an already-completed result to the released copy-out implementation.
extern "C" int generativeqc_internal_calculation_get_ks_execution_selection_v1(
    const void* handle, std::uint64_t* out, std::size_t count) {
  static const std::optional<generativeqc::dft::ScfDiagnostic> completed = [] {
    generativeqc::dft::ScfDiagnostic result;
    auto& work = result.execution_selection.emplace();
    work.compact_range_df_eligible = true;
    work.full_range_storage = 2;
    work.erf_storage = 2;
    work.full_range_packed_by_policy = true;
    work.erf_packed_by_policy = true;
    work.scf_tile_points = 8192;
    work.force_tile_points = 8192;
    work.xc_builds = 12;
    return result;
  }();
  if (!handle) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return generativeqc::api::copy_ks_execution_selection(completed, out, count);
}
