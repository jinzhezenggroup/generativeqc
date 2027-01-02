#pragma once

#include <cstddef>
#include <optional>
#include <span>

#include "core/types.hpp"
#include "dft/grid.hpp"
#include "generativeqc/generativeqc.h"
#include "methods/dft_method_preparation.hpp"
#include "scf/types.hpp"

namespace generativeqc::dft {
struct CudaStationaryBinding;
}

namespace generativeqc::scf {
class PreparedFockPlan;
}

namespace generativeqc::methods::detail {

/** Select the compiled native CUDA stationary force binding for a KS plan.
 *
 * Centralizes all functional/representation/angular/precision/DF admission
 * rules consumed by both preparation-time capacity queries and prepared-owner
 * gradient execution. Returns nullptr when no compiled CUDA stationary binding
 * covers the requested configuration.
 */
const dft::CudaStationaryBinding* native_cuda_stationary_binding(
    const NativeKsExecutionPlan& execution_plan, const scf::ScfOptions& options,
    const dft::GridSpec& grid, bool all_electron, std::size_t maximum_angular, std::size_t aos,
    std::size_t atoms, bool qualify_through_d = false,
    std::optional<core::BasisRepresentation> representation = std::nullopt) noexcept;

/** Determine the first-order DF derivative order (0 or 1) required on the
 * primary ordinary_fock_ provider at KsPreparedState construction. */
unsigned ks_fitted_primary_derivative_order(const NativeKsExecutionPlan& execution_plan,
                                            const scf::ScfOptions& options,
                                            generativeqc_backend backend) noexcept;

/** Verify that prepared primary (and, for range-separated hybrids, LR) DF
 * providers satisfy response validity before admitting CUDA stationary forces. */
bool ks_cuda_df_stationary_response_valid(const NativeKsExecutionPlan& execution_plan,
                                          const scf::ScfOptions& options,
                                          const scf::PreparedFockPlan& primary_fock,
                                          const scf::PreparedFockPlan* range_correction) noexcept;

/** True when a system carries scalar ECP terms or nonzero ECP core electrons. */
bool ks_system_has_ecp(const core::System& system) noexcept;

/** Validate batch-level all-electron, angular, and partition-order invariants
 * for fitted CUDA WB97X RKS preparation. Throws MethodError on refusal. */
void ks_validate_wb97x_df_batch(const NativeKsExecutionPlan& execution_plan,
                                const scf::ScfOptions& options, const dft::GridSpec& grid,
                                generativeqc_backend backend, std::span<const core::System> systems,
                                const std::optional<core::System>& auxiliary);

}  // namespace generativeqc::methods::detail
