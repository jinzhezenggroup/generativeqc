#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "core/types.hpp"
#include "dft/grid.hpp"
#include "generativeqc/generativeqc.h"
#include "methods/dft_method_preparation.hpp"
#include "runtime/resource_ledger.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/types.hpp"

namespace generativeqc::methods::detail {

/** Own auxiliary shells and rebind centers when a batch item moves. The source
 * owner copies the result, so descriptor/temporary system lifetimes never leak
 * into a prepared calculation. Native callers supply an already decoded System
 * without an opaque C ABI handle; that explicit source must take precedence.
 * Only omission of both forms requests the orbital basis as the fit basis. */
std::optional<core::System> ks_auxiliary_template(const generativeqc_method_descriptor& descriptor,
                                                  const core::System* native_auxiliary);

void validate_ks_auxiliary_geometry(const core::System& system,
                                    const std::optional<core::System>& auxiliary);

std::optional<core::System> ks_auxiliary_for_system(const core::System& system,
                                                    std::optional<core::System> auxiliary);

/** The method's global ledger supplies the budget. Size the common direct
 * source explicitly so its standalone default cap is not a second KS limit. */
unsigned ks_direct_derivative_order(const scf::ResolvedFockBuild& strategy,
                                    generativeqc_backend backend,
                                    const NativeKsExecutionPlan& plan) noexcept;

/** Retain the existing generated DF response only for the semilocal CUDA J
 * domain. Hybrid/RSH/nonlocal promotion remains a separate provider contract. */
unsigned ks_fitted_derivative_order(const scf::ResolvedFockBuild& strategy,
                                    generativeqc_backend backend) noexcept;

enum class KsProviderPurpose { scf, mandatory_scf, derivative_only };

/** Keep SCF's established optional J allowance separate from a lazy force lease.
 * Derivative order alone cannot distinguish these owners: the primary SCF
 * provider also retains first-order resources for the eventual force. */
std::size_t ks_provider_bytes(const core::System& system, generativeqc_backend backend,
                              unsigned direct_derivative_order = 0,
                              KsProviderPurpose purpose = KsProviderPurpose::scf);

/** An explicit DF envelope covers both independent radial owners. Zero keeps
 * automatic admission; never turn a small explicit half into that sentinel. */
std::size_t ks_fitted_provider_budget(const scf::ScfOptions& options,
                                      const NativeKsExecutionPlan& plan, bool long_range);

scf::FockOccupiedProjectionReservation ks_fitted_projection_reservation(
    const core::System& system, const NativeKsExecutionPlan& execution_plan,
    const scf::ResolvedFockBuild& strategy);

#if GENERATIVEQC_HAS_CUDA
bool cuda_rsh_provider_compatible(const scf::PreparedFockPlan& provider,
                                  const scf::ResolvedFockBuild& correction,
                                  const scf::PreparedFockPlan* range_provider) noexcept;

/** Use the same resolved full-range DF capacity for both resource ledgers. */
scf::PreparedFockDeviceCapacity ks_fitted_provider_capacity(const core::System& orbital,
                                                            const core::System* auxiliary,
                                                            const scf::ScfOptions& options,
                                                            const NativeKsExecutionPlan& plan);
#endif

/** Reserve the counted native CUDA owners before constructing any fleet item.
 * The initial domain is strict all-electron s/p PBE/PBE0 Direct/DF, without
 * preliminary guesses. Individual D4 owners use the same allocator-owned
 * capacity query as preparation, including qualified Direct d-shell contexts.
 * Budget-bearing FP64 owners share this bound only when their selected force
 * consumer is also FP64; mixed derivative scratch retains bounded admission.
 * D3/gCP remain outside this promise. Unsupported configurations
 * and insufficient caps retain the incumbent admission path. This is a numeric
 * and declared-provider bound, not a CUDA-context/opaque-runtime measurement. */
std::unique_ptr<runtime::DeviceCapacityReservation> ks_device_capacity_reservation(
    const std::vector<core::System>& systems, const NativeKsExecutionPlan& execution_plan,
    const scf::ScfOptions& options, const dft::GridSpec& grid, generativeqc_backend backend,
    const std::optional<core::System>& auxiliary);

bool compact_range_df_workload(const core::System& orbital, const core::System* auxiliary,
                               const scf::ScfOptions& options, const NativeKsExecutionPlan& plan,
                               generativeqc_backend backend,
                               const runtime::DeviceCapacityReservation* capacity, bool singleton);

#if GENERATIVEQC_HAS_CUDA
bool compact_range_df_packing_fits(const core::System& orbital, const core::System* auxiliary,
                                   const scf::ScfOptions& options,
                                   const NativeKsExecutionPlan& plan, const dft::GridSpec& grid,
                                   generativeqc_backend backend, int device);
#endif

}  // namespace generativeqc::methods::detail
