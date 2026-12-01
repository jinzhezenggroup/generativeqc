#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "dft/grid.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "dft/semilocal_family.hpp"
#include "generativeqc/generativeqc.h"
#include "methods/named_ks_catalog.hpp"
#include "scf/types.hpp"

namespace generativeqc::core {
struct System;
}

namespace generativeqc::dft {
struct SemilocalPointProgram;
struct RestrictedSemilocalPointProgram;
}  // namespace generativeqc::dft

namespace generativeqc::methods {
class PreparedBatch;
}

namespace generativeqc::methods::detail {

/** A detached, provider-free replay of the original resolved KS request. */
using KsBatchReplay = std::function<std::unique_ptr<PreparedBatch>()>;
std::size_t ks_batch_replay_bytes(const PreparedBatch& batch) noexcept;
KsBatchReplay stage_ks_batch_replay(const PreparedBatch& batch);

// Internal KS admission result, not a public method/ABI descriptor. Only
// preparation may construct it; prepared owners consume a frozen copy.
struct NativeKsExecutionPlan {
  std::uint32_t spin_channels{1};
  dft::SemilocalFamily semilocal_family{dft::SemilocalFamily::Lda};
  bool compiler_resolved{};
  bool d4_correction{};
  bool nonlocal_correlation{};
  dft::nlc::Vv10Parameters nonlocal_parameters{};
  std::uint64_t nonlocal_maximum_bytes{};
  bool range_exchange{};
  bool cosx_v1{};
  /** Frozen per batch item before its first energy: Direct LR versus matched RI-K. */
  bool density_fitted_range_exchange{};
  /** Physical coefficient from the compiler-resolved full-range contribution. */
  double full_range_exchange{};
  /** Initial optional admission only; never copied into a geometry rebuild. */
  bool automatic_density_fitted_range_exchange{};
  double short_range_exchange{};
  double long_range_exchange{};
  double range_omega{};
  std::uint32_t functional{};
  bool generated_split_hybrid{};
  const dft::SemilocalPointProgram* automatic_program{};
  const dft::RestrictedSemilocalPointProgram* automatic_restricted_program{};
  /** Geometry-only terms do not change the electronic Hamiltonian/token.
   * Their force is applied after the qualified stationary electronic force. */
  named_ks::Dispersion dispersion{};
  std::uint64_t dispersion_maximum_bytes{};
};

bool ks_is_unrestricted(const NativeKsExecutionPlan& plan) noexcept;
/** Narrow host-pool scope for strict FP64 LDA/PBE-RKS with fitted Coulomb only. */
bool cuda_ks_fitted_df_j_host_eligible(const generativeqc_method_descriptor& descriptor,
                                       const NativeKsExecutionPlan& plan,
                                       const scf::ScfOptions& options) noexcept;
/** The unscaled PBE graph with a nonzero LR-minus-SR correction. */
bool ks_is_range_pbe(const NativeKsExecutionPlan& plan, const scf::ScfOptions& options) noexcept;
/** Initial WB97M-V LR transaction; geometry replay freezes the admitted branch. */
enum class KsRangeExchangePolicy : unsigned { Exact = 0, Fitted = 1, Automatic = 2 };
/** Resolve the explicit selector against the model's established SCF default. */
KsRangeExchangePolicy ks_range_exchange_policy(bool fitted_primary,
                                               KsRangeExchangePolicy default_policy);

/** Zero is the native automatic budget, not a zero-sized explicit radial lease. */
std::size_t ks_fitted_radial_budget(std::size_t bytes, bool split, bool long_range);
/** Pageable capacity for the admitted fitted semilocal RKS host-pool owner.
 * Force leases additionally include one-electron derivative staging. */
std::size_t cuda_ks_fitted_df_j_fock_host_capacity(const core::System& orbital,
                                                   const core::System* auxiliary,
                                                   const scf::ScfOptions& options,
                                                   const NativeKsExecutionPlan& plan, bool forces);

std::uint32_t ks_scf_domain_version(const NativeKsExecutionPlan& plan) noexcept;
std::uint32_t ks_xc_functional_code(const NativeKsExecutionPlan& plan) noexcept;
const char* ks_semilocal_family_name(const NativeKsExecutionPlan& plan) noexcept;

scf::ScfOptions dft_options(const generativeqc_method_descriptor& descriptor,
                            generativeqc_backend backend, NativeKsExecutionPlan& plan);
dft::GridSpec ks_grid_options(const generativeqc_method_descriptor& descriptor,
                              scf::ScfOptions& options, const NativeKsExecutionPlan& plan);
/** Pageable envelope for the same provider selected by Direct CUDA preparation. */
std::size_t cuda_ks_direct_energy_fock_host_capacity(const core::System& system,
                                                     const scf::ScfOptions& options,
                                                     const NativeKsExecutionPlan& plan);
void validate_ks_spin_state(const NativeKsExecutionPlan& plan, const core::System& system,
                            generativeqc_backend backend);

}  // namespace generativeqc::methods::detail
