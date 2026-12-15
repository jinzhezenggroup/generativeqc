#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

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
struct CudaStationaryBinding;
}  // namespace generativeqc::dft

namespace generativeqc::methods {
class PreparedBatch;
}

namespace generativeqc::methods::detail {

/** Explicit FP64 controls returned with a native independent auditor owner. */
struct KsAuditControls {
  std::uint32_t role{};
  double energy_tolerance{};
  double density_tolerance{};
  double screening_tolerance{};
};

/** A detached, provider-free recipe shared by candidate replay and auditors. */
struct KsBatchReplay {
  std::function<std::unique_ptr<PreparedBatch>()> prepare;
  std::function<std::unique_ptr<PreparedBatch>(std::size_t, std::uint32_t, std::span<const double>,
                                               KsAuditControls&)>
      prepare_auditor;
  explicit operator bool() const noexcept { return static_cast<bool>(prepare); }
};
std::size_t ks_batch_replay_bytes(const PreparedBatch& batch) noexcept;
KsBatchReplay stage_ks_batch_replay(const PreparedBatch& batch);
/** Query only the narrow, frozen native FP64 audit lane. */
bool ks_batch_audit_eligible(const PreparedBatch& batch, std::size_t index) noexcept;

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
  /** Post-SCF SCS-PT2 correlation for double-hybrid DFT. */
  named_ks::Pt2Correlation pt2_correlation{};
  /** Correlation memory budget (bytes) forwarded to post-SCF PT2 evaluation. */
  std::size_t pt2_budget_bytes{256ULL << 20};
  /** Whether callers opted in to public stationary KS state export. */
  bool allow_public_ks_export{true};
  /** Pins the executable independently of the input Calculator and geometry. */
  std::shared_ptr<const dft::SemilocalPointProgram> user_point{};
  std::shared_ptr<const dft::CudaStationaryBinding> user_stationary{};
};

bool ks_is_unrestricted(const NativeKsExecutionPlan& plan) noexcept;
/** Host-pool scope for strict FP64 fitted LDA/PBE/r2SCAN (DF-J), PBE0/B3LYP
 * (DF-JK), canonical r2SCAN+rVV10, canonical WB97M-V, and range-PBE RKS/UKS
 * (plus explicit restricted Huckel cold guesses). */
bool cuda_ks_fitted_host_eligible(const generativeqc_method_descriptor& descriptor,
                                  const NativeKsExecutionPlan& plan,
                                  const scf::ScfOptions& options) noexcept;
/** Canonical r2SCAN+rVV10 electronic model match without exposing generated headers to API TUs. */
bool cuda_ks_r2scan_rvv10_model_matches(const NativeKsExecutionPlan& plan,
                                        const scf::ScfOptions& options) noexcept;
/** The unscaled PBE graph with a nonzero LR-minus-SR correction. */
bool ks_is_range_pbe(const NativeKsExecutionPlan& plan, const scf::ScfOptions& options) noexcept;
/** Matched electronic recipe, independent of the selected radial providers. */
bool ks_is_wb97x_rks(const NativeKsExecutionPlan& plan) noexcept;
/** True when the execution plan binds a compiler-generated host split-hybrid program. */
bool ks_is_host_split_hybrid(const NativeKsExecutionPlan& plan) noexcept;

/** A response refusal can change the radial operator only at initial preparation. */
enum class Wb97xLrResponseAction { KeepFitted, PrepareExact, RequireFreshPreparation };
constexpr Wb97xLrResponseAction wb97x_lr_response_action(bool initial_geometry,
                                                         bool primary_admitted,
                                                         bool lr_admitted) noexcept {
  if (lr_admitted) return Wb97xLrResponseAction::KeepFitted;
  if (!initial_geometry) return Wb97xLrResponseAction::RequireFreshPreparation;
  return primary_admitted ? Wb97xLrResponseAction::PrepareExact : Wb97xLrResponseAction::KeepFitted;
}
/** Initial WB97M-V LR transaction; geometry replay freezes the admitted branch. */
enum class KsRangeExchangePolicy : unsigned { Exact = 0, Fitted = 1, Automatic = 2 };
/** Resolve the explicit selector against the model's established SCF default. */
KsRangeExchangePolicy ks_range_exchange_policy(bool fitted_primary,
                                               KsRangeExchangePolicy default_policy);

/** Zero is the native automatic budget, not a zero-sized explicit radial lease. */
std::size_t ks_fitted_radial_budget(std::size_t bytes, bool split, bool long_range);
/** Pageable capacity for the admitted fitted CUDA KS host-pool owner.
 * Force leases additionally include one-electron derivative staging; scalar ECP
 * systems include their host ECP workspace. */
std::size_t cuda_ks_fitted_fock_host_capacity(const core::System& orbital,
                                              const core::System* auxiliary,
                                              const scf::ScfOptions& options,
                                              const NativeKsExecutionPlan& plan, bool forces,
                                              std::size_t ecp_host_bytes = 0);
/** Pageable capacity for Direct or fitted radial CUDA KS Fock owners
 * (WB97M-V, range-PBE, and Direct r2SCAN+rVV10), matching the native radial
 * Fock resource query across exact, fitted, and automatic LR policies. */
std::size_t cuda_ks_radial_fock_host_capacity(const core::System& orbital,
                                              const core::System* auxiliary,
                                              const scf::ScfOptions& options,
                                              const NativeKsExecutionPlan& plan,
                                              std::size_t ecp_host_bytes, bool forces);

std::uint32_t ks_scf_domain_version(const NativeKsExecutionPlan& plan) noexcept;
std::uint32_t ks_xc_functional_code(const NativeKsExecutionPlan& plan) noexcept;
const char* ks_semilocal_family_name(const NativeKsExecutionPlan& plan) noexcept;

scf::ScfOptions dft_options(const generativeqc_method_descriptor& descriptor,
                            generativeqc_backend backend, NativeKsExecutionPlan& plan,
                            std::shared_ptr<const dft::SemilocalPointProgram> user_point = {});
dft::GridSpec ks_grid_options(const generativeqc_method_descriptor& descriptor,
                              scf::ScfOptions& options, const NativeKsExecutionPlan& plan);
/** Pageable envelope for the same provider selected by Direct CUDA preparation. */
std::size_t cuda_ks_direct_energy_fock_host_capacity(const core::System& system,
                                                     const scf::ScfOptions& options,
                                                     const NativeKsExecutionPlan& plan,
                                                     std::size_t ecp_host_bytes = 0);
void validate_ks_spin_state(const NativeKsExecutionPlan& plan, const core::System& system,
                            generativeqc_backend backend);

}  // namespace generativeqc::methods::detail
