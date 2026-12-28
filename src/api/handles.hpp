#ifndef GENERATIVEQC_API_HANDLES_HPP
#define GENERATIVEQC_API_HANDLES_HPP

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "methods/application_precision.hpp"
#include "methods/method.hpp"
#include "scf/types.hpp"

struct generativeqc_calculation;

namespace generativeqc::runtime {
struct DeviceResourceLedger;
class HostResourceLease;
}  // namespace generativeqc::runtime

struct generativeqc_context {
  mutable std::recursive_mutex mutex;
  generativeqc::core::ContextState state;
  // Borrowed by the public error getter: mutate only when recording a failure.
  std::string last_detail;
  generativeqc_calculation* provider_initialization_calculation{};
  bool provider_initialization_failed_candidate{};
};

struct generativeqc_system {
  generativeqc::core::System data;
  /** A source-only fit handle is not an orbital or a generic DF-HF export.
   * Full correlated RI-JK admits it through the bounded source/gradient owner. */
  bool correlation_auxiliary{false};
  /** Values-only KS DF source handle, never an orbital or generic DF-HF export.
   * Second-order consumers must independently authenticate their model/closure. */
  bool ks_auxiliary{false};
  /** Complete CUDA HF/KS fitting values and first nuclear derivatives.
   * The auxiliary-g sink owns six-term expansions; orbital admission is separate. */
  bool scf_auxiliary{false};
  /** F12 CABS/OptRI or MP2Fit/F12Fit/JKFit auxiliary handle admitting shells through i (l<=6).
   * Forbidden as an orbital basis or in non-F12 SCF/KS endpoints (#3602 §1). */
  bool f12_auxiliary{false};
};

namespace generativeqc::api {

inline bool valid_system_roles(const generativeqc_system& orbital,
                               const generativeqc_method_descriptor& descriptor,
                               core::Backend backend) {
  if (orbital.correlation_auxiliary || orbital.ks_auxiliary || orbital.scf_auxiliary ||
      orbital.f12_auxiliary)
    return false;
  const auto* auxiliary = descriptor.density_fitting_auxiliary_basis;
  const auto* corr_aux = methods::detail::correlation_auxiliary_handle(descriptor);
  if (auxiliary && auxiliary->f12_auxiliary) return false;
  // Validate the optional separate correlation auxiliary basis (RIFIT/MP2FIT)
  // before inspecting the primary JKFIT handle.
  if (corr_aux) {
    if (corr_aux->f12_auxiliary || corr_aux->ks_auxiliary || corr_aux->scf_auxiliary) return false;
    if (corr_aux->correlation_auxiliary) {
      const bool full_df_cuda =
          backend == core::kCudaBackend &&
          descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA &&
          (descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T ||
           descriptor.method == GENERATIVEQC_METHOD_MP2);
      if (!full_df_cuda) return false;
    }
  }
  // AUTO follows the prepared context, including typed CUDA-only auxiliary
  // owners. Do not let an AUTO request reuse those owners on the CPU backend.
  const bool cuda_df = backend == core::kCudaBackend &&
                       (descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA ||
                        descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_AUTO);
  const bool full_df_cuda =
      backend == core::kCudaBackend &&
      descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA &&
      (descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T ||
       descriptor.method == GENERATIVEQC_METHOD_MP2);
  if (auxiliary && auxiliary->scf_auxiliary) {
    if (full_df_cuda) return true;
    const auto* capabilities = methods::find_capabilities(descriptor.method);
    return capabilities &&
           (capabilities->family == GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK ||
            (capabilities->family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL &&
             descriptor.ks_options)) &&
           cuda_df;
  }
  if (auxiliary && auxiliary->ks_auxiliary) {
    const auto* capabilities = methods::find_capabilities(descriptor.method);
    return capabilities && capabilities->family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL &&
           descriptor.ks_options && cuda_df;
  }
  if (!auxiliary || !auxiliary->correlation_auxiliary) return true;
  const bool unrestricted_correlated = descriptor.method == GENERATIVEQC_METHOD_UMP2 ||
                                       descriptor.method == GENERATIVEQC_METHOD_UCCSD ||
                                       descriptor.method == GENERATIVEQC_METHOD_UCCSD_T;
  if (unrestricted_correlated)
    return backend == core::kCudaBackend &&
           (cuda_df ||
            descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA ||
            descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA);
  return descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T ||
         (descriptor.method == GENERATIVEQC_METHOD_MP2 &&
          (descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA ||
           descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA));
}

}  // namespace generativeqc::api

struct generativeqc_calculation {
  generativeqc_context* context{};
  bool pending_provider_initialization{};
  generativeqc_property_flags cpu_df_host_properties{};
  /** Release the lease after the plan destroys its retained providers. */
  std::shared_ptr<generativeqc::runtime::HostResourceLease> host_lease;
  /** Survives metadata-handle close; declared first so the plan releases last charges. */
  std::shared_ptr<generativeqc::runtime::DeviceResourceLedger> resource_ledger;
  std::unique_ptr<generativeqc::methods::PreparedCalculation> plan;
  /** How the precision policy resolved for the most recent successful run. */
  generativeqc::scf::PrecisionProvenance precision{};
  /** True only after a run completes and populates \p precision. */
  bool precision_available{false};
  generativeqc::scf::IncrementalDirectJkDiagnostic incremental_direct_jk{};
  /** Versioned detailed record for the same completed run. */
  std::optional<generativeqc::scf::PrecisionWork> precision_work;
  /** Completed-run SCF measures; cleared before a new backend execution. */
  std::optional<generativeqc_scf_diagnostic> scf_diagnostic;
  /** Converged mean-field <S^2>; cleared before execution and absent on nonconvergence. */
  std::optional<double> spin_squared;
  /** Converged periodic Gamma-point GFN2-xTB energy decomposition; cleared before execution. */
  std::optional<generativeqc_gfn2_periodic_energy_diagnostic_v1> gfn2_periodic_energy_diagnostic;
  /** Converged smeared periodic occupation thermodynamics; cleared before execution. */
  std::optional<generativeqc_periodic_occupation_diagnostic_v1> periodic_occupation_diagnostic;
  std::optional<generativeqc::dft::ScfDiagnostic> ks_diagnostic;
  std::optional<generativeqc::scf::initial_guess::PreliminaryDiagnostic> initial_guess;
  /** Same-transaction MP2 companion; absent on legacy/rejected/failed replay. */
  std::optional<generativeqc_correlation_diagnostic> mp2_component_diagnostic;
  /** Completed-run QM/MM external point-charge forces and Mulliken charges. */
  std::vector<double> external_point_forces;
  std::vector<double> mulliken_charges;
  bool qmmm_result_available{false};
};

struct generativeqc_batch {
  generativeqc_context* context{};
  bool cuda_ks_host_budgeted{};
  bool cuda_ks_host_force_admitted{};
  generativeqc_property_flags cpu_direct_host_properties{};
  generativeqc_property_flags cpu_df_host_properties{};
  generativeqc_property_flags cpu_hessian_host_properties{};
  std::size_t cpu_hessian_workspace_bytes{};
  std::shared_ptr<generativeqc::runtime::HostResourceLease> host_lease;
  /** Declared before the scientific plan so providers/buffers release first.
   * Frontend metadata handles may close without detaching retained charges. */
  std::shared_ptr<generativeqc::runtime::DeviceResourceLedger> resource_ledger;
  std::unique_ptr<generativeqc::methods::PreparedBatch> plan;
  generativeqc_batch_flags flags{};
  std::vector<std::uint32_t> atom_counts;
  std::vector<std::uint64_t> last_fock_builds;
  std::vector<std::string> item_failure_details;
  /** Input-ordered completed-run records; invalid/throwing items stay unavailable. */
  std::vector<std::optional<generativeqc::scf::PrecisionProvenance>> precision;
  std::vector<std::optional<generativeqc::scf::IncrementalDirectJkDiagnostic>>
      incremental_direct_jk;
  std::vector<std::optional<generativeqc::scf::PrecisionWork>> precision_work;
  /** Separate from the fixed-stride legacy batch output array. */
  std::vector<std::optional<generativeqc_scf_diagnostic>> scf_diagnostics;
  /** Converged per-item mean-field <S^2>; cleared before each batch replay. */
  std::vector<std::optional<double>> spin_squared;
  /** Converged per-item periodic GFN2-xTB energy decomposition; cleared before each replay. */
  std::vector<std::optional<generativeqc_gfn2_periodic_energy_diagnostic_v1>>
      gfn2_periodic_energy_diagnostics;
  std::vector<std::optional<generativeqc::dft::ScfDiagnostic>> ks_diagnostics;
  std::vector<std::optional<generativeqc::scf::initial_guess::PreliminaryDiagnostic>>
      initial_guesses;
  std::vector<std::optional<generativeqc::methods::DispersionResult>> dispersion;
  std::vector<std::optional<generativeqc::methods::Gfn2SccStateDiagnostic>> gfn2_scc_states;
  /** Completed-run per-item QM/MM external point-charge forces and Mulliken charges. */
  std::vector<std::vector<double>> external_point_forces;
  std::vector<std::vector<double>> mulliken_charges;
  std::vector<std::uint8_t> qmmm_result_available;
};

#endif
