#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "generated_df_hf_response_contract.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "posthf/raw_source.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_ledger.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/convergence_limits.hpp"
#include "scf/cuda/df_spin_domain.hpp"
#include "scf/cuda/df_uhf_jk_receipt.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "scf/cuda_density_fitting_final_state.hpp"
#include "scf/cuda_density_fitting_integrals.hpp"
#include "scf/cuda_density_fitting_md.hpp"
#include "scf/cuda_df_gradient.hpp"
#include "scf/cuda_fock_provider.hpp"
#include "scf/cuda_one_electron_gradient.hpp"
#include "scf/density_fitting.hpp"
#include "scf/df_exchange_policy.hpp"
#include "scf/df_preparation_budget.hpp"
#include "scf/fock_build.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/fock_provider.hpp"
#include "scf/fock_symmetry.hpp"
#include "scf/initial_guess/density.hpp"
#include "scf/initial_guess/overlap.hpp"
#include "scf/mean_field.hpp"
#include "scf/preliminary_guess.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/cpu_target_eigen.hpp"
#include "scf/solver/diis.hpp"
#include "scf/solver/mean_field_driver.hpp"
#include "scf/solver/proposal_control.hpp"
#include "scf/solver/spin_squared.hpp"
#include "scf/solver/validation_products.hpp"

namespace generativeqc::scf {
namespace host_trace = runtime::host_trace;
namespace {

using initial_guess::prepare_initial_density;
using initial_guess::prepare_initial_uhf_density;
using initial_guess::spin_occupations;
using reference::commutator_residual;
using reference::concatenate;
using reference::density_from_orbitals;
using reference::density_rms;
using reference::EigenResult;
using reference::electronic_energy;
using reference::energy_weighted_density;
using reference::generalized_eigen;
using reference::index;
using reference::Matrix;
using reference::multiply;
using reference::residual_rms;
using reference::split_spin_matrices;
using reference::symmetric_orthogonalizer;
using reference::transpose;
using reference::uhf_electronic_energy;
using solver::Diis;
using solver::run_rhf_host_plan;
using solver::run_uhf_host_plan;
using solver::validate_seed;

/** Restore discarded warm core frames only for #206's causal ablation.
 * Supplied D and all SCF controls stay identical. Normal execution leaves
 * this unset and never requests an orbital frame it will not consume. */
initial_guess::InitialOrbitalRequest df_initial_orbital_request() {
  const char* eager = std::getenv("GENERATIVEQC_DF_EAGER_CORE_GUESS");
  return eager && eager[0] == '1' && eager[1] == '\0'
             ? initial_guess::InitialOrbitalRequest::RequireCoreFrame
             : initial_guess::InitialOrbitalRequest::ColdDensityOnly;
}

/** Assemble immutable DF state from already-evaluated one- and three-center data.
 * CUDA plans factor the raw metric and transform A on their own device stream.
 * They never consume the CPU oracle's transformed tensor, even on their host-
 * orchestrated retry path. Only reference consumers need that extra O(n^2 a^2)
 * preparation and tensor-sized host owner.
 */
DensityFittingScfData assemble_density_fitting_data(integrals::IntegralData one_electron,
                                                    integrals::DensityFittingIntegralData raw,
                                                    double relative_threshold,
                                                    bool build_reference_factors = true) {
  if (!(relative_threshold > 0.0) || !(relative_threshold < 1.0) ||
      !std::isfinite(relative_threshold)) {
    throw std::invalid_argument(
        "DF metric relative threshold must lie strictly between zero and one");
  }
  DensityFittingScfData data;
  data.one_electron = std::move(one_electron);
  data.raw = std::move(raw);
  data.metric_relative_threshold = relative_threshold;
  if (data.raw.nbf != data.one_electron.nbf) {
    throw std::runtime_error("DF orbital and one-electron AO dimensions are inconsistent");
  }
  if (build_reference_factors) {
    const DensityFittingMetricFactor factor =
        factor_density_fitting_metric(data.raw.metric, data.raw.naux, relative_threshold);
    data.three_center =
        orthonormalize_density_fitting_three_center(data.raw.three_center, data.raw.nbf, factor);
  } else {
    data.three_center.nbf = data.raw.nbf;
    data.three_center.naux = data.raw.naux;
  }
  return data;
}

/**
 * Release uploaded/transient host tensors without retiring a bound raw
 * response owner. Source-backed metadata has no host raw tensor; an automatic
 * materialized resident plan must keep its already-admitted raw values until
 * its force/replay lifetime ends. Dimensions and compact metric remain live.
 */
[[maybe_unused]] void discard_density_fitting_tensor_storage(DensityFittingScfData& data) {
  // A positive automatic budget can select a materialized resident owner.
  // Its force provider still borrows this original raw tensor (including for
  // partial response panels); only source-backed metadata can regenerate it.
  // Keep the exact allocation/identity while the bound response is live.
  if (!data.df_gradient_orbital || !data.df_gradient_auxiliary)
    std::vector<double>().swap(data.raw.three_center);
  std::vector<double>().swap(data.raw.three_center_derivative);
  std::vector<double>().swap(data.raw.metric_derivative);
  std::vector<double>().swap(data.three_center.values);
  std::vector<double>().swap(data.three_center.auxiliary_major_values);
}

/** Build a budgeted record without materializing transformed DF tensors. */
[[maybe_unused]] DensityFittingScfData assemble_density_fitting_metadata(
    integrals::IntegralData one_electron, integrals::DensityFittingIntegralData raw,
    double relative_threshold) {
  DensityFittingScfData data;
  data.one_electron = std::move(one_electron);
  data.metric_relative_threshold = relative_threshold;
  data.raw.nbf = raw.nbf;
  data.raw.naux = raw.naux;
  data.raw.ncoord = raw.ncoord;
  data.three_center.nbf = raw.nbf;
  data.three_center.naux = raw.naux;
  return data;
}

/** Bind the estimate to actual basis owners and the selected derivative provider. */
[[maybe_unused]] DfPreparationStorage df_preparation_storage_for_system(
    const core::System& orbital, const core::System& auxiliary, bool derivatives) {
#if GENERATIVEQC_HAS_CUDA
  const auto primitives = [](const core::System& system) {
    std::size_t count = 0;
    for (const auto& shell : system.shells) count += shell.primitives.size();
    return count;
  };
  return df_preparation_storage({molecule::cartesian_ao_count(orbital), molecule::ao_count(orbital),
                                 orbital.atoms.size(), orbital.shells.size(), primitives(orbital),
                                 auxiliary.shells.size(), primitives(auxiliary), derivatives,
                                 true});
#else
  (void)orbital;
  (void)auxiliary;
  (void)derivatives;
  return {};
#endif
}

DfResourceEnvelope df_resource_envelope(int device_id) noexcept {
#if GENERATIVEQC_HAS_CUDA
  if (device_id >= 0) {
    const auto info = cuda_density_fitting_memory_info(device_id);
    return {info.free_bytes, info.total_bytes, info.available};
  }
#else
  (void)device_id;
#endif
  return {};
}

DfBudgetWorkload df_budget_workload(const core::System& orbital, const core::System& auxiliary,
                                    std::size_t batch, unsigned diis_history, bool forces) {
  return {molecule::ao_count(orbital),
          molecule::ao_count(auxiliary),
          orbital.atoms.size(),
          std::max<std::size_t>(1, batch),
          diis_history,
          forces};
}

std::size_t df_response_budget_override_bytes() {
  const char* control = std::getenv("GENERATIVEQC_DF_RESPONSE_BUDGET_BYTES");
  if (!control || !*control) return 0U;
  const std::string_view text(control);
  std::size_t bytes{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), bytes);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !bytes)
    throw std::invalid_argument("DF response budget override must be a positive byte count");
  return bytes;
}

DfResolvedBudget resolve_df_budget_for_workload(DfBudgetWorkload workload, int device_id,
                                                std::size_t requested) {
  auto result = resolve_df_budget(workload, df_resource_envelope(device_id), requested);
  const char* control = std::getenv("GENERATIVEQC_DF_RESPONSE_BUDGET_BYTES");
  if (control && *control) {
    if (requested)
      throw std::invalid_argument("DF response budget override requires a zero public DF budget");
    if (!workload.forces)
      throw std::invalid_argument("DF response budget override requires force response");
    const auto bytes = df_response_budget_override_bytes();
    result.response_override_bytes = bytes;
    if (result.total_bytes < 2U) {
      result.feasible = false;
    } else {
      result.response_bytes = std::min(bytes, result.total_bytes - 1U);
      result.value_bytes = result.total_bytes - result.response_bytes;
    }
  }
  if (!result.feasible || !result.value_bytes || (workload.forces && !result.response_bytes))
    throw std::bad_alloc();
  return result;
}

DfResolvedBudget resolve_df_budget_for_system(const core::System& orbital,
                                              const core::System& auxiliary, int device_id,
                                              std::size_t requested, bool forces,
                                              std::size_t batch = 1U, unsigned diis_history = 0U) {
  return resolve_df_budget_for_workload(
      df_budget_workload(orbital, auxiliary, batch, diis_history, forces), device_id, requested);
}

void trace_df_resolved_budget(const DfResolvedBudget& budget) {
  runtime::df_progress::Scope trace("df_resource_policy", "host");
  runtime::df_progress::number("resource_policy_version", DfResolvedBudget::policy_version);
  runtime::df_progress::number("resolved_total_budget_bytes", budget.total_bytes);
  runtime::df_progress::number("resolved_value_budget_bytes", budget.value_bytes);
  runtime::df_progress::number("resolved_response_budget_bytes", budget.response_bytes);
  runtime::df_progress::number("resource_reserved_headroom_bytes", budget.reserved_headroom_bytes);
  runtime::df_progress::number("resource_observed_free_bytes", budget.observed_free_bytes);
  runtime::df_progress::number("resource_observed_total_bytes", budget.observed_total_bytes);
  runtime::df_progress::number("resource_probe_live", budget.live_resource ? 1U : 0U);
  trace.finish("observed");
}

/** Bind a per-geometry fused response only when AO derivative tensors were omitted. */
void bind_generated_one_electron(DensityFittingScfData& data, const core::System& system,
                                 int device_id) {
#if GENERATIVEQC_HAS_CUDA
  if (device_id >= 0 && data.one_electron.overlap_derivative.empty()) {
    data.one_electron_gradient_system = system;
    data.one_electron_gradient_device = device_id;
    data.one_electron_gradient_mapping = cuda_policy::one_electron_derivative_mapping_requested();
    data.one_electron_gradient_budget = data.resolved_budget.response_bytes;
  }
#else
  (void)data;
  (void)system;
  (void)device_id;
#endif
}

void bind_generated_df(DensityFittingScfData& data, const core::System& orbital,
                       const core::System& auxiliary, int device) {
  if (!data.raw.metric_derivative.empty() || !data.raw.three_center_derivative.empty()) return;
  data.df_gradient_orbital = orbital;
  data.df_gradient_auxiliary = auxiliary;
#if GENERATIVEQC_HAS_CUDA
  if (device >= 0) {
    data.df_gradient_mapping = cuda_policy::df_derivative_mapping_requested();
    data.df_gradient_budget = data.resolved_budget.response_bytes;
  }
#else
  (void)device;
#endif
}
/** Energy-only and CPU caches have no bound CUDA response to invalidate. */
[[maybe_unused]] bool df_response_policy_matches(const DensityFittingScfData& data,
                                                 std::size_t budget, double relative_threshold,
                                                 bool needs_cuda_response) {
#if GENERATIVEQC_HAS_CUDA
  std::size_t response_override = 0U;
  try {
    response_override = df_response_budget_override_bytes();
  } catch (const std::invalid_argument&) {
    // Force a fresh preparation so the normal resolver reports the invalid
    // diagnostic control instead of silently reusing an older owner.
    return false;
  }
  const bool generated = needs_cuda_response;
  return data.metric_relative_threshold == relative_threshold &&
         data.resolved_budget.requested_bytes == budget &&
         data.resolved_budget.response_override_bytes == response_override &&
         data.df_gradient_orbital.has_value() == generated &&
         (!generated ||
          (data.df_gradient_mapping == cuda_policy::df_derivative_mapping_requested() &&
           data.df_gradient_budget == data.resolved_budget.response_bytes &&
           data.resolved_budget.response_bytes != 0U));
#else
  (void)data;
  (void)budget;
  (void)relative_threshold;
  (void)needs_cuda_response;
  return true;
#endif
}

/** Cached DF response state must follow policy and resolved-owner changes on replay. */
[[maybe_unused]] bool one_electron_response_policy_matches(const DensityFittingScfData& data,
                                                           std::size_t requested_budget,
                                                           bool needs_cuda_response) {
#if GENERATIVEQC_HAS_CUDA
  const bool generated = needs_cuda_response;
  return data.resolved_budget.requested_bytes == requested_budget &&
         data.one_electron_gradient_system.has_value() == generated &&
         (!generated || (data.one_electron_gradient_mapping ==
                             cuda_policy::one_electron_derivative_mapping_requested() &&
                         data.one_electron_gradient_budget == data.resolved_budget.response_bytes &&
                         data.resolved_budget.response_bytes != 0U));
#else
  (void)data;
  (void)requested_budget;
  (void)needs_cuda_response;
  return true;
#endif
}

[[maybe_unused]] DensityFittingScfData prepare_density_fitting_data(
    const core::System& system, const core::System& auxiliary_system, double relative_threshold,
    int cuda_device_id = -1, std::size_t output_budget_bytes = 0U, bool include_derivatives = true,
    unsigned diis_history = 0U) {
  // A non-negative device selects the CUDA Cartesian evaluator for the raw
  // metric/three-center tensors.  The default keeps CPU-reference callers
  // entirely on the existing oracle path.
  if (!(relative_threshold > 0.0) || !(relative_threshold < 1.0) ||
      !std::isfinite(relative_threshold)) {
    throw std::invalid_argument(
        "DF metric relative threshold must lie strictly between zero and one");
  }
  DensityFittingScfData data;
  data.resolved_budget =
      resolve_df_budget_for_system(system, auxiliary_system, cuda_device_id, output_budget_bytes,
                                   include_derivatives, 1U, diis_history);
  trace_df_resolved_budget(data.resolved_budget);
#if !GENERATIVEQC_HAS_CUDA
  (void)output_budget_bytes;
#endif
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0) {
    if (df_preparation_storage_for_system(system, auxiliary_system, include_derivatives)
            .peak_bytes > data.resolved_budget.total_bytes)
      throw std::bad_alloc();
    integrals::IntegralData cartesian_one_electron;
    std::string one_electron_detail;
    const generativeqc_status one_electron_status =
        build_cuda_one_electron_integrals(cuda_device_id, system, cartesian_one_electron,
                                          one_electron_detail, false, include_derivatives);
    if (one_electron_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
    if (one_electron_status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(one_electron_detail.empty()
                                   ? "CUDA one-electron integral generation failed"
                                   : one_electron_detail);
    }
    data.one_electron = integrals::transform_integrals(cartesian_one_electron, system);

    // A resolved CUDA value allowance uses the source-backed plan, which
    // regenerates all DF values and derivatives from compact device metadata.
    // Do not build complete raw metric/three-center tensors just to discard
    // them before plan creation; retaining only dimensions and one-electron
    // response data keeps setup peak bounded by the resolved resource envelope.
    const auto storage_request = requested_df_pair_storage_request();
    const auto requested_storage = requested_df_pair_storage();
    if (data.resolved_budget.value_bytes != 0U || df_packed_pairs(requested_storage)) {
      integrals::DensityFittingIntegralData metadata;
      metadata.nbf = molecule::ao_count(system);
      metadata.naux = molecule::ao_count(auxiliary_system);
      metadata.ncoord = include_derivatives ? system.atoms.size() * 3U : 0U;
      const auto resolved_budget = data.resolved_budget;
      data = assemble_density_fitting_metadata(std::move(data.one_electron), std::move(metadata),
                                               relative_threshold);
      data.resolved_budget = resolved_budget;
      data.value_storage_request = storage_request;
      data.value_storage = requested_storage;
      if (include_derivatives) {
        bind_generated_one_electron(data, system, cuda_device_id);
        bind_generated_df(data, system, auxiliary_system, cuda_device_id);
      }
      return data;
    }

    integrals::DensityFittingIntegralData cartesian;
    std::string detail;
    const generativeqc_status status = build_cuda_density_fitting_integrals(
        cuda_device_id, system, auxiliary_system, cartesian, detail, false);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(detail.empty() ? "CUDA density-fitting integral generation failed"
                                              : detail);
    }
    // Device recurrence operates on normalized Cartesian source AOs.  Apply
    // the same independently tested public spherical transform used by the
    // host oracle after the device values and derivatives are downloaded.
    data.raw = integrals::transform_density_fitting_integrals(cartesian, system, auxiliary_system);
  } else {
    data.one_electron = integrals::build_integrals(system, include_derivatives, false);
    const bool materialize_df_derivatives =
        include_derivatives && cpu_materialized_df_derivatives_requested();
    data.raw = integrals::build_density_fitting_integrals(system, auxiliary_system,
                                                          materialize_df_derivatives);
    if (include_derivatives && !materialize_df_derivatives)
      data.raw.ncoord = system.atoms.size() * 3U;
  }
#else
  (void)cuda_device_id;
  data.one_electron = integrals::build_integrals(system, include_derivatives, false);
  const bool materialize_df_derivatives =
      include_derivatives && cpu_materialized_df_derivatives_requested();
  data.raw = integrals::build_density_fitting_integrals(system, auxiliary_system,
                                                        materialize_df_derivatives);
  if (include_derivatives && !materialize_df_derivatives)
    data.raw.ncoord = system.atoms.size() * 3U;
#endif
  const auto resolved_budget = data.resolved_budget;
  data = assemble_density_fitting_data(std::move(data.one_electron), std::move(data.raw),
                                       relative_threshold,
                                       cuda_device_id < 0 || !GENERATIVEQC_HAS_CUDA);
  data.resolved_budget = resolved_budget;
  if (include_derivatives) {
    bind_generated_one_electron(data, system, cuda_device_id);
    bind_generated_df(data, system, auxiliary_system, cuda_device_id);
  }
  return data;
}

Matrix build_density_fitting_rhf_fock(const Matrix& hcore,
                                      const DensityFittingThreeCenter& three_center,
                                      const Matrix& density) {
  const DensityFittingRhfJk jk = build_density_fitting_rhf_jk(three_center, density);
  Matrix fock = hcore;
  for (std::size_t element = 0; element < fock.size(); ++element) {
    fock[element] += jk.coulomb[element] - 0.5 * jk.exchange[element];
  }
  return fock;
}

std::pair<Matrix, Matrix> build_density_fitting_uhf_focks(
    const Matrix& hcore, const DensityFittingThreeCenter& three_center, const Matrix& alpha_density,
    const Matrix& beta_density) {
  const DensityFittingUhfJk jk =
      build_density_fitting_uhf_jk(three_center, alpha_density, beta_density);
  Matrix alpha_fock = hcore;
  Matrix beta_fock = hcore;
  for (std::size_t element = 0; element < hcore.size(); ++element) {
    alpha_fock[element] += jk.coulomb[element] - jk.alpha_exchange[element];
    beta_fock[element] += jk.coulomb[element] - jk.beta_exchange[element];
  }
  return {std::move(alpha_fock), std::move(beta_fock)};
}

/** Adapt stationary RHF/UHF weights to the shared external-weight derivative.
 * D and energy-weighted D already contain their proper occupation factors.
 * UHF sums both spin channels; no additional factor of two belongs here.
 */
Matrix generated_one_electron_hf_gradient(const DensityFittingScfData& data, const Matrix& density,
                                          const Matrix& weighted,
                                          const Matrix* beta_density = nullptr,
                                          const Matrix* beta_weighted = nullptr) {
  Matrix gradient;
#if GENERATIVEQC_HAS_CUDA
  if (!data.one_electron_gradient_system) return gradient;
  Matrix total_density, total_weighted;
  std::span<const double> d = density, w = weighted;
  if (beta_density) {
    total_density = density;
    total_weighted = weighted;
    for (std::size_t i = 0; i < density.size(); ++i) {
      total_density[i] += (*beta_density)[i];
      total_weighted[i] += (*beta_weighted)[i];
    }
    d = total_density;
    w = total_weighted;
  }
  std::string detail;
  const auto status = execute_cuda_one_electron_gradient(
      data.one_electron_gradient_device, *data.one_electron_gradient_system, w, d, d,
      data.one_electron_gradient_mapping, data.one_electron_gradient_budget, gradient, detail,
      nullptr, -1.0);
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status != GENERATIVEQC_STATUS_SUCCESS) throw generativeqc::Error(status, detail);
#else
  (void)data;
  (void)density;
  (void)weighted;
  (void)beta_density;
  (void)beta_weighted;
#endif
  return gradient;
}

/** Form DF weights and contract before entering any legacy fallback guard. */
Matrix generated_df_hf_gradient(const DensityFittingScfData& data, CudaDensityFittingJkPlan* plan,
                                std::size_t system, const Matrix& density,
                                const Matrix* beta = nullptr,
                                const CudaDfFinalStateToken* final_state = nullptr,
                                const std::array<double, 3>* application_budget = nullptr,
                                DfGradientResources* resources = nullptr) {
  Matrix gradient;
  if (!data.df_gradient_orbital) return gradient;
  if (!data.df_gradient_auxiliary)
    throw std::runtime_error("generated DF response has no matching geometry");
  if (!plan) {
    if (beta) {
      return build_density_fitting_uhf_weighted_gradient(
                 *data.df_gradient_orbital, *data.df_gradient_auxiliary, data.raw, density, *beta,
                 data.metric_relative_threshold, {1.0, -1.0}, 0.0, &data.three_center)
          .derivative;
    }
    return build_density_fitting_rhf_weighted_gradient(
               *data.df_gradient_orbital, *data.df_gradient_auxiliary, data.raw, density,
               data.metric_relative_threshold, {}, 0.0, &data.three_center)
        .derivative;
  }
#if GENERATIVEQC_HAS_CUDA
  const auto spin_staging_bytes = beta ? density.size() * sizeof(double) : 0U;
  if (spin_staging_bytes >= data.df_gradient_budget) throw std::bad_alloc();
  Matrix total;
  std::vector<DensityFittingDensityResponse> terms;
  if (beta) {
    total.resize(density.size());
    for (std::size_t i = 0; i < density.size(); ++i) total[i] = density[i] + (*beta)[i];
    terms = {{total, 1.0, 0.0}, {density, 0.0, 0.5}, {*beta, 0.0, 0.5}};
  } else {
    terms = {
        {density, generated::df_rhf_coulomb_coefficient, generated::df_rhf_exchange_coefficient}};
  }
  std::string detail;
  const CudaDfGradientPrecisionRequest precision{
      application_budget ? *application_budget : std::array<double, 3>{}, final_state, density};
  const auto status = execute_cuda_density_fitting_generated_force_response(
      plan, system, *data.df_gradient_orbital, *data.df_gradient_auxiliary, data.raw.three_center,
      data.raw.metric, terms, data.df_gradient_mapping,
      data.df_gradient_budget - spin_staging_bytes, 0, gradient, detail, resources, final_state,
      nullptr, nullptr, application_budget ? &precision : nullptr);
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status != GENERATIVEQC_STATUS_SUCCESS)
    throw generativeqc::Error(status, detail.empty() ? "generated DF response failed" : detail);
  if (gradient.size() != data.raw.ncoord)
    throw std::runtime_error("generated DF response has invalid coordinate dimensions");
#else
  (void)system;
  (void)final_state;
  (void)application_budget;
  (void)resources;
  throw std::runtime_error("CUDA DF response requested in a CPU-only build");
#endif
  return gradient;
}
/** Translate the checked ordinary adapter into the synchronous setup/final
 * operation. Provider errors propagate; none requests a reference retry. */
EigenResult device_df_eigen(const Matrix& matrix, const Matrix* overlap,
                            const Matrix* orthogonalizer, CudaDensityFittingJkPlan* plan,
                            std::size_t system_index) {
  EigenResult result;
  CudaDfEigenDiagnostic diagnostic;
  std::string detail;
  const auto status =
      solve_cuda_density_fitting_eigen(plan, matrix, overlap, orthogonalizer, result.values,
                                       result.vectors, diagnostic, detail, system_index);
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status != GENERATIVEQC_STATUS_SUCCESS)
    throw generativeqc::Error(status, detail.empty() ? "CUDA DF eigensolve failed" : detail);
  return result;
}

/** Select setup substitution independently of final-provider/work-elimination
 * ablations. This borrowed callback is used only for an unavoidable solve. */
[[maybe_unused]] initial_guess::EigenOperation df_setup_eigen(CudaDensityFittingJkPlan* plan,
                                                              std::size_t system_index = 0) {
  const char* reference = std::getenv("GENERATIVEQC_DF_REFERENCE_SETUP_EIGEN");
  if (!plan || (reference && reference[0] == '1' && reference[1] == '\0')) return {};
  return [plan, system_index](const Matrix& matrix, const Matrix* overlap, const Matrix* x,
                              std::size_t) {
    return device_df_eigen(matrix, overlap, x, plan, system_index);
  };
}

/** Native atomic preparation borrows the already prepared DF target's overlap
 * and eigen owner. Only the seed uses atomic exact RHF: no auxiliary basis,
 * metric threshold, target approximation or derivative policy is replaced. */
[[maybe_unused]] std::optional<Matrix> prepare_df_huckel_density(
    const core::System& system, const DensityFittingScfData& data, const ScfOptions& options,
    const Matrix* caller_density, initial_guess::PreliminaryDiagnostic& diagnostic,
    const initial_guess::EigenOperation& eigen, std::size_t retained_bytes) {
  if (!options.preliminary_guess) return std::nullopt;
  const auto strategy = options.resolved_fock_build.value_or(resolve_fock_build(
      make_hf_fock_spec(FockSpin::Restricted, FockApproximation::DensityFitted), FockBackend::Cuda,
      options.screening_tolerance, options.density_fitting_relative_threshold));
  initial_guess::validate_preliminary_target(system, strategy, options);
  diagnostic.requested_kind = static_cast<std::uint32_t>(options.preliminary_guess->kind);
  diagnostic.target_attempts = 1;
  if (caller_density) {
    diagnostic.outcome = initial_guess::PreliminaryOutcome::ExplicitDensity;
    return std::nullopt;
  }
  const auto started = std::chrono::steady_clock::now();
  std::optional<Matrix> candidate;
  try {
    runtime::CpuRetainedCapacity retained(retained_bytes);
    // Large CUDA DF seeds otherwise spend their cold-only metric/occupation
    // admission in scalar cubic products. Borrow the existing locally threaded
    // FP64 provider; small targets and unavailable providers retain the scalar
    // path. Explicit selector 0 still supplies the same-source causal baseline.
    const solver::ValidationProducts products({}, data.one_electron.nbf >= 512);
    candidate = initial_guess::prepare_huckel_initial_density(
        system, data.one_electron, *options.preliminary_guess, diagnostic, eigen, products);
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const generativeqc::Error& error) {
    if (error.status() != GENERATIVEQC_STATUS_NUMERICAL_FAILURE) throw;
    diagnostic.outcome = initial_guess::PreliminaryOutcome::PreparationFailed;
    diagnostic.work_counters_complete = false;
  } catch (const std::exception&) {
    diagnostic.outcome = initial_guess::PreliminaryOutcome::PreparationFailed;
    diagnostic.work_counters_complete = false;
  }
  diagnostic.preparation_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return candidate;
}

/** Retained host tensors coexist with serialized atomic work. GPU arenas are
 * already charged by their target owner and are never duplicated for a seed. */
[[maybe_unused]] std::size_t df_seed_retained_capacity(const DensityFittingScfData& data) {
  const auto& one = data.one_electron;
  return runtime::vector_capacities(
      one.overlap, one.hcore, one.eri, one.overlap_derivative, one.hcore_derivative,
      one.eri_derivative, one.nuclear_repulsion_derivative, data.raw.metric, data.raw.three_center,
      data.raw.metric_derivative, data.raw.three_center_derivative, data.three_center.values,
      data.three_center.auxiliary_major_values);
}

/** The host DIIS retry changes SCF orchestration, not the eigen provider.
 * Reuse the prepared ordinary device operation when the compact loop needs
 * DIIS; a large supported matrix must not return to the reference Jacobi loop.
 * The explicit diagnostic control preserves an independent causal comparison. */
[[maybe_unused]] EigenResult iteration_df_eigen(const Matrix& fock, const Matrix& overlap,
                                                const Matrix& orthogonalizer, std::size_t n,
                                                CudaDensityFittingJkPlan* plan,
                                                std::size_t system_index = 0) {
  const char* reference = std::getenv("GENERATIVEQC_DF_REFERENCE_ITERATION_EIGEN");
  if (!plan || (reference && reference[0] == '1' && reference[1] == '\0'))
    return generalized_eigen(fock, orthogonalizer, n);
  return device_df_eigen(fock, &overlap, &orthogonalizer, plan, system_index);
}

/** Keep CPU/reference execution explicit. CUDA finalization uses the plan's
 * ordinary device provider; a rejection never silently re-enters Jacobi. The
 * diagnostic control restores the independent oracle for causal comparison. */
[[maybe_unused]] EigenResult final_df_eigen(const Matrix& fock, const Matrix& overlap,
                                            const Matrix& orthogonalizer, std::size_t n,
                                            CudaDensityFittingJkPlan* plan,
                                            std::size_t system_index) {
  const char* reference = std::getenv("GENERATIVEQC_DF_REFERENCE_FINAL_EIGEN");
  if (!plan || (reference && reference[0] == '1' && reference[1] == '\0'))
    return generalized_eigen(fock, orthogonalizer, n);
  return device_df_eigen(fock, &overlap, &orthogonalizer, plan, system_index);
}

/** Select one physical DF state for all CUDA output consumers. The detached
 * candidate is a witness from the successful compact solve, never an oracle
 * for another density. Recovery receives a disjoint determinant generation;
 * it cannot invalidate another source's candidate in a shared bucket. */
[[maybe_unused]] solver::VerifiedFinalState select_cuda_df_final_state(
    const DensityFittingScfData& data, const Matrix& orthogonalizer, std::vector<Matrix> density,
    const std::vector<std::size_t>& occupied, const ScfOptions& options, ScfResult& result,
    CudaDensityFittingJkPlan* plan, std::size_t system, bool device_candidate,
    const solver::PhysicalFockOperation& physical, bool qualified_standard_owner = false) {
  result.converged = false;
  const auto n = data.one_electron.nbf;
  const auto enabled = [](const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
  };
  // Explicit reference selection is for independent diagnostics/causal runs.
  // A device failure never selects it implicitly.
  const bool reference_validation = enabled("GENERATIVEQC_DF_REFERENCE_FINAL_VALIDATION");
  const auto operations = reference_validation
                              ? solver::FinalStateOperations{}
                              : cuda_density_fitting_final_state_operations(plan, &orthogonalizer);
  CudaDfFinalStateSnapshot snapshot;
  solver::FinalStateIdentity identity;
  if (device_candidate) {
    host_trace::Region final_read("final_state_read", n);
    CudaDfFinalStateToken token;
    std::string detail;
    auto status = cuda_density_fitting_final_state_token(plan, system, token, detail);
    if (status == GENERATIVEQC_STATUS_SUCCESS && reference_validation)
      status = read_cuda_density_fitting_final_state(plan, token, snapshot, detail);
    if (status == GENERATIVEQC_STATUS_SUCCESS && !reference_validation) {
      snapshot.candidate = {token.identity, token.identity.factor.density_generation - 1, true, {}};
      snapshot.candidate.spins.resize(density.size());
    }
    if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
    if (status != GENERATIVEQC_STATUS_SUCCESS) throw generativeqc::Error(status, detail);
    if ((reference_validation && snapshot.density != density) ||
        token.identity.occupied != occupied ||
        token.identity.model.metric_relative_threshold !=
            options.density_fitting_relative_threshold)
      throw std::runtime_error(
          "CUDA DF final snapshot differs from the requested density, occupations or model");
    identity = token.identity;
  } else {
    const auto generation =
        static_cast<std::uint64_t>(options.max_iterations) + result.iterations + 1;
    identity.factor = cuda_density_fitting_factor_identity(plan, system, generation, generation);
    identity.solve_epoch = cuda_density_fitting_solve_epoch(plan);
    identity.model = resolve_fock_build(
        make_hf_fock_spec(density.size() == 1 ? FockSpin::Restricted : FockSpin::Unrestricted,
                          FockApproximation::DensityFitted),
        FockBackend::Cuda, 1e-12, options.density_fitting_relative_threshold);
    identity.occupied = occupied;
  }
  const initial_guess::EigenOperation eigen = [&](const auto& f, const auto*, const auto*, auto) {
    return final_df_eigen(f, data.one_electron.overlap, orthogonalizer, n, plan, system);
  };
  // Both diagnostic controls perform actual correction. The reference option
  // changes the provider; it must never be satisfied by reusing the candidate.
  const bool force = enabled("GENERATIVEQC_DF_FORCE_FINAL_REBUILD") ||
                     enabled("GENERATIVEQC_DF_REFERENCE_FINAL_EIGEN");
  const solver::PhysicalFockOperation device_physical = [&](const auto& current, const auto& d) {
    return evaluate_cuda_density_fitting_final_fock(plan, current, d, data.one_electron.hcore);
  };
  solver::FinalStateLimits limits{
      options.density_tolerance, options.energy_tolerance, 16, options.export_physical_reference,
      device_candidate && !reference_validation && !options.export_physical_reference &&
          identity.model.spec.spin == FockSpin::Unrestricted};
  // A converged RHF frame can differ from the current canonical gauge while
  // spanning the same occupied space. Authenticate that retained determinant
  // with F[D], reconstruction, trace/idempotency and the fresh physical
  // projector before authorizing W and the matching occupied-response lease.
  // Detached/reference and corrected states retain canonical finalization.
  limits.allow_projector_checked_reuse = device_candidate && !reference_validation &&
                                         !options.export_physical_reference &&
                                         identity.model.spec.spin == FockSpin::Restricted;
  if (!options.export_physical_reference && qualified_standard_owner &&
      identity.model.spec.spin == FockSpin::Restricted &&
      standard_scf_convergence_requested(options.energy_tolerance, options.density_tolerance))
    limits.stationarity_tolerance =
        scf_stationarity_tolerance(options.energy_tolerance, options.density_tolerance, 1e-8);
  auto selected = solver::select_final_state(
      identity, data.one_electron.overlap, data.one_electron.hcore, orthogonalizer,
      data.one_electron.nuclear_repulsion, std::move(density),
      device_candidate ? &snapshot.candidate : nullptr,
      reference_validation ? physical : device_physical, eigen, limits, options.compute_forces,
      force, reference_validation ? nullptr : &operations);
  // The host/reference callback increments this counter itself. The resident
  // device callback intentionally exports no matrices, but still evaluates a
  // physical Fock on every selector attempt, including rejected candidates.
  // Include that work in the public endpoint census exactly once.
  if (!reference_validation) result.fock_builds += selected.fock_evaluations;
  if (selected.status == solver::FinalStateStatus::OutOfMemory) throw std::bad_alloc();
  if (!selected.state && selected.provider_exception)
    std::rethrow_exception(selected.provider_exception);
  if (!selected.state) throw std::runtime_error(selected.detail);
  if (options.export_physical_reference && selected.state->fock[0].empty()) {
    selected.state->fock =
        operations.materialize_fock({selected.state->identity, true, selected.state->fock});
  }
  if (options.export_physical_reference && selected.state->orbitals[0].vectors.empty()) {
    // C/epsilon are public reference outputs only on request. The accepted
    // identity must still match the retained owner before their download.
    std::string detail;
    const auto status = read_cuda_density_fitting_final_state(
        plan, CudaDfFinalStateToken{1, selected.state->identity}, snapshot, detail, false);
    if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
    if (status != GENERATIVEQC_STATUS_SUCCESS) throw generativeqc::Error(status, detail);
    selected.state->orbitals = std::move(snapshot.candidate.spins);
  }
  runtime::df_progress::number("final_fock_evaluations", selected.fock_evaluations);
  runtime::df_progress::number("final_eigen_solves", selected.eigen_solves);
  runtime::df_progress::number("final_density_updates", selected.density_updates);
  runtime::df_progress::number("final_candidate_rejections", selected.candidate_rejections);
  runtime::df_progress::number("final_fixed_point_checks", selected.fixed_point_checks);
  runtime::df_progress::number("final_fixed_point_eigen_solves", selected.fixed_point_eigen_solves);
  runtime::df_progress::number("final_fixed_point_rejections", selected.fixed_point_rejections);
  host_trace::Region accepted(selected.reused ? "final_state_reuse" : "final_state_corrected", n);
  // The intrusive journal retains the actual physical gate at the returned
  // determinant; ordinary endpoint timing adds neither formatting nor I/O.
  const char* journal = std::getenv("GENERATIVEQC_DF_PROGRESS_TRACE");
  if (journal && *journal) {
    const auto record = [](const char* name, double value) {
      char text[64];
      std::snprintf(text, sizeof(text), "%.17g", value);
      runtime::df_progress::label(name, text);
    };
    record("final_maximum_commutator", selected.state->diagnostic.maximum_commutator);
    record("final_density_rms", selected.state->diagnostic.density_rms);
    record("final_maximum_fixed_point_density_error",
           selected.state->diagnostic.maximum_fixed_point_density_error);
    record("final_fixed_point_density_rms", selected.state->diagnostic.fixed_point_density_rms);
    record("final_maximum_idempotency_error", selected.state->diagnostic.maximum_idempotency_error);
    runtime::df_progress::number("final_density_generation",
                                 selected.state->identity.factor.density_generation);
    runtime::df_progress::number("final_solve_epoch", selected.state->identity.solve_epoch);
  }
  return std::move(*selected.state);
}

[[maybe_unused]] void finalize_density_fitting_rhf(
    const DensityFittingScfData& data, const Matrix& orthogonalizer, std::size_t occupied,
    Matrix& density, const ScfOptions& options, ScfResult& result,
    CudaDensityFittingJkPlan* cuda_plan = nullptr, std::size_t cuda_system = 0,
    bool device_candidate = false, bool qualified_standard_owner = false) {
  host_trace::Region final_trace("finalization");
#if !GENERATIVEQC_HAS_CUDA
  (void)cuda_plan;
#endif
  const std::size_t n = data.one_electron.nbf;
  CudaDfFinalStateToken response_token;
  Matrix final_fock, weighted;
  solver::FinalStateDiagnostic final_diagnostic;
  EigenResult orbitals;
  const auto execute_item_rhf_jk =
      [&](const Matrix& item_density, std::vector<double>& item_coulomb,
          std::vector<double>& item_exchange, std::string& item_detail) -> generativeqc_status {
    const std::size_t batch =
        cuda_plan == nullptr ? 0U : cuda_density_fitting_jk_plan_batch_size(cuda_plan);
    if (batch <= 1U) {
      return execute_cuda_density_fitting_rhf_jk(cuda_plan, item_density, item_coulomb,
                                                 item_exchange, item_detail);
    }
    if (cuda_system >= batch || item_density.empty() ||
        item_density.size() > std::numeric_limits<std::size_t>::max() / batch) {
      item_detail = "CUDA DF bucket item index or density dimensions are invalid";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return execute_cuda_density_fitting_rhf_jk_item(cuda_plan, cuda_system, item_density,
                                                    item_coulomb, item_exchange, item_detail);
  };
  if (cuda_plan) {
    const solver::PhysicalFockOperation physical = [&](const auto& current, const auto& densities) {
      std::vector<double> coulomb, exchange;
      std::string detail;
      bool retained = false;
      auto status =
          try_cuda_density_fitting_final_rhf_jk(cuda_plan, CudaDfFinalStateToken{1, current},
                                                densities[0], coulomb, exchange, retained, detail);
      if (status == GENERATIVEQC_STATUS_SUCCESS && retained)
        runtime::df_progress::label("final_exchange_provider", "occupied");
      if (status == GENERATIVEQC_STATUS_SUCCESS && !retained) {
        runtime::df_progress::label("final_exchange_provider", "dense");
        host_trace::Region dense_final("final_state_dense_jk", n);
        status = execute_item_rhf_jk(densities[0], coulomb, exchange, detail);
      }
      if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
      if (status != GENERATIVEQC_STATUS_SUCCESS)
        throw generativeqc::Error(
            status, detail.empty() ? "strict CUDA DF physical J/K evaluation failed" : detail);
      if (coulomb.size() != n * n || exchange.size() != n * n)
        throw std::runtime_error("strict CUDA DF physical J/K dimensions are invalid");
      ++result.fock_builds;
      auto fock = data.one_electron.hcore;
      for (std::size_t k = 0; k < fock.size(); ++k) fock[k] += coulomb[k] - .5 * exchange[k];
      preserve_fock_symmetry(fock, n);
      return solver::PhysicalFockFrame{current, true, {std::move(fock)}};
    };
    auto state = select_cuda_df_final_state(data, orthogonalizer, {density}, {occupied}, options,
                                            result, cuda_plan, cuda_system, device_candidate,
                                            physical, qualified_standard_owner);
    response_token.identity = state.identity;
    density = std::move(state.density[0]);
    final_fock = std::move(state.fock[0]);
    orbitals = std::move(state.orbitals[0]);
    if (options.compute_forces) weighted = std::move(state.weighted_density[0]);
    final_diagnostic = state.diagnostic;
    result.energy = state.diagnostic.energy;
    result.converged = true;
    prepare_cuda_density_fitting_rhf_warm_state(
        cuda_plan, response_token, density, data.one_electron.hcore, data.one_electron.overlap,
        orthogonalizer, occupied, data.one_electron.nuclear_repulsion);
  } else {
    // Preserve the independent CPU oracle's established solve/project/rebuild
    // sequence and derivative convention; it does not share retained state.
    final_fock =
        build_density_fitting_rhf_fock(data.one_electron.hcore, data.three_center, density);
    ++result.fock_builds;
    orbitals = host_trace::with_reason(host_trace::EigenReason::final_fock, [&] {
      return final_df_eigen(final_fock, data.one_electron.overlap, orthogonalizer, n, nullptr, 0);
    });
    density = density_from_orbitals(orbitals.vectors, n, occupied);
    final_fock =
        build_density_fitting_rhf_fock(data.one_electron.hcore, data.three_center, density);
    ++result.fock_builds;
    result.energy = electronic_energy(density, data.one_electron.hcore, final_fock) +
                    data.one_electron.nuclear_repulsion;
  }
  result.spin_squared = 0.0;
  if (options.compute_forces && !cuda_plan)
    weighted = energy_weighted_density(orbitals.vectors, orbitals.values, n, occupied);
  if (options.export_physical_reference) {
    host_trace::Reason export_reason(host_trace::EigenReason::reference_export);
    host_trace::Region export_trace("reference_export", n);
    auto canonical = cuda_plan ? std::move(orbitals)
                               : final_df_eigen(final_fock, data.one_electron.overlap,
                                                orthogonalizer, n, nullptr, 0);
    auto reference = std::make_shared<PhysicalReference>();
    reference->nbf = n;
    reference->nocc = occupied;
    reference->density_fitted = true;
    reference->overlap = data.one_electron.overlap;
    reference->hcore = data.one_electron.hcore;
    reference->fock = final_fock;
    reference->coefficients = std::move(canonical.vectors);
    reference->orbital_energies = std::move(canonical.values);
    reference->density = density;
    if (options.compute_forces) reference->weighted_density = weighted;
    reference->energy = result.energy;
    reference->numeric_capacity_bytes = posthf::checked_mul(
        sizeof(double),
        posthf::checked_add(
            posthf::checked_mul(options.compute_forces ? 6 : 5, posthf::checked_mul(n, n)), n));
    if (cuda_plan) {
      // The selector already enforced export's stronger absolute canonicality
      // and maximum-density gates on this exact state, before constructing W.
      // The independent public validator remains for imported/CPU references.
      if (!occupied || occupied >= n) throw std::invalid_argument("invalid reference occupation");
      reference->commutator_residual = final_diagnostic.maximum_commutator;
      reference->canonical_density_drift = final_diagnostic.maximum_density_error;
      reference->eigen_residual = final_diagnostic.eigenframes[0].maximum_eigen_residual;
    } else {
      validate_physical_reference(*reference, &orthogonalizer);
    }
    result.reference = std::move(reference);
  }
  if (!options.compute_forces) {
    result.density = density;
    if (cuda_plan) commit_cuda_density_fitting_rhf_warm_state(cuda_plan, response_token);
    return;
  }

  host_trace::Region force_trace("force_response", n);
  // The CUDA response is the sole device path; failures propagate before force
  // assembly. The independent CPU calculation below serves CPU callers only.
  const Matrix generated_one_electron = generated_one_electron_hf_gradient(data, density, weighted);
  DfGradientResources gradient_resources;
  const bool precision_eligible =
      !options.export_physical_reference && options.energy_tolerance <= 1e-10 &&
      options.density_tolerance <= 1e-8 && options.screening_tolerance <= 1e-12 &&
      data.metric_relative_threshold == 1e-10;
  const Matrix generated_df = generated_df_hf_gradient(
      data, cuda_plan, cuda_system, density, nullptr, &response_token,
      precision_eligible ? &options.application_precision_budget : nullptr, &gradient_resources);
  if (!generated_df.empty()) {
    if (generated_df.size() != data.raw.ncoord)
      throw std::runtime_error("generated DF response has invalid coordinate dimensions");
    result.forces.assign(data.raw.ncoord, 0.0);
    const std::size_t matrix_elements = data.raw.nbf * data.raw.nbf;
    for (std::size_t coordinate = 0; coordinate < data.raw.ncoord; ++coordinate) {
      if (!generated_one_electron.empty()) {
        result.forces[coordinate] =
            -(generated_one_electron[coordinate] + generated_df[coordinate] +
              data.one_electron.nuclear_repulsion_derivative[coordinate]);
        continue;
      }
      const double* overlap_derivative =
          data.one_electron.overlap_derivative.data() + coordinate * matrix_elements;
      const double* hcore_derivative =
          data.one_electron.hcore_derivative.data() + coordinate * matrix_elements;
      double derivative =
          generated_df[coordinate] + data.one_electron.nuclear_repulsion_derivative[coordinate];
      for (std::size_t item = 0; item < matrix_elements; ++item) {
        derivative +=
            density[item] * hcore_derivative[item] - weighted[item] * overlap_derivative[item];
      }
      result.forces[coordinate] = -derivative;
    }
  } else {
    if (!generated_one_electron.empty()) {
      throw std::runtime_error(
          "generated DF response fell back with generated one-electron gradients selected");
    }
    if (data.raw.three_center.empty()) {
      throw std::runtime_error(
          "DF fused response failed after derivative tensor storage was released");
    }
    result.forces = build_density_fitting_rhf_forces(data.one_electron, data.raw, density, weighted,
                                                     options.density_fitting_relative_threshold);
  }
  if (gradient_resources.precision_work_collected && gradient_resources.precision_work[0] &&
      gradient_resources.precision_work[1] && std::isfinite(result.energy) &&
      std::all_of(result.forces.begin(), result.forces.end(),
                  [](double value) { return std::isfinite(value); })) {
    result.precision_work.gradient = {1, 2, 0, 0, 0};
    result.precision_work.gradient_qualification = 7;
    result.precision_work.gradient_weighted_work_collected = true;
    result.precision_work.gradient_weighted_work = gradient_resources.precision_work;
  }
  result.density = density;
  if (cuda_plan) commit_cuda_density_fitting_rhf_warm_state(cuda_plan, response_token);
}

[[maybe_unused]] void finalize_density_fitting_uhf(
    const DensityFittingScfData& data, const Matrix& orthogonalizer, std::size_t alpha_occupied,
    std::size_t beta_occupied, Matrix& alpha_density, Matrix& beta_density,
    const ScfOptions& options, ScfResult& result, CudaDensityFittingJkPlan* cuda_plan = nullptr,
    std::size_t cuda_system = 0, bool device_candidate = false) {
  host_trace::Region final_trace("finalization");
#if !GENERATIVEQC_HAS_CUDA
  (void)cuda_plan;
#endif
  const std::size_t n = data.one_electron.nbf;
  CudaDfFinalStateToken response_token;
  Matrix alpha_fock;
  Matrix beta_fock, alpha_weighted, beta_weighted;
  EigenResult alpha_orbitals, beta_orbitals;
  const auto execute_item_uhf_jk =
      [&](const Matrix& item_alpha, const Matrix& item_beta, std::vector<double>& item_coulomb,
          std::vector<double>& item_alpha_exchange, std::vector<double>& item_beta_exchange,
          std::string& item_detail) -> generativeqc_status {
    const std::size_t batch =
        cuda_plan == nullptr ? 0U : cuda_density_fitting_jk_plan_batch_size(cuda_plan);
    if (batch <= 1U) {
      return execute_cuda_density_fitting_uhf_jk(cuda_plan, item_alpha, item_beta, item_coulomb,
                                                 item_alpha_exchange, item_beta_exchange,
                                                 item_detail);
    }
    if (cuda_system >= batch || item_alpha.size() != item_beta.size() || item_alpha.empty() ||
        item_alpha.size() > std::numeric_limits<std::size_t>::max() / batch) {
      item_detail = "CUDA DF bucket item index or spin-density dimensions are invalid";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return execute_cuda_density_fitting_uhf_jk_item(cuda_plan, cuda_system, item_alpha, item_beta,
                                                    item_coulomb, item_alpha_exchange,
                                                    item_beta_exchange, item_detail);
  };
  if (cuda_plan) {
    const solver::PhysicalFockOperation physical = [&](const auto& current, const auto& densities) {
      std::vector<double> coulomb, alpha_exchange, beta_exchange;
      std::string detail;
      const auto status = execute_item_uhf_jk(densities[0], densities[1], coulomb, alpha_exchange,
                                              beta_exchange, detail);
      if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
      if (status != GENERATIVEQC_STATUS_SUCCESS || coulomb.size() != n * n ||
          alpha_exchange.size() != n * n || beta_exchange.size() != n * n)
        throw std::runtime_error(
            detail.empty() ? "strict CUDA DF physical spin J/K evaluation failed" : detail);
      auto alpha = data.one_electron.hcore, beta = data.one_electron.hcore;
      for (std::size_t k = 0; k < alpha.size(); ++k) {
        alpha[k] += coulomb[k] - alpha_exchange[k];
        beta[k] += coulomb[k] - beta_exchange[k];
      }
      preserve_fock_symmetry(alpha, n);
      preserve_fock_symmetry(beta, n);
      ++result.fock_builds;
      return solver::PhysicalFockFrame{current, true, {std::move(alpha), std::move(beta)}};
    };
    auto state = select_cuda_df_final_state(data, orthogonalizer, {alpha_density, beta_density},
                                            {alpha_occupied, beta_occupied}, options, result,
                                            cuda_plan, cuda_system, device_candidate, physical);
    response_token.identity = state.identity;
    alpha_density = std::move(state.density[0]);
    beta_density = std::move(state.density[1]);
    alpha_fock = std::move(state.fock[0]);
    beta_fock = std::move(state.fock[1]);
    alpha_orbitals = std::move(state.orbitals[0]);
    beta_orbitals = std::move(state.orbitals[1]);
    if (options.compute_forces) {
      alpha_weighted = std::move(state.weighted_density[0]);
      beta_weighted = std::move(state.weighted_density[1]);
    }
    result.energy = state.diagnostic.energy;
    result.converged = true;
  } else {
    std::tie(alpha_fock, beta_fock) = build_density_fitting_uhf_focks(
        data.one_electron.hcore, data.three_center, alpha_density, beta_density);
    alpha_orbitals = host_trace::with_reason(host_trace::EigenReason::final_fock, [&] {
      return final_df_eigen(alpha_fock, data.one_electron.overlap, orthogonalizer, n, nullptr, 0);
    });
    beta_orbitals = host_trace::with_reason(host_trace::EigenReason::final_fock, [&] {
      return final_df_eigen(beta_fock, data.one_electron.overlap, orthogonalizer, n, nullptr, 0);
    });
    alpha_density = density_from_orbitals(alpha_orbitals.vectors, n, alpha_occupied, 1.0);
    beta_density = density_from_orbitals(beta_orbitals.vectors, n, beta_occupied, 1.0);
    std::tie(alpha_fock, beta_fock) = build_density_fitting_uhf_focks(
        data.one_electron.hcore, data.three_center, alpha_density, beta_density);
    result.energy = uhf_electronic_energy(alpha_density, beta_density, data.one_electron.hcore,
                                          alpha_fock, beta_fock) +
                    data.one_electron.nuclear_repulsion;
  }
  result.spin_squared = solver::unrestricted_spin_squared(
      n, alpha_occupied, beta_occupied, alpha_density, beta_density, data.one_electron.overlap);
  if (!options.compute_forces) {
    result.density = concatenate(alpha_density, beta_density);
    return;
  }

  host_trace::Region force_trace("force_response", n);
  if (!cuda_plan) {
    alpha_weighted = energy_weighted_density(alpha_orbitals.vectors, alpha_orbitals.values, n,
                                             alpha_occupied, 1.0);
    beta_weighted =
        energy_weighted_density(beta_orbitals.vectors, beta_orbitals.values, n, beta_occupied, 1.0);
  }
  const Matrix generated_one_electron = generated_one_electron_hf_gradient(
      data, alpha_density, alpha_weighted, &beta_density, &beta_weighted);
  const Matrix generated_df = generated_df_hf_gradient(data, cuda_plan, cuda_system, alpha_density,
                                                       &beta_density, &response_token);
  if (!generated_df.empty()) {
    if (generated_df.size() != data.raw.ncoord)
      throw std::runtime_error("generated DF response has invalid coordinate dimensions");
    result.forces.assign(data.raw.ncoord, 0.0);
    const std::size_t matrix_elements = data.raw.nbf * data.raw.nbf;
    for (std::size_t coordinate = 0; coordinate < data.raw.ncoord; ++coordinate) {
      if (!generated_one_electron.empty()) {
        result.forces[coordinate] =
            -(generated_one_electron[coordinate] + generated_df[coordinate] +
              data.one_electron.nuclear_repulsion_derivative[coordinate]);
        continue;
      }
      const double* overlap_derivative =
          data.one_electron.overlap_derivative.data() + coordinate * matrix_elements;
      const double* hcore_derivative =
          data.one_electron.hcore_derivative.data() + coordinate * matrix_elements;
      double derivative =
          generated_df[coordinate] + data.one_electron.nuclear_repulsion_derivative[coordinate];
      for (std::size_t item = 0; item < matrix_elements; ++item) {
        const double total_density = alpha_density[item] + beta_density[item];
        const double total_weighted = alpha_weighted[item] + beta_weighted[item];
        derivative +=
            total_density * hcore_derivative[item] - total_weighted * overlap_derivative[item];
      }
      result.forces[coordinate] = -derivative;
    }
  } else {
    if (!generated_one_electron.empty()) {
      throw std::runtime_error(
          "generated DF response fell back with generated one-electron gradients selected");
    }
    if (data.raw.three_center.empty()) {
      throw std::runtime_error(
          "DF fused response failed after derivative tensor storage was released");
    }
    result.forces = build_density_fitting_uhf_forces(data.one_electron, data.raw, alpha_density,
                                                     beta_density, alpha_weighted, beta_weighted,
                                                     options.density_fitting_relative_threshold);
  }
  result.density = concatenate(alpha_density, beta_density);
}

}  // namespace

void validate_physical_reference(PhysicalReference& ref, const Matrix* orthogonalizer) {
  const auto n = ref.nbf;
  if (!n || !ref.nocc || ref.nocc >= n || n > SIZE_MAX / n || ref.orbital_energies.size() != n)
    throw std::invalid_argument("invalid physical reference dimensions/occupations");
  for (const auto* a : {&ref.overlap, &ref.hcore, &ref.fock, &ref.coefficients, &ref.density})
    if (a->size() != n * n) throw std::invalid_argument("invalid physical reference matrix shape");
  for (const auto* a : {&ref.overlap, &ref.hcore, &ref.fock, &ref.coefficients, &ref.density,
                        &ref.orbital_energies})
    if (!std::all_of(a->begin(), a->end(), [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("nonfinite physical RHF reference");
  const auto canonical_density = density_from_orbitals(ref.coefficients, n, ref.nocc);
  const solver::ValidationProducts multiply_mat({}, /*prefer_provider=*/n >= 16);
  const auto residual = n >= 16
                            ? solver::cpu_commutator_residual(ref.fock, ref.density, ref.overlap, n)
                            : commutator_residual(ref.fock, ref.density, ref.overlap, n);
  const auto fc = multiply_mat(ref.fock, ref.coefficients, n);
  const auto sc = multiply_mat(ref.overlap, ref.coefficients, n);
  const auto csc = multiply_mat(ref.coefficients, sc, n, /*transpose_a=*/true,
                                /*transpose_b=*/false);
  const auto cfc = multiply_mat(ref.coefficients, fc, n, /*transpose_a=*/true,
                                /*transpose_b=*/false);
  // Finite inputs can still overflow during validation. NaN comparisons below
  // must never allow an invalid reference to reach the correlation consumer.
  for (const auto* a : {&canonical_density, &residual, &fc, &sc, &csc, &cfc})
    if (!std::all_of(a->begin(), a->end(), [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("nonfinite physical reference validation");
  if (!std::isfinite(ref.energy)) throw std::runtime_error("nonfinite physical reference energy");
  ref.commutator_residual = ref.eigen_residual = 0.0;
  const auto root = solver::final_density_overlap_root(ref.overlap, n, orthogonalizer);
  ref.canonical_density_drift =
      solver::maximum_orthonormal_density_error(root, canonical_density, ref.density, n);
  double orthogonality = 0.0;
  double canonical = 0.0;
  for (std::size_t mu = 0; mu < n; ++mu) {
    for (std::size_t p = 0; p < n; ++p) {
      const auto k = index(mu, p, n);
      (void)core::update_finite_max_abs(ref.commutator_residual, residual[k]);
      (void)core::update_finite_max_abs(ref.eigen_residual,
                                        fc[k] - sc[k] * ref.orbital_energies[p]);
      (void)core::update_finite_max_abs(orthogonality, csc[k] - (mu == p ? 1.0 : 0.0));
      (void)core::update_finite_max_abs(canonical,
                                        cfc[k] - (mu == p ? ref.orbital_energies[p] : 0.0));
    }
  }
  if (!(ref.commutator_residual <= 1e-8 && ref.canonical_density_drift <= 1e-8 &&
        ref.eigen_residual <= 1e-8 && orthogonality <= 1e-8 && canonical <= 1e-8))
    throw std::runtime_error("invalid physical RHF reference: residual/canonicality drift");
  if (!ref.weighted_density.empty()) {
    if (ref.weighted_density.size() != n * n)
      throw std::invalid_argument("invalid physical reference weighted-density shape");
    // This optional diagnostic records the force consumer's W, rather than
    // deriving a replacement in the probe and mistaking it for the used state.
    const auto expected =
        energy_weighted_density(ref.coefficients, ref.orbital_energies, n, ref.nocc);
    double max_ao_diff = 0.0;
    double max_abs_expected = 0.0;
    for (std::size_t k = 0; k < expected.size(); ++k) {
      if (!std::isfinite(ref.weighted_density[k]))
        throw std::runtime_error(
            "invalid physical RHF reference weighted density: nonfinite entry");
      max_ao_diff = std::max(max_ao_diff, std::abs(ref.weighted_density[k] - expected[k]));
      max_abs_expected = std::max(max_abs_expected, std::abs(expected[k]));
    }
    if (max_ao_diff > 1e-8) {
      // On high-condition-number AO bases (e.g., diffuse ha-Q with cond(S) ~ 1e7),
      // forming W = 0.5 * D F D can lose ~1e-8 absolute AO digits from large |D|, |W|
      // cancellation while remaining exact in the orthonormal MO basis (#3528). Require
      // both an invariant MO-space Pulay check and a tight scale-relative AO guard.
      Matrix diff(n * n);
      for (std::size_t k = 0; k < expected.size(); ++k)
        diff[k] = ref.weighted_density[k] - expected[k];
      const auto mo_diff = multiply(transpose(sc, n), multiply(diff, sc, n), n);
      double max_mo_diff = 0.0;
      for (double v : mo_diff) {
        if (!std::isfinite(v))
          throw std::runtime_error(
              "invalid physical RHF reference weighted density: nonfinite MO Pulay projection");
        max_mo_diff = std::max(max_mo_diff, std::abs(v));
      }
      double max_occ_eps = 1.0;
      for (std::size_t i = 0; i < ref.nocc; ++i)
        (void)core::update_finite_max_abs(max_occ_eps, ref.orbital_energies[i]);
      const double ao_limit = 1e-8 + 1e-9 * max_abs_expected;
      const double mo_limit = 1e-8 * max_occ_eps;
      if (!(max_ao_diff <= ao_limit && max_mo_diff <= mo_limit)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "invalid physical RHF reference weighted density "
                      "(max_ao_diff=%.3e > %.3e, max_abs_expected=%.3e, max_mo_diff=%.3e > %.3e)",
                      max_ao_diff, ao_limit, max_abs_expected, max_mo_diff, mo_limit);
        throw std::runtime_error(buf);
      }
    }
  }
}

void validate_hf_warm_density(const core::System& source, generativeqc_method method,
                              const std::vector<double>& density,
                              const initial_guess::EigenOperation& eigen,
                              const initial_guess::MatrixProductOperation& products) {
  posthf::RawSource raw(source);
  const auto n = raw.nbf();
  Matrix overlap(n * n);
  raw.read(posthf::RawSource::Operator::overlap, {0, 0, 0, 0}, {n, n, 1, 1}, overlap.data(),
           overlap.size());
  if (method == GENERATIVEQC_METHOD_UHF || method == GENERATIVEQC_METHOD_LDA_UKS ||
      method == GENERATIVEQC_METHOD_PBE_UKS) {
    const auto [alpha, beta] = spin_occupations(source);
    validate_seed(overlap, density, n, {static_cast<unsigned>(alpha), static_cast<unsigned>(beta)},
                  1.0, eigen, products);
  } else {
    if (source.electron_count <= 0 || source.electron_count % 2 || source.multiplicity != 1)
      throw std::invalid_argument("invalid checkpoint RHF electron/spin counts");
    validate_seed(overlap, density, n, {static_cast<unsigned>(source.electron_count)}, 2.0, eigen,
                  products);
  }
}

ScfResult run_prepared_fock_strategy(const PreparedFockPlan& plan, const ScfOptions& options,
                                     const std::vector<double>* initial_density,
                                     initial_guess::OverlapOrthogonalizer* overlap_cache,
                                     const initial_guess::EigenOperation& target_eigen) {
  host_trace::Region endpoint_trace("run_prepared_fock_strategy");
  const auto strategy = fock_strategy_for_execution(options);
  // A source prepared with first derivatives also owns all value data. An
  // energy-only replay may reuse it without evaluating a response, but no
  // other semantic or execution change can reuse this immutable owner.
  auto required = plan.strategy().spec;
  required.derivative_order = strategy.spec.derivative_order;
  if (strategy.spec.derivative_order > plan.strategy().spec.derivative_order ||
      strategy != resolve_fock_build(required, plan.strategy().backend,
                                     plan.strategy().screening_tolerance,
                                     plan.strategy().metric_relative_threshold))
    throw std::invalid_argument("prepared Fock execution controls changed");
  const auto& system = plan.system();
  if (strategy.spec.spin == FockSpin::Restricted &&
      (system.electron_count <= 0 || system.electron_count % 2 || system.multiplicity != 1))
    throw std::invalid_argument("restricted Fock SCF requires a closed-shell electron count");
  if (options.export_physical_reference && strategy.spec.spin == FockSpin::Unrestricted) {
    const auto approximation = strategy.spec.coulomb.approximation;
    auto expected = make_hf_fock_spec(FockSpin::Unrestricted, approximation);
    expected.derivative_order = strategy.spec.derivative_order;
    if ((approximation != FockApproximation::Exact &&
         approximation != FockApproximation::DensityFitted) ||
        strategy.spec != expected || options.screening_tolerance != 0)
      throw std::invalid_argument(
          "physical UHF reference requires one consistent unscreened HF Hamiltonian");
  }
  if (options.preliminary_guess) {
    ScfOptions target_options = options;
    target_options.preliminary_guess.reset();
    auto seed_eigen = target_eigen;
    auto scalar_hf = make_hf_fock_spec(FockSpin::Restricted);
    scalar_hf.derivative_order = strategy.spec.derivative_order;
    if (!seed_eigen && strategy.backend == FockBackend::Cuda && strategy.spec == scalar_hf &&
        options.preliminary_guess->kind == initial_guess::PreliminaryKind::Huckel) {
      // Independent CUDA Fock execution already owns host SCF algebra. Use
      // the shared native scalar HF owner, not an implicit reference retry.
      seed_eigen = solver::cpu_target_eigen;
    }
    return initial_guess::run_with_preliminary_guess(
        plan, options, initial_density, plan.cpu_observation_capacity(),
        [&](const std::vector<double>* seed) {
          return run_prepared_fock_strategy(plan, target_options, seed, overlap_cache, seed_eigen);
        },
        seed_eigen);
  }
  ScfResult result = strategy.spec.spin == FockSpin::Unrestricted
                         ? run_uhf_host_plan(system, options, plan.one_electron(), plan,
                                             initial_density, overlap_cache, target_eigen)
                         : run_rhf_host_plan(system, options, plan.one_electron(), plan,
                                             initial_density, overlap_cache, target_eigen);
  // The host (value) Fock build is always FP64; report the requested policy so
  // provenance distinguishes "asked fp64" from "asked auto, collapsed to FP64".
  result.precision.requested_mode = options.precision_mode.value_or(GENERATIVEQC_PRECISION_FP64);
  if (options.export_physical_reference && strategy.spec.spin == FockSpin::Restricted) {
    if (!result.converged) return result;
    if (strategy.spec.coulomb.approximation != strategy.spec.exchange.approximation ||
        options.screening_tolerance != 0.0)
      throw std::invalid_argument(
          "physical reference requires one consistent unscreened RHF Hamiltonian");
    const auto n = molecule::ao_count(system);
    const auto occupied = static_cast<std::size_t>(system.electron_count / 2);
    if (occupied == 0 || occupied >= n)
      throw std::invalid_argument("physical RHF reference requires a nonempty virtual space");
    const bool retains_conventional_eri =
        strategy.backend == FockBackend::Cpu &&
        strategy.spec.coulomb.approximation == FockApproximation::Exact;
    const auto capacity =
        posthf::rhf_reference_capacity(system, options.diis_history, retains_conventional_eri);
    if (options.reference_memory_budget_bytes != 0 &&
        capacity > options.reference_memory_budget_bytes)
      throw std::length_error("bounded RHF reference exceeds numeric memory budget");
    const auto jk = plan.build(result.density);
    const auto matrices = assemble_fock(strategy, plan.one_electron().hcore, jk);
    auto ref = std::make_shared<PhysicalReference>();
    ref->nbf = n;
    ref->nocc = occupied;
    ref->overlap = plan.one_electron().overlap;
    ref->hcore = plan.one_electron().hcore;
    ref->fock = matrices.alpha;
    ref->density = result.density;
    host_trace::Reason export_reason(host_trace::EigenReason::reference_export);
    host_trace::Region export_trace("reference_export", n);
    const auto orthogonalizer = plan.overlap_orthogonalizer(overlap_cache);
    const auto eigen = plan.eigen_operation(PreparedFockPlan::EigenUse::Finalization);
    auto canonical = eigen ? eigen(ref->fock, &ref->overlap, &orthogonalizer, n)
                           : generalized_eigen(ref->fock, orthogonalizer, n);
    ref->coefficients = std::move(canonical.vectors);
    ref->orbital_energies = std::move(canonical.values);
    ref->energy = electronic_energy(ref->density, ref->hcore, ref->fock) +
                  plan.one_electron().nuclear_repulsion;
    ref->numeric_capacity_bytes = capacity;
    validate_physical_reference(*ref, &orthogonalizer);
    result.energy = ref->energy;
    result.reference = std::move(ref);
  }
  return result;
}

static ScfResult run_cpu_fock_strategy_impl(const core::System& system,
                                            const core::System* auxiliary,
                                            const ScfOptions& options,
                                            const std::vector<double>* initial_density,
                                            bool primary_target) {
  const auto strategy = fock_strategy_for_execution(options);
  if (strategy.backend != FockBackend::Cpu)
    throw std::invalid_argument("CPU Fock entry requires a CPU strategy");
  if (options.export_physical_reference && strategy.spec.spin == FockSpin::Restricted &&
      options.reference_memory_budget_bytes != 0) {
    const auto capacity = posthf::rhf_reference_capacity(
        system, options.diis_history,
        strategy.spec.coulomb.approximation == FockApproximation::Exact);
    if (capacity > options.reference_memory_budget_bytes)
      throw std::length_error("bounded RHF reference exceeds numeric memory budget");
  }
  if (options.export_physical_reference && strategy.spec.spin == FockSpin::Unrestricted &&
      options.reference_memory_budget_bytes != 0 &&
      posthf::uhf_reference_capacity(
          system, options.diis_history,
          strategy.spec.coulomb.approximation == FockApproximation::Exact) >
          options.reference_memory_budget_bytes)
    throw std::length_error("bounded UHF reference exceeds numeric memory budget");
  const PreparedFockPlan plan(system, auxiliary, strategy);
  // Physical-reference generation, including post-HF consumers, preserves its
  // independent reference state. Ordinary primary HF getters retain this solve.
  auto hf_spec = make_hf_fock_spec(strategy.spec.spin);
  hf_spec.coulomb.approximation = hf_spec.exchange.approximation =
      strategy.spec.coulomb.approximation;
  hf_spec.derivative_order = strategy.spec.derivative_order;
  const bool scalar_target = primary_target && !options.export_physical_reference &&
                             strategy.spec == hf_spec &&
                             (hf_spec.coulomb.approximation == FockApproximation::Exact ||
                              hf_spec.coulomb.approximation == FockApproximation::DensityFitted);
  const initial_guess::EigenOperation target_eigen =
      scalar_target ? solver::cpu_target_eigen : initial_guess::EigenOperation{};
  return run_prepared_fock_strategy(plan, options, initial_density, nullptr, target_eigen);
}

ScfResult run_cpu_fock_strategy(const core::System& system, const core::System* auxiliary,
                                const ScfOptions& options,
                                const std::vector<double>* initial_density) {
  return run_cpu_fock_strategy_impl(system, auxiliary, options, initial_density, true);
}

ScfResult run_cpu_reference_fock_strategy(const core::System& system, const core::System* auxiliary,
                                          const ScfOptions& options,
                                          const std::vector<double>* initial_density) {
  return run_cpu_fock_strategy_impl(system, auxiliary, options, initial_density, false);
}

ScfResult run_rhf(const core::System& system, const ScfOptions& options,
                  const std::vector<double>* initial_density) {
  ScfOptions execution = options;
  // Export is an internal energy-only consumer; suppress derivative preparation
  // as well as the final force calculation even with default ScfOptions.
  if (execution.export_physical_reference) execution.compute_forces = false;
  if (!execution.resolved_fock_build)
    execution.resolved_fock_build = resolve_fock_build(
        make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu, options.screening_tolerance);
  require_exact_direct_strategy(*execution.resolved_fock_build, FockSpin::Restricted,
                                FockBackend::Cpu);
  return run_cpu_fock_strategy(system, nullptr, execution, initial_density);
}

ScfResult run_rhf_density_fitting(const core::System& system, const core::System& auxiliary_system,
                                  const ScfOptions& options,
                                  const std::vector<double>* initial_density) {
  ScfOptions execution = options;
  const auto expected = resolve_fock_build(
      make_hf_fock_spec(FockSpin::Restricted, FockApproximation::DensityFitted), FockBackend::Cpu,
      options.screening_tolerance, options.density_fitting_relative_threshold);
  if (execution.resolved_fock_build && *execution.resolved_fock_build != expected)
    throw std::invalid_argument("legacy DF HF entry requires its resolved standard HF strategy");
  execution.resolved_fock_build = expected;
  return run_cpu_fock_strategy(system, &auxiliary_system, execution, initial_density);
}

ScfResult run_uhf(const core::System& system, const ScfOptions& options,
                  const std::vector<double>* initial_density) {
  ScfOptions execution = options;
  if (execution.export_physical_reference) execution.compute_forces = false;
  if (!execution.resolved_fock_build)
    execution.resolved_fock_build = resolve_fock_build(
        make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu, options.screening_tolerance);
  require_exact_direct_strategy(*execution.resolved_fock_build, FockSpin::Unrestricted,
                                FockBackend::Cpu);
  return run_cpu_fock_strategy(system, nullptr, execution, initial_density);
}

ScfResult run_uhf_density_fitting(const core::System& system, const core::System& auxiliary_system,
                                  const ScfOptions& options,
                                  const std::vector<double>* initial_density) {
  ScfOptions execution = options;
  const auto expected = resolve_fock_build(
      make_hf_fock_spec(FockSpin::Unrestricted, FockApproximation::DensityFitted), FockBackend::Cpu,
      options.screening_tolerance, options.density_fitting_relative_threshold);
  if (execution.resolved_fock_build && *execution.resolved_fock_build != expected)
    throw std::invalid_argument("legacy DF HF entry requires its resolved standard HF strategy");
  execution.resolved_fock_build = expected;
  return run_cpu_fock_strategy(system, &auxiliary_system, execution, initial_density);
}

#if GENERATIVEQC_HAS_CUDA

using CudaDensityFittingPlanPtr =
    std::unique_ptr<CudaDensityFittingJkPlan, decltype(&destroy_cuda_density_fitting_jk_plan)>;

/** Shape queries reject infeasible allowances as invalid arguments; an actual
 * SCF execution must report out-of-memory so a failed budget replan cannot
 * enter the ordinary numerical retry. Malformed shapes retain their status. */
DensityFittingTilePlan plan_cuda_density_fitting_tiles(
    std::size_t batch, std::size_t nbf, std::size_t naux, std::size_t occupied, std::size_t budget,
    std::size_t fixed_device_bytes = 0, bool generated_source = false, unsigned diis_history = 0,
    std::size_t automatic_rhf_rank = 0) {
  const auto diis_bytes = density_fitting_scf_diis_device_bytes(batch, nbf, diis_history);
  if (diis_bytes == std::numeric_limits<std::size_t>::max() ||
      diis_bytes > std::numeric_limits<std::size_t>::max() - fixed_device_bytes)
    throw std::bad_alloc();
  fixed_device_bytes += diis_bytes;
  try {
    return plan_requested_density_fitting_tiles(
        requested_df_pair_storage_request(), batch, nbf, naux, occupied, occupied, budget,
        fixed_device_bytes, generated_source, automatic_rhf_rank);
  } catch (const DensityFittingBudgetError&) {
    throw std::bad_alloc();
  }
}

/** Include lazy DIIS in diagnostics before exposing the prepared owner.
 * The same capacity was charged as fixed storage during tile selection. An
 * actual value allowance cannot silently borrow its response owner. */
void reserve_cuda_df_diis(CudaDensityFittingJkPlan* plan, std::size_t nbf,
                          const ScfOptions& options, const DfResolvedBudget& resolved,
                          std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics) {
  const auto bytes = density_fitting_scf_diis_device_bytes(
      cuda_density_fitting_jk_plan_batch_size(plan), nbf, options.diis_history);
  const auto budget = resolved.value_bytes;
  for (auto& diagnostic : diagnostics) {
    if (bytes > std::numeric_limits<std::size_t>::max() - diagnostic.peak_device_bytes ||
        bytes > std::numeric_limits<std::size_t>::max() - diagnostic.device_resident_bytes)
      throw std::bad_alloc();
    diagnostic.peak_device_bytes += bytes;
    diagnostic.device_resident_bytes += bytes;
    diagnostic.resolved_value_budget_bytes = resolved.value_bytes;
    diagnostic.resolved_response_budget_bytes = resolved.response_bytes;
    diagnostic.resolved_headroom_bytes = resolved.reserved_headroom_bytes;
    diagnostic.observed_free_device_bytes = resolved.observed_free_bytes;
    diagnostic.observed_total_device_bytes = resolved.observed_total_bytes;
    diagnostic.resource_policy_version = DfResolvedBudget::policy_version;
    diagnostic.resource_probe_live = resolved.live_resource;
    runtime::df_progress::number("diis_reserved_device_bytes", bytes);
    runtime::df_progress::number("value_plan_peak_device_bytes", diagnostic.peak_device_bytes);
    runtime::df_progress::number("value_allowance_bytes", budget);
    if (budget && diagnostic.peak_device_bytes > budget) throw std::bad_alloc();
  }
  set_cuda_density_fitting_scf_diis_history(plan, options.diis_history);
  std::string cache_detail;
  const auto cache_status =
      prepare_cuda_density_fitting_host_panels(plan, budget, diagnostics, cache_detail);
  if (cache_status != GENERATIVEQC_STATUS_SUCCESS)
    throw generativeqc::Error(cache_status, cache_detail);
}

/** Diagnostic fixed-point ablation keeps the same planned memory reservation.
 * It restores the old compact path without changing ordinary host retry DIIS,
 * requested limits or the final physical-state acceptance contract. */
unsigned cuda_df_iteration_diis_history(const ScfOptions& options) {
  const char* value = std::getenv("GENERATIVEQC_DF_DISABLE_DEVICE_DIIS");
  return value && value[0] == '1' && value[1] == '\0' ? 0 : options.diis_history;
}

/** DF shares the restricted stopping contract, not the Direct execution owner.
 * Keep unsupported arithmetic/reference/no-DIIS paths on their bounded strict
 * implementation; explicit unsupported requests must fail rather than relax it.
 */
bool cuda_df_orbital_convergence(const ScfOptions& options, bool qualified_owner) {
  const bool eligible =
      qualified_owner && !options.export_physical_reference &&
      cuda_df_iteration_diis_history(options) >= 2 &&
      options.precision_mode.value_or(GENERATIVEQC_PRECISION_FP64) == GENERATIVEQC_PRECISION_FP64 &&
      options.application_precision_budget == std::array<double, 3>{};
  const auto policy = cuda_policy::resolve_hf_convergence_request(
      cuda_policy::hf_convergence_requested(), eligible, options.energy_tolerance,
      options.density_tolerance);
  if (policy == cuda_policy::HfConvergenceRequest::Invalid)
    throw std::invalid_argument("CUDA DF RHF convergence request is invalid or unsupported");
  return policy == cuda_policy::HfConvergenceRequest::OrbitalGradient;
}

struct CudaRhfSourceTilePlan {
  DensityFittingTilePlan tiles;
  std::optional<std::size_t> metric_workspace;
};

/** Preserve a complete final occupied projection at the singleton RHF crossover.
 * The total allowance and explicit policies stay fixed. Rebalance only when
 * the resulting physical source plan actually admits both resident B and U;
 * a memory-only win that drops U would leave the force endpoint work cliff.
 * Update the response owners together so cache replay cannot use the old cap.
 */
CudaRhfSourceTilePlan plan_cuda_rhf_source_tiles(std::span<DensityFittingScfData> data,
                                                 const ScfOptions& options, std::size_t nbf,
                                                 std::size_t naux, std::size_t occupied,
                                                 std::size_t source_bytes,
                                                 std::size_t automatic_rhf_rank, int device_id) {
  auto& budget = data.front().resolved_budget;
  const auto plan = [&](std::size_t value_bytes) {
    return plan_cuda_density_fitting_tiles(
        data.size(), nbf, naux, std::max<std::size_t>(occupied, 1), value_bytes, source_bytes, true,
        options.diis_history, automatic_rhf_rank);
  };
  DensityFittingTilePlan tiles;
  try {
    tiles = plan(budget.value_bytes);
  } catch (const std::bad_alloc&) {
    // The portable metric reservation is intentionally conservative. Retry a
    // refused automatic singleton RHF plan with the live solver's quote, not
    // a larger budget or a different exchange operator. Other storage and
    // multi-member contracts keep their original planner.
    if (data.size() != 1 || !automatic_rhf_rank || !budget.value_bytes ||
        requested_df_pair_storage_request() != DfPairStorageRequest::Automatic)
      throw;
    const auto fixed = runtime::add_capacity(
        source_bytes, density_fitting_scf_diis_device_bytes(1, nbf, options.diis_history));
    if (fixed == std::numeric_limits<std::size_t>::max()) throw;
    const auto quote = quote_cuda_df_metric_workspace(device_id, naux);
    if (!quote || *quote >= df_eigen_workspace_allowance(naux)) throw;
    try {
      tiles = plan_quoted_rhf_density_fitting_tiles(nbf, naux, std::max<std::size_t>(occupied, 1),
                                                    budget.value_bytes, fixed, automatic_rhf_rank,
                                                    *quote);
    } catch (const DensityFittingBudgetError&) {
      throw std::bad_alloc();
    }
    runtime::df_progress::number("rhf_quoted_metric_workspace_bytes", *quote);
    return {tiles, quote};
  }
  if (data.size() != 1 || !automatic_rhf_rank || !df_occupied_exchange_auto_requested() ||
      requested_df_pair_storage_request() != DfPairStorageRequest::Automatic ||
      budget.response_override_bytes ||
      (tiles.stores_full_three_center &&
       (tiles.value_storage.pairs != DfPairStorage::SymmetricLowerSingle ||
        tiles.value_storage.rank_capacity >= occupied)))
    return {tiles, std::nullopt};
  const auto resident =
      resolve_method_owned_df_resident_budget(budget, nbf, naux, occupied, source_bytes);
  if (resident == budget) return {tiles, std::nullopt};
  // The shared resolver tests basic packed capacity. The RHF planner additionally
  // charges its DIIS/factor state and may drop optional U; never promote that case.
  const auto promoted = plan(resident.value_bytes);
  if (!promoted.stores_full_three_center ||
      promoted.value_storage.pairs != DfPairStorage::SymmetricLowerSingle ||
      promoted.value_storage.rank_capacity < occupied ||
      promoted.automatic_rhf_rank != automatic_rhf_rank)
    return {tiles, std::nullopt};
  budget = resident;
  if (data.front().df_gradient_orbital) data.front().df_gradient_budget = budget.response_bytes;
  if (data.front().one_electron_gradient_system)
    data.front().one_electron_gradient_budget = budget.response_bytes;
  trace_df_resolved_budget(budget);
  return {promoted, std::nullopt};
}

CudaDensityFittingPlanPtr make_cuda_density_fitting_plan(
    DensityFittingScfData& data, const ScfOptions& options, int device_id, std::size_t occupied,
    bool unrestricted,
    std::vector<CudaDensityFittingMetricDiagnostic>* output_diagnostics = nullptr,
    const core::System* orbital_system = nullptr, const core::System* auxiliary_system = nullptr) {
  std::size_t automatic_rhf_rank = unrestricted ? 0 : occupied;
  const auto& planning_budget = data.resolved_budget.value_bytes;

  CudaDensityFittingJkPlan* raw_plan = nullptr;
  std::vector<CudaDensityFittingMetricDiagnostic> diagnostics;
  std::string detail;
  std::size_t auxiliary_tile = 0;
  std::size_t ao_pair_tile = 0;
  const bool packed = df_packed_pairs(requested_df_pair_storage());
  // Packing is valid only for physical symmetric sources. Never silently
  // reinterpret an arbitrary public tensor when its source is unavailable.
  if (packed && (!orbital_system || !auxiliary_system))
    throw std::invalid_argument("packed DF values require a physical integral source");
  if (planning_budget != 0 && !packed && (!orbital_system || !auxiliary_system)) {
    const DensityFittingTilePlan tile_plan = plan_cuda_density_fitting_tiles(
        1, data.raw.nbf, data.raw.naux, std::max<std::size_t>(occupied, 1), planning_budget, 0,
        false, options.diis_history, automatic_rhf_rank);
    auxiliary_tile = tile_plan.auxiliary_tile;
    ao_pair_tile = tile_plan.ao_pair_tile;
    automatic_rhf_rank = tile_plan.automatic_rhf_rank;
  }
  if ((planning_budget != 0 || packed) && orbital_system != nullptr &&
      auxiliary_system != nullptr) {
    CudaDensityFittingIntegralSource* source = nullptr;
    std::vector<double> source_metrics;
    std::size_t source_nbf = 0;
    std::size_t source_naux = 0;
    const generativeqc_status source_status = create_cuda_density_fitting_integral_source(
        device_id, {*orbital_system}, {*auxiliary_system}, &source, source_metrics, source_nbf,
        source_naux, detail);
    if (source_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
        runtime::active_device_resource_ledger)
      throw std::bad_alloc();
    if (source_status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(detail.empty() ? "CUDA DF source preparation failed" : detail);
    }
    DensityFittingTilePlan source_tile_plan;
    std::optional<std::size_t> metric_workspace;
    try {
      auto source_plan = plan_cuda_rhf_source_tiles(
          {&data, 1}, options, source_nbf, source_naux, occupied,
          cuda_density_fitting_integral_source_device_bytes(source), automatic_rhf_rank, device_id);
      source_tile_plan = source_plan.tiles;
      metric_workspace = source_plan.metric_workspace;
#if GENERATIVEQC_HAS_CUDA
      if (source_tile_plan.stores_full_three_center &&
          df_packed_pairs(source_tile_plan.value_storage.pairs) &&
          planning_budget > source_tile_plan.peak_workspace_bytes) {
        const auto remaining = planning_budget - source_tile_plan.peak_workspace_bytes;
        const auto prepared = try_prepare_cuda_df_md_raw_source(
            source, *orbital_system, *auxiliary_system, remaining, remaining, detail);
        if (prepared != GENERATIVEQC_STATUS_SUCCESS) throw generativeqc::Error(prepared, detail);
      }
#endif
    } catch (...) {
      destroy_cuda_density_fitting_integral_source(source);
      throw;
    }
    auxiliary_tile = source_tile_plan.auxiliary_tile;
    ao_pair_tile = source_tile_plan.ao_pair_tile;
    const generativeqc_status plan_status = create_cuda_density_fitting_jk_plan_from_source(
        device_id, &source, 1, source_nbf, source_naux, source_metrics,
        options.density_fitting_relative_threshold, auxiliary_tile, ao_pair_tile, &raw_plan,
        diagnostics, detail, source_tile_plan.stores_full_three_center,
        source_tile_plan.value_storage, source_tile_plan.automatic_rhf_rank, metric_workspace);
    destroy_cuda_density_fitting_integral_source(source);
    if (plan_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && runtime::active_device_resource_ledger)
      throw std::bad_alloc();
    if (plan_status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(detail.empty() ? "CUDA density-fitting source plan creation failed"
                                              : detail);
    }
  } else {
    const generativeqc_status status =
        planning_budget != 0
            ? create_cuda_density_fitting_jk_plan_tiled(
                  device_id, 1, data.raw.nbf, data.raw.naux, data.raw.metric, data.raw.three_center,
                  options.density_fitting_relative_threshold, auxiliary_tile, ao_pair_tile,
                  &raw_plan, diagnostics, detail, automatic_rhf_rank)
            : create_cuda_density_fitting_jk_plan(
                  device_id, 1, data.raw.nbf, data.raw.naux, data.raw.metric, data.raw.three_center,
                  options.density_fitting_relative_threshold, 0, &raw_plan, diagnostics, detail,
                  automatic_rhf_rank);
    if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && runtime::active_device_resource_ledger)
      throw std::bad_alloc();
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(detail.empty() ? "CUDA density-fitting plan creation failed"
                                              : detail);
    }
  }
  // Keep the raw plan owned while copying optional diagnostics; an allocation
  // failure in that copy must still release all CUDA resources.
  CudaDensityFittingPlanPtr owned_plan(raw_plan, &destroy_cuda_density_fitting_jk_plan);
  reserve_cuda_df_diis(owned_plan.get(), data.raw.nbf, options, data.resolved_budget, diagnostics);
  if (data.df_gradient_orbital && data.df_gradient_auxiliary)
    bind_cuda_density_fitting_response_source(owned_plan.get(), *data.df_gradient_orbital,
                                              *data.df_gradient_auxiliary, data.raw.three_center);
  set_cuda_density_fitting_scf_value_budget(owned_plan.get(), planning_budget);
  if (output_diagnostics != nullptr) {
    *output_diagnostics = diagnostics;
  }
  return owned_plan;
}

ScfResult run_cuda_independent_fock_strategy(const core::System& system,
                                             const core::System* auxiliary,
                                             const ScfOptions& options, int device_id,
                                             const std::vector<double>* initial_density) {
  const auto strategy = fock_strategy_for_execution(options);
  if (strategy.backend != FockBackend::Cuda)
    throw std::invalid_argument("CUDA Fock entry requires a CUDA strategy");
  const PreparedFockPlan plan(system, auxiliary, strategy, device_id,
                              options.density_fitting_memory_budget_bytes);
  return run_prepared_fock_strategy(plan, options, initial_density);
}

CudaDensityFittingPlanPtr make_cuda_density_fitting_batch_plan(
    std::vector<DensityFittingScfData>& data, const ScfOptions& options, int device_id,
    std::size_t occupied, bool unrestricted,
    std::vector<CudaDensityFittingMetricDiagnostic>* output_diagnostics = nullptr,
    const std::vector<core::System>* orbital_systems = nullptr,
    const std::vector<core::System>* auxiliary_systems = nullptr) {
  std::size_t automatic_rhf_rank = unrestricted ? 0 : occupied;
  if (data.empty()) {
    throw std::invalid_argument("CUDA density-fitting batch cannot be empty");
  }
  const auto& resolved = data.front().resolved_budget;
  const auto& planning_budget = resolved.value_bytes;
  if (std::any_of(data.begin(), data.end(),
                  [&](const auto& item) { return item.resolved_budget != resolved; }))
    throw std::invalid_argument("CUDA density-fitting batch has mixed resource-policy identity");
  const std::size_t nbf = data.front().raw.nbf;
  const std::size_t naux = data.front().raw.naux;
  std::vector<double> metrics;
  std::vector<double> three_center;
  std::vector<CudaDensityFittingMetricDiagnostic> diagnostics;
  const bool packed = df_packed_pairs(requested_df_pair_storage());
  if (packed && (!orbital_systems || !auxiliary_systems || orbital_systems->size() != data.size() ||
                 auxiliary_systems->size() != data.size()))
    throw std::invalid_argument(
        "packed DF batch values require matching physical integral sources");
  if ((planning_budget != 0 || packed) && orbital_systems != nullptr &&
      auxiliary_systems != nullptr && orbital_systems->size() == data.size() &&
      auxiliary_systems->size() == data.size()) {
    CudaDensityFittingIntegralSource* source = nullptr;
    std::size_t source_nbf = 0;
    std::size_t source_naux = 0;
    std::string source_detail;
    const generativeqc_status source_status = create_cuda_density_fitting_integral_source(
        device_id, *orbital_systems, *auxiliary_systems, &source, metrics, source_nbf, source_naux,
        source_detail);
    if (source_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
        runtime::active_device_resource_ledger)
      throw std::bad_alloc();
    if (source_status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(source_detail.empty() ? "CUDA DF source preparation failed"
                                                     : source_detail);
    }
    DensityFittingTilePlan tile_plan;
    std::optional<std::size_t> metric_workspace;
    try {
      auto source_plan = plan_cuda_rhf_source_tiles(
          data, options, nbf, naux, occupied,
          cuda_density_fitting_integral_source_device_bytes(source), automatic_rhf_rank, device_id);
      tile_plan = source_plan.tiles;
      metric_workspace = source_plan.metric_workspace;
#if GENERATIVEQC_HAS_CUDA
      // Reuse is currently qualified for one physical system. Batched source
      // layout/primitive offsets retain the existing independently tested path.
      if (data.size() == 1 && tile_plan.stores_full_three_center &&
          df_packed_pairs(tile_plan.value_storage.pairs) &&
          planning_budget > tile_plan.peak_workspace_bytes) {
        const auto remaining = planning_budget - tile_plan.peak_workspace_bytes;
        const auto prepared = try_prepare_cuda_df_md_raw_source(
            source, orbital_systems->front(), auxiliary_systems->front(), remaining, remaining,
            source_detail);
        if (prepared != GENERATIVEQC_STATUS_SUCCESS)
          throw generativeqc::Error(prepared, source_detail);
      }
#endif
    } catch (...) {
      destroy_cuda_density_fitting_integral_source(source);
      throw;
    }
    CudaDensityFittingJkPlan* raw_plan = nullptr;
    std::string detail;
    const generativeqc_status plan_status = create_cuda_density_fitting_jk_plan_from_source(
        device_id, &source, data.size(), source_nbf, source_naux, metrics,
        options.density_fitting_relative_threshold, tile_plan.auxiliary_tile,
        tile_plan.ao_pair_tile, &raw_plan, diagnostics, detail, tile_plan.stores_full_three_center,
        tile_plan.value_storage, tile_plan.automatic_rhf_rank, metric_workspace);
    destroy_cuda_density_fitting_integral_source(source);
    if (plan_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && runtime::active_device_resource_ledger)
      throw std::bad_alloc();
    if (plan_status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(detail.empty() ? "CUDA DF source plan creation failed" : detail);
    }
    CudaDensityFittingPlanPtr owned_plan(raw_plan, &destroy_cuda_density_fitting_jk_plan);
    reserve_cuda_df_diis(owned_plan.get(), nbf, options, resolved, diagnostics);
    set_cuda_density_fitting_scf_value_budget(owned_plan.get(), planning_budget);
    if (output_diagnostics != nullptr) *output_diagnostics = diagnostics;
    return owned_plan;
  }
  std::size_t metric_size = naux * naux;
  std::size_t tensor_size = nbf * nbf * naux;
  metrics.reserve(data.size() * metric_size);
  three_center.reserve(data.size() * tensor_size);
  for (const DensityFittingScfData& item : data) {
    if (item.raw.nbf != nbf || item.raw.naux != naux || item.raw.metric.size() != metric_size ||
        item.raw.three_center.size() != tensor_size) {
      throw std::invalid_argument(
          "CUDA density-fitting bucket has incompatible auxiliary dimensions");
    }
    metrics.insert(metrics.end(), item.raw.metric.begin(), item.raw.metric.end());
    three_center.insert(three_center.end(), item.raw.three_center.begin(),
                        item.raw.three_center.end());
  }
  CudaDensityFittingJkPlan* raw_plan = nullptr;
  std::string detail;
  std::size_t auxiliary_tile = 0;
  std::size_t ao_pair_tile = 0;
  if (planning_budget != 0) {
    const DensityFittingTilePlan tile_plan = plan_cuda_density_fitting_tiles(
        data.size(), nbf, naux, std::max<std::size_t>(occupied, 1), planning_budget, 0, false,
        options.diis_history, automatic_rhf_rank);
    auxiliary_tile = tile_plan.auxiliary_tile;
    ao_pair_tile = tile_plan.ao_pair_tile;
    automatic_rhf_rank = tile_plan.automatic_rhf_rank;
  }
  const generativeqc_status status =
      planning_budget != 0 ? create_cuda_density_fitting_jk_plan_tiled(
                                 device_id, data.size(), nbf, naux, metrics, three_center,
                                 options.density_fitting_relative_threshold, auxiliary_tile,
                                 ao_pair_tile, &raw_plan, diagnostics, detail, automatic_rhf_rank)
                           : create_cuda_density_fitting_jk_plan(
                                 device_id, data.size(), nbf, naux, metrics, three_center,
                                 options.density_fitting_relative_threshold, 0, &raw_plan,
                                 diagnostics, detail, automatic_rhf_rank);
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && runtime::active_device_resource_ledger)
    throw std::bad_alloc();
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error(detail.empty() ? "CUDA density-fitting batch plan creation failed"
                                            : detail);
  }
  // Keep the raw plan owned while copying optional diagnostics; an allocation
  // failure in that copy must still release all CUDA resources.
  CudaDensityFittingPlanPtr owned_plan(raw_plan, &destroy_cuda_density_fitting_jk_plan);
  reserve_cuda_df_diis(owned_plan.get(), nbf, options, resolved, diagnostics);
  if (data.size() == 1 && data[0].df_gradient_orbital && data[0].df_gradient_auxiliary)
    bind_cuda_density_fitting_response_source(owned_plan.get(), *data[0].df_gradient_orbital,
                                              *data[0].df_gradient_auxiliary,
                                              data[0].raw.three_center);
  set_cuda_density_fitting_scf_value_budget(owned_plan.get(), planning_budget);
  if (output_diagnostics != nullptr) {
    *output_diagnostics = diagnostics;
  }
  return owned_plan;
}

core::System density_fitting_auxiliary_for_geometry(
    const std::optional<core::System>& auxiliary_template, const core::System& system) {
  if (!auxiliary_template.has_value()) return system;
  core::System auxiliary = *auxiliary_template;
  auxiliary.atoms = system.atoms;
  auxiliary.charge = system.charge;
  auxiliary.multiplicity = system.multiplicity;
  auxiliary.electron_count = system.electron_count;
  return auxiliary;
}

/**
 * Prepare CUDA DF data for a fleet while isolating failures to individual
 * systems. Raw metric/three-center tensors are generated in homogeneous
 * batches; one-electron tensors remain per-system because their public AO
 * representations may differ even when Cartesian dimensions match.
 */
std::vector<std::optional<DensityFittingScfData>> prepare_cuda_density_fitting_batch(
    const std::vector<core::System>& systems, const std::optional<core::System>& auxiliary_template,
    double relative_threshold, std::size_t output_budget_bytes, int device_id,
    std::vector<generativeqc_status>& statuses, bool include_derivatives,
    unsigned diis_history = 0U) {
  const auto pair_storage_request = requested_df_pair_storage_request();
  const auto pair_storage = requested_df_pair_storage();
  const std::size_t count = systems.size();
  statuses.assign(count, GENERATIVEQC_STATUS_INTERNAL_ERROR);
  std::vector<std::optional<DensityFittingScfData>> prepared(count);
  if (systems.empty()) return prepared;
  DfBudgetWorkload workload{0U, 0U, 0U, count, diis_history, include_derivatives};
  for (const auto& system : systems) {
    workload.nbf = std::max(workload.nbf, molecule::ao_count(system));
    const auto& auxiliary_for_size = auxiliary_template ? *auxiliary_template : system;
    workload.naux = std::max(workload.naux, molecule::ao_count(auxiliary_for_size));
    workload.atoms = std::max(workload.atoms, system.atoms.size());
  }
  DfResolvedBudget resolved;
  try {
    resolved = resolve_df_budget_for_workload(workload, device_id, output_budget_bytes);
  } catch (const std::bad_alloc&) {
    statuses.assign(count, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    return prepared;
  }
  trace_df_resolved_budget(resolved);
  const bool source_values = resolved.value_bytes != 0U || df_packed_pairs(pair_storage);
  std::vector<DfPreparationStorage> storage(count);
  std::size_t retained_host_bytes = 0;
  if (resolved.total_bytes != 0U) {
    // All auxiliary geometry copies and preparation descriptors precede the
    // first chunk. Reserve their metadata before allocating those owners.
    for (std::size_t source = 0; source < count; ++source) {
      storage[source] = df_preparation_storage_for_system(
          systems[source], auxiliary_template ? *auxiliary_template : systems[source],
          include_derivatives);
      if (retained_host_bytes > resolved.total_bytes ||
          storage[source].metadata_bytes > resolved.total_bytes - retained_host_bytes) {
        statuses.assign(count, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        return prepared;
      }
      retained_host_bytes += storage[source].metadata_bytes;
    }
  }
  std::vector<core::System> auxiliaries(count);
  std::vector<bool> auxiliary_valid(count, false);

  for (std::size_t source = 0; source < count; ++source) {
    try {
      auxiliaries[source] =
          density_fitting_auxiliary_for_geometry(auxiliary_template, systems[source]);
      auxiliary_valid[source] = true;
    } catch (const std::bad_alloc&) {
      statuses[source] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument&) {
      statuses[source] = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    } catch (...) {
      statuses[source] = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
  }

  // Partition by Cartesian dimensions and atom count. This keeps the batch
  // kernel's packed strides valid while allowing ragged fleets to proceed.
  std::vector<std::vector<std::size_t>> groups;
  for (std::size_t source = 0; source < count; ++source) {
    if (!auxiliary_valid[source]) continue;
    const std::size_t orbital_count = molecule::cartesian_ao_count(systems[source]);
    const std::size_t auxiliary_count = molecule::cartesian_ao_count(auxiliaries[source]);
    const std::size_t atom_count = systems[source].atoms.size();
    bool placed = false;
    for (auto& group : groups) {
      const std::size_t representative = group.front();
      if (molecule::cartesian_ao_count(systems[representative]) == orbital_count &&
          molecule::cartesian_ao_count(auxiliaries[representative]) == auxiliary_count &&
          systems[representative].atoms.size() == atom_count) {
        group.push_back(source);
        placed = true;
        break;
      }
    }
    if (!placed) groups.push_back({source});
  }

  const auto retain = [&](std::size_t source) {
    if (resolved.total_bytes != 0U) retained_host_bytes += storage[source].retained_bytes;
  };
  for (const auto& group : groups) {
    // The current chunk's Cartesian/public copies coexist with all earlier
    // prepared items. Account each topology independently even within a group
    // of equal Cartesian dimensions, and preserve per-item failure isolation.
    for (std::size_t chunk_begin = 0; chunk_begin < group.size();) {
      std::size_t chunk_end = group.size();
      if (resolved.total_bytes != 0U) {
        chunk_end = chunk_begin;
        if (retained_host_bytes > resolved.total_bytes) {
          statuses[group[chunk_begin++]] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
          continue;
        }
        std::size_t available = resolved.total_bytes - retained_host_bytes;
        while (chunk_end < group.size() && storage[group[chunk_end]].peak_bytes <= available) {
          available -= storage[group[chunk_end]].peak_bytes;
          ++chunk_end;
        }
        if (chunk_end == chunk_begin) {
          statuses[group[chunk_begin++]] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
          continue;
        }
      }
      const auto first_slot = chunk_begin;
      chunk_begin = chunk_end;
      std::vector<core::System> orbital_chunk;
      std::vector<core::System> auxiliary_chunk;
      orbital_chunk.reserve(chunk_end - first_slot);
      if (!source_values) {
        auxiliary_chunk.reserve(chunk_end - first_slot);
      }
      for (std::size_t slot = first_slot; slot < chunk_end; ++slot) {
        orbital_chunk.push_back(systems[group[slot]]);
        if (!source_values) {
          auxiliary_chunk.push_back(auxiliaries[group[slot]]);
        }
      }
      std::vector<integrals::DensityFittingIntegralData> raw_batch;
      std::vector<integrals::IntegralData> one_electron_batch;
      std::string detail;
      // Source plans generate their own dense panels or packed resident rows.
      // A complete host raw batch would defeat both bounded preparation and
      // direct packing. Only one-electron response data is prepared here.
      const generativeqc_status batch_status =
          !source_values ? build_cuda_density_fitting_integrals_batch(
                               device_id, orbital_chunk, auxiliary_chunk, raw_batch, detail,
                               resolved.total_bytes, false)
                         : GENERATIVEQC_STATUS_SUCCESS;
      const generativeqc_status one_electron_batch_status =
          batch_status == GENERATIVEQC_STATUS_SUCCESS
              ? build_cuda_one_electron_integrals_batch(device_id, orbital_chunk,
                                                        one_electron_batch, detail, false,
                                                        include_derivatives)
              : batch_status;
      if (batch_status == GENERATIVEQC_STATUS_SUCCESS &&
          one_electron_batch_status == GENERATIVEQC_STATUS_SUCCESS &&
          (source_values || raw_batch.size() == orbital_chunk.size()) &&
          one_electron_batch.size() == orbital_chunk.size()) {
        for (std::size_t slot = first_slot; slot < chunk_end; ++slot) {
          const std::size_t local = slot - first_slot;
          const std::size_t source = group[slot];
          try {
            integrals::IntegralData one_electron =
                integrals::transform_integrals(one_electron_batch[local], systems[source]);
            integrals::DensityFittingIntegralData raw;
            if (source_values) {
              raw.nbf = molecule::ao_count(systems[source]);
              raw.naux = molecule::ao_count(auxiliaries[source]);
              raw.ncoord = systems[source].atoms.size() * 3U;
            } else {
              raw = integrals::transform_density_fitting_integrals(
                  raw_batch[local], systems[source], auxiliaries[source]);
            }
            prepared[source] =
                source_values
                    ? assemble_density_fitting_metadata(std::move(one_electron), std::move(raw),
                                                        relative_threshold)
                    : assemble_density_fitting_data(std::move(one_electron), std::move(raw),
                                                    relative_threshold, false);
            prepared[source]->resolved_budget = resolved;
            retain(source);
          } catch (const std::bad_alloc&) {
            statuses[source] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
          } catch (const std::invalid_argument&) {
            statuses[source] = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
          } catch (...) {
            statuses[source] = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
          }
          one_electron_batch[local] = {};
        }
        continue;
      }

      // Failed exporters may have left partial outputs. Release those arrays
      // before the singleton retries so they do not add a second chunk peak.
      one_electron_batch.clear();
      raw_batch.clear();
      // A chunk-level launch can fail for resource or topology reasons. Retry
      // each item independently so one bad system never poisons its neighbors.
      for (std::size_t slot = first_slot; slot < chunk_end; ++slot) {
        const std::size_t source = group[slot];
        if (source_values) {
          // Retry through the bounded batch API with one item.  The legacy
          // single-system entry point may allocate an unbounded derivative
          // result, so it cannot be used here; a one-item batch preserves the
          // output-budget contract while isolating a bad neighbor.
          try {
            std::vector<core::System> single_orbital{systems[source]};
            std::vector<core::System> single_auxiliary{auxiliaries[source]};
            std::vector<integrals::DensityFittingIntegralData> single_raw;
            std::vector<integrals::IntegralData> single_one_electron;
            std::string retry_detail;
            const generativeqc_status retry_raw_status =
                !source_values ? build_cuda_density_fitting_integrals_batch(
                                     device_id, single_orbital, single_auxiliary, single_raw,
                                     retry_detail, resolved.total_bytes, false)
                               : GENERATIVEQC_STATUS_SUCCESS;
            const generativeqc_status retry_one_electron_status =
                retry_raw_status == GENERATIVEQC_STATUS_SUCCESS
                    ? build_cuda_one_electron_integrals_batch(device_id, single_orbital,
                                                              single_one_electron, retry_detail,
                                                              false, include_derivatives)
                    : retry_raw_status;
            if (retry_raw_status == GENERATIVEQC_STATUS_SUCCESS &&
                retry_one_electron_status == GENERATIVEQC_STATUS_SUCCESS &&
                (source_values || single_raw.size() == 1U) && single_one_electron.size() == 1U) {
              integrals::IntegralData one_electron =
                  integrals::transform_integrals(single_one_electron.front(), systems[source]);
              integrals::DensityFittingIntegralData raw;
              if (source_values) {
                raw.nbf = molecule::ao_count(systems[source]);
                raw.naux = molecule::ao_count(auxiliaries[source]);
                raw.ncoord = systems[source].atoms.size() * 3U;
              } else {
                raw = integrals::transform_density_fitting_integrals(
                    single_raw.front(), systems[source], auxiliaries[source]);
              }
              prepared[source] =
                  source_values
                      ? assemble_density_fitting_metadata(std::move(one_electron), std::move(raw),
                                                          relative_threshold)
                      : assemble_density_fitting_data(std::move(one_electron), std::move(raw),
                                                      relative_threshold, false);
              prepared[source]->resolved_budget = resolved;
              retain(source);
              continue;
            }
            statuses[source] = retry_raw_status != GENERATIVEQC_STATUS_SUCCESS
                                   ? retry_raw_status
                                   : retry_one_electron_status;
          } catch (const std::bad_alloc&) {
            statuses[source] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
          } catch (const std::invalid_argument&) {
            statuses[source] = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
          } catch (...) {
            statuses[source] = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
          }
          continue;
        }
        try {
          integrals::DensityFittingIntegralData cartesian;
          std::string item_detail;
          const generativeqc_status item_status = build_cuda_density_fitting_integrals(
              device_id, systems[source], auxiliaries[source], cartesian, item_detail, false);
          if (item_status != GENERATIVEQC_STATUS_SUCCESS) {
            statuses[source] = item_status;
            continue;
          }
          integrals::IntegralData cartesian_one_electron;
          const generativeqc_status one_electron_status =
              build_cuda_one_electron_integrals(device_id, systems[source], cartesian_one_electron,
                                                item_detail, false, include_derivatives);
          if (one_electron_status != GENERATIVEQC_STATUS_SUCCESS) {
            statuses[source] = one_electron_status;
            continue;
          }
          integrals::IntegralData one_electron =
              integrals::transform_integrals(cartesian_one_electron, systems[source]);
          integrals::DensityFittingIntegralData raw =
              integrals::transform_density_fitting_integrals(cartesian, systems[source],
                                                             auxiliaries[source]);
          prepared[source] =
              source_values ? assemble_density_fitting_metadata(std::move(one_electron),
                                                                std::move(raw), relative_threshold)
                            : assemble_density_fitting_data(std::move(one_electron), std::move(raw),
                                                            relative_threshold, false);
          prepared[source]->resolved_budget = resolved;
        } catch (const std::bad_alloc&) {
          statuses[source] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        } catch (const std::invalid_argument&) {
          statuses[source] = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        } catch (...) {
          statuses[source] = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
        }
      }
    }
  }
  for (std::size_t source = 0; source < count; ++source) {
    if (!prepared[source]) continue;
    prepared[source]->value_storage_request = pair_storage_request;
    prepared[source]->value_storage = pair_storage;
    if (!include_derivatives) continue;
    try {
      bind_generated_one_electron(*prepared[source], systems[source], device_id);
      bind_generated_df(*prepared[source], systems[source], auxiliaries[source], device_id);
    } catch (const std::bad_alloc&) {
      prepared[source].reset();
      statuses[source] = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
  }
  return prepared;
}

ScfResult run_rhf_density_fitting_cuda_impl(
    const core::System& system, const core::System& auxiliary_system, const ScfOptions& options,
    int device_id, const std::vector<double>* initial_density,
    initial_guess::OverlapOrthogonalizer* overlap_cache,
    initial_guess::PreliminaryDiagnostic* seed_diagnostic = nullptr) {
  host_trace::Region endpoint_trace("run_rhf_density_fitting_cuda_impl");
  reject_cuda_df_preliminary_guess(options);
  if (options.hooks || options.strict_initial_density)
    throw std::invalid_argument("SCF proposal callbacks require the CPU reference backend");

  DensityFittingScfData data = prepare_density_fitting_data(
      system, auxiliary_system, options.density_fitting_relative_threshold, device_id,
      options.density_fitting_memory_budget_bytes, options.compute_forces, options.diis_history);
  const std::size_t n = data.one_electron.nbf;
  const std::size_t occupied = static_cast<std::size_t>(system.electron_count / 2);
  if (occupied > n) {
    throw std::runtime_error("basis has fewer orbitals than occupied electron pairs");
  }
  const CudaDensityFittingPlanPtr plan = make_cuda_density_fitting_plan(
      data, options, device_id, occupied, false, nullptr, &system, &auxiliary_system);
  const auto eigen = df_setup_eigen(plan.get());
  const Matrix orthogonalizer = initial_guess::prepare_overlap_orthogonalizer(
      system, data.one_electron.overlap, n, overlap_cache, eigen);
  std::optional<EigenResult> initial_orbitals;
  initial_guess::PreliminaryDiagnostic diagnostic;
  auto candidate = prepare_df_huckel_density(
      system, data, options, initial_density, diagnostic, eigen,
      runtime::add_capacity(cuda_density_fitting_seed_host_numeric_bytes(plan.get()),
                            runtime::add_capacity(df_seed_retained_capacity(data),
                                                  runtime::vector_bytes(orthogonalizer))));
  if (seed_diagnostic) *seed_diagnostic = diagnostic;
  // Accepted cold seeds are already strictly admitted; warm normalization
  // would change the validated candidate and invalidate its provenance.
  Matrix density = candidate ? std::move(*candidate)
                             : prepare_initial_density(system, data.one_electron, orthogonalizer,
                                                       occupied, initial_density, initial_orbitals,
                                                       df_initial_orbital_request(), eigen);
  // Device SCF consumes D/X/S; fallback computes its own first Fock frame.
  EigenResult orbitals = std::move(initial_orbitals).value_or(EigenResult{});
  ScfResult result;
  result.initial_density_used = initial_density != nullptr;
  result.preliminary_guess = diagnostic;

  if (data.resolved_budget.value_bytes != 0U) {
    discard_density_fitting_tensor_storage(data);
  }

  // Prefer the fully device-resident SCF loop.  It keeps the DF density,
  // Fock assembly, eigensolve, and convergence reductions on the plan stream;
  // the legacy host-orchestrated loop below remains a correctness-preserving
  // fallback for provider/workspace limitations or slow non-convergence.
  {
    std::vector<double> device_final_density;
    std::vector<CudaDensityFittingDeviceScfItem> device_records;
    std::string detail;
    const bool qualified_standard_owner =
        system.ecp_terms.empty() &&
        std::none_of(system.atoms.begin(), system.atoms.end(),
                     [](const auto& atom) { return atom.ecp_core != 0; });
    const bool orbital_convergence = cuda_df_orbital_convergence(options, qualified_standard_owner);
    const generativeqc_status device_status = host_trace::call("device_scf_submission_wait", [&] {
      return run_cuda_density_fitting_rhf_device_scf(
          plan.get(), data.one_electron.hcore, orthogonalizer, density,
          {static_cast<std::int32_t>(occupied)}, {data.one_electron.nuclear_repulsion},
          options.max_iterations, options.energy_tolerance, options.density_tolerance,
          device_final_density, device_records, detail, data.one_electron.overlap,
          cuda_df_iteration_diis_history(options),
          !options.export_physical_reference && qualified_standard_owner, orbital_convergence);
    });
    runtime::df_progress::number("compact_dispatch_status", device_status);
    if (device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == 1)
      result.fock_builds += device_records.front().fock_builds;
    else
      result.preliminary_guess.work_counters_complete = false;
    // A resource rejection must not trigger an undisclosed host SCF retry.
    if (device_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
    if (device_status == GENERATIVEQC_STATUS_CUDA_ERROR)
      throw generativeqc::Error(device_status, detail);
    if (device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == 1 &&
        device_records.front().converged) {
      density = std::move(device_final_density);
      result.iterations = device_records.front().iterations;
      result.energy = device_records.front().energy;
      result.energy_change = device_records.front().energy_change;
      result.density_rms = device_records.front().density_rms;
      result.converged = true;
      finalize_density_fitting_rhf(
          data, orthogonalizer, occupied, density, options, result, plan.get(), 0, true,
          system.ecp_terms.empty() &&
              std::none_of(system.atoms.begin(), system.atoms.end(),
                           [](const auto& atom) { return atom.ecp_core != 0; }));
      return result;
    }
    if (!options.density_fitting_host_retry) {
      if (device_status != GENERATIVEQC_STATUS_SUCCESS || device_records.size() != 1)
        throw std::runtime_error(detail.empty() ? "CUDA DF preliminary SCF refused" : detail);
      result.iterations = device_records.front().iterations;
      result.energy = device_records.front().energy;
      result.energy_change = device_records.front().energy_change;
      result.density_rms = device_records.front().density_rms;
      return result;
    }
  }
  host_trace::Region retry_trace("diis_retry");
  runtime::df_progress::label("seed_generation", "original_caller_density");
  Diis diis(options.diis_history, true);
  double previous_energy = std::numeric_limits<double>::infinity();
  for (unsigned iteration = 1; iteration <= options.max_iterations; ++iteration) {
    host_trace::Region retry_iteration("diis_retry_iteration");
    runtime::df_progress::number("iteration", iteration);
    std::vector<double> coulomb;
    std::vector<double> exchange;
    std::string detail;
    const generativeqc_status status =
        execute_cuda_density_fitting_rhf_jk(plan.get(), density, coulomb, exchange, detail);
    ++result.fock_builds;
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw generativeqc::Error(status,
                                detail.empty() ? "CUDA density-fitting RHF J/K failed" : detail);
    }
    Matrix fock = data.one_electron.hcore;
    for (std::size_t element = 0; element < fock.size(); ++element) {
      fock[element] += coulomb[element] - 0.5 * exchange[element];
    }
    preserve_fock_symmetry(fock, n);
    const double energy = electronic_energy(density, data.one_electron.hcore, fock) +
                          data.one_electron.nuclear_repulsion;
    const Matrix residual =
        n >= 16 ? solver::cpu_commutator_residual(fock, density, data.one_electron.overlap, n)
                : commutator_residual(fock, density, data.one_electron.overlap, n);
    const Matrix effective_fock = diis.update(fock, residual);
    orbitals = host_trace::with_reason(host_trace::EigenReason::fallback, [&] {
      return iteration_df_eigen(effective_fock, data.one_electron.overlap, orthogonalizer, n,
                                plan.get());
    });
    Matrix next_density = density_from_orbitals(orbitals.vectors, n, occupied);
    result.iterations = iteration;
    result.energy = energy;
    result.energy_change = std::isfinite(previous_energy) ? std::abs(energy - previous_energy)
                                                          : std::numeric_limits<double>::infinity();
    result.density_rms = density_rms(next_density, density);
    if (iteration > 1 && result.energy_change < options.energy_tolerance &&
        result.density_rms < options.density_tolerance) {
      density = std::move(next_density);
      result.converged = true;
      break;
    }
    previous_energy = energy;
    density = std::move(next_density);
  }
  retry_trace.finish();
  if (!result.converged) return result;
  // A host retry has no published compact eigenframe. Strict finalization
  // rebuilds the physical F[D] on the prepared provider and validates the
  // common energy/force state before constructing its weighted density.
  finalize_density_fitting_rhf(data, orthogonalizer, occupied, density, options, result,
                               plan.get());
  return result;
}

ScfResult run_uhf_density_fitting_cuda_impl(const core::System& system,
                                            const core::System& auxiliary_system,
                                            const ScfOptions& options, int device_id,
                                            const std::vector<double>* initial_density,
                                            initial_guess::OverlapOrthogonalizer* overlap_cache) {
  host_trace::Region endpoint_trace("run_uhf_density_fitting_cuda_impl");
  cuda_execution::require_cuda_df_spin_domain(system, FockSpin::Unrestricted);
  reject_cuda_df_preliminary_guess(options);
  if (options.hooks || options.strict_initial_density)
    throw std::invalid_argument("SCF proposal callbacks require the CPU reference backend");

  DensityFittingScfData data = prepare_density_fitting_data(
      system, auxiliary_system, options.density_fitting_relative_threshold, device_id,
      options.density_fitting_memory_budget_bytes, options.compute_forces, options.diis_history);
  const std::size_t n = data.one_electron.nbf;
  const auto [alpha_occupied, beta_occupied] = spin_occupations(system);
  if (alpha_occupied > n || beta_occupied > n) {
    throw std::runtime_error("basis has fewer orbitals than required UHF spin occupations");
  }
  const CudaDensityFittingPlanPtr plan = make_cuda_density_fitting_plan(
      data, options, device_id, std::max(alpha_occupied, beta_occupied), true, nullptr, &system,
      &auxiliary_system);
  const auto eigen = df_setup_eigen(plan.get());
  const Matrix orthogonalizer = initial_guess::prepare_overlap_orthogonalizer(
      system, data.one_electron.overlap, n, overlap_cache, eigen);
  std::optional<EigenResult> initial_alpha, initial_beta;
  auto [alpha_density, beta_density] = prepare_initial_uhf_density(
      data.one_electron, orthogonalizer, alpha_occupied, beta_occupied, initial_density,
      initial_alpha, initial_beta, df_initial_orbital_request(), eigen);
  EigenResult alpha_orbitals = std::move(initial_alpha).value_or(EigenResult{});
  EigenResult beta_orbitals = std::move(initial_beta).value_or(EigenResult{});
  ScfResult result;
  result.initial_density_used = initial_density != nullptr;

  if (data.resolved_budget.value_bytes != 0U) {
    discard_density_fitting_tensor_storage(data);
  }
  {
    std::vector<double> device_final_alpha;
    std::vector<double> device_final_beta;
    std::vector<CudaDensityFittingDeviceScfItem> device_records;
    std::string detail;
    const generativeqc_status device_status = host_trace::call("device_scf_submission_wait", [&] {
      return run_cuda_density_fitting_uhf_device_scf(
          plan.get(), data.one_electron.hcore, orthogonalizer, alpha_density, beta_density,
          {static_cast<std::int32_t>(alpha_occupied)}, {static_cast<std::int32_t>(beta_occupied)},
          {data.one_electron.nuclear_repulsion}, options.max_iterations, options.energy_tolerance,
          options.density_tolerance, device_final_alpha, device_final_beta, device_records, detail,
          data.one_electron.overlap, cuda_df_iteration_diis_history(options));
    });
    runtime::df_progress::number("compact_dispatch_status", device_status);
    // A resource rejection must not trigger an undisclosed host SCF retry.
    if (device_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
    if (device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == 1)
      result.fock_builds += device_records.front().fock_builds;
    else
      result.preliminary_guess.work_counters_complete = false;
    if (device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == 1 &&
        device_records.front().converged) {
      alpha_density = std::move(device_final_alpha);
      beta_density = std::move(device_final_beta);
      result.iterations = device_records.front().iterations;
      result.energy = device_records.front().energy;
      result.energy_change = device_records.front().energy_change;
      result.density_rms = device_records.front().density_rms;
      result.converged = true;
      finalize_density_fitting_uhf(data, orthogonalizer, alpha_occupied, beta_occupied,
                                   alpha_density, beta_density, options, result, plan.get(), 0,
                                   true);
      return result;
    }
  }
  host_trace::Region retry_trace("diis_retry");
  runtime::df_progress::label("seed_generation", "original_caller_density");
  Diis diis(options.diis_history, true);
  double previous_energy = std::numeric_limits<double>::infinity();
  for (unsigned iteration = 1; iteration <= options.max_iterations; ++iteration) {
    host_trace::Region retry_iteration("diis_retry_iteration");
    runtime::df_progress::number("iteration", iteration);
    std::vector<double> coulomb;
    std::vector<double> alpha_exchange;
    std::vector<double> beta_exchange;
    std::string detail;
    const generativeqc_status status = execute_cuda_density_fitting_uhf_jk(
        plan.get(), alpha_density, beta_density, coulomb, alpha_exchange, beta_exchange, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(detail.empty() ? "CUDA density-fitting UHF J/K failed" : detail);
    }
    ++result.fock_builds;
    Matrix alpha_fock = data.one_electron.hcore;
    Matrix beta_fock = data.one_electron.hcore;
    for (std::size_t element = 0; element < alpha_fock.size(); ++element) {
      alpha_fock[element] += coulomb[element] - alpha_exchange[element];
      beta_fock[element] += coulomb[element] - beta_exchange[element];
    }
    preserve_fock_symmetry(alpha_fock, n);
    preserve_fock_symmetry(beta_fock, n);
    const double energy = uhf_electronic_energy(alpha_density, beta_density,
                                                data.one_electron.hcore, alpha_fock, beta_fock) +
                          data.one_electron.nuclear_repulsion;
    const Matrix alpha_residual =
        n >= 16 ? solver::cpu_commutator_residual(alpha_fock, alpha_density,
                                                  data.one_electron.overlap, n)
                : commutator_residual(alpha_fock, alpha_density, data.one_electron.overlap, n);
    const Matrix beta_residual =
        n >= 16
            ? solver::cpu_commutator_residual(beta_fock, beta_density, data.one_electron.overlap, n)
            : commutator_residual(beta_fock, beta_density, data.one_electron.overlap, n);
    const Matrix effective_joined =
        diis.update(concatenate(alpha_fock, beta_fock), concatenate(alpha_residual, beta_residual));
    std::tie(alpha_fock, beta_fock) = split_spin_matrices(effective_joined, n * n);
    alpha_orbitals = host_trace::with_reason(host_trace::EigenReason::fallback, [&] {
      return iteration_df_eigen(alpha_fock, data.one_electron.overlap, orthogonalizer, n,
                                plan.get());
    });
    beta_orbitals = host_trace::with_reason(host_trace::EigenReason::fallback, [&] {
      return iteration_df_eigen(beta_fock, data.one_electron.overlap, orthogonalizer, n,
                                plan.get());
    });
    Matrix next_alpha = density_from_orbitals(alpha_orbitals.vectors, n, alpha_occupied, 1.0);
    Matrix next_beta = density_from_orbitals(beta_orbitals.vectors, n, beta_occupied, 1.0);
    result.iterations = iteration;
    result.energy = energy;
    result.energy_change = std::isfinite(previous_energy) ? std::abs(energy - previous_energy)
                                                          : std::numeric_limits<double>::infinity();
    result.density_rms =
        density_rms(concatenate(next_alpha, next_beta), concatenate(alpha_density, beta_density));
    if (iteration > 1 && result.energy_change < options.energy_tolerance &&
        result.density_rms < options.density_tolerance) {
      alpha_density = std::move(next_alpha);
      beta_density = std::move(next_beta);
      result.converged = true;
      break;
    }
    previous_energy = energy;
    alpha_density = std::move(next_alpha);
    beta_density = std::move(next_beta);
  }
  retry_trace.finish();
  if (!result.converged) return result;
  finalize_density_fitting_uhf(data, orthogonalizer, alpha_occupied, beta_occupied, alpha_density,
                               beta_density, options, result, plan.get());
  return result;
}

std::vector<RhfBucketItem> run_rhf_density_fitting_cuda_bucket_impl(
    const std::vector<core::System>& systems, const std::optional<core::System>& auxiliary_template,
    const ScfOptions& options, const std::vector<const std::vector<double>*>& initial_densities,
    int device_id, std::vector<CudaDensityFittingMetricDiagnostic>* output_diagnostics,
    CudaDensityFittingJkPlan** cached_plan,
    std::vector<std::optional<DensityFittingScfData>>* prepared_cache,
    const std::vector<initial_guess::OverlapOrthogonalizer*>* overlap_caches) {
  host_trace::Region endpoint_trace("run_rhf_density_fitting_cuda_bucket_impl");
  reject_cuda_df_preliminary_guess(options);
  if (overlap_caches && (overlap_caches->size() != systems.size() ||
                         std::any_of(overlap_caches->begin(), overlap_caches->end(),
                                     [](auto* cache) { return !cache; })))
    throw std::invalid_argument("DF overlap cache views do not match the source systems");
  if (options.hooks || options.strict_initial_density)
    throw std::invalid_argument("SCF proposal callbacks require the CPU reference backend");

  if (systems.size() != initial_densities.size()) {
    throw std::invalid_argument("CUDA density-fitting RHF bucket density count mismatch");
  }
  std::vector<RhfBucketItem> outputs(systems.size());
  if (systems.empty()) return outputs;

  // Preparation failures are recorded per item.  The remaining compatible
  // systems still share one CUDA plan, preserving fleet failure isolation.
  std::vector<std::size_t> source_indices;
  std::vector<DensityFittingScfData> data;
  std::vector<Matrix> orthogonalizers;
  std::vector<Matrix> densities;
  std::vector<EigenResult> orbitals;
  std::vector<Diis> diis;
  std::vector<double> previous_energies;
  if (prepared_cache != nullptr && prepared_cache->size() != systems.size()) {
    prepared_cache->assign(systems.size(), std::nullopt);
  }
  struct PreparedCacheGuard {
    std::vector<std::optional<DensityFittingScfData>>* cache{};
    std::vector<DensityFittingScfData>* data{};
    ~PreparedCacheGuard() {
      if (cache == nullptr || data == nullptr) return;
      if (cache->size() != data->size()) {
        cache->clear();
        return;
      }
      try {
        for (std::size_t slot = 0; slot < data->size(); ++slot) {
          (*cache)[slot] = std::move((*data)[slot]);
        }
      } catch (...) {
        // Cache restoration is an optimization; never let an allocation
        // failure during unwinding terminate an otherwise valid SCF result.
        cache->clear();
      }
    }
  } cache_guard{prepared_cache, &data};
  source_indices.reserve(systems.size());
  data.reserve(systems.size());
  orthogonalizers.reserve(systems.size());
  densities.reserve(systems.size());
  orbitals.reserve(systems.size());
  diis.reserve(systems.size());
  previous_energies.reserve(systems.size());

  std::vector<generativeqc_status> preparation_status;
  std::vector<std::optional<DensityFittingScfData>> batched_prepared;
  const auto current_storage_request = requested_df_pair_storage_request();
  const bool cached_data_complete =
      prepared_cache != nullptr && prepared_cache->size() == systems.size() &&
      std::all_of(
          prepared_cache->begin(), prepared_cache->end(),
          [&options, device_id, current_storage_request](const auto& item) {
            return item.has_value() &&
                   (device_id < 0 || item->value_storage_request == current_storage_request) &&
                   one_electron_response_policy_matches(*item,
                                                        options.density_fitting_memory_budget_bytes,
                                                        options.compute_forces && device_id >= 0) &&
                   df_response_policy_matches(*item, options.density_fitting_memory_budget_bytes,
                                              options.density_fitting_relative_threshold,
                                              options.compute_forces && device_id >= 0);
          });
  if (cached_plan != nullptr && *cached_plan != nullptr &&
      (!cached_data_complete ||
       cuda_density_fitting_pair_storage(*cached_plan) != (*prepared_cache)[0]->value_storage ||
       cuda_density_fitting_scf_value_budget(*cached_plan) !=
           (*prepared_cache)[0]->resolved_budget.value_bytes ||
       cuda_density_fitting_scf_diis_history(*cached_plan) != options.diis_history)) {
    // Source-backed fleets deliberately retain no full host DF tensors.
    // The device plan must still replan on energy/force allowance changes,
    // before the new preparation starts; a host-cache check alone misses it.
    destroy_cuda_density_fitting_jk_plan(*cached_plan);
    *cached_plan = nullptr;
  }
  if (device_id >= 0 && !cached_data_complete) {
    // Property/provider changes replace the old host live set. Keeping old
    // derivative tensors while preparing the new chunk would defeat its cap.
    if (prepared_cache)
      for (auto& item : *prepared_cache) item.reset();
    batched_prepared = prepare_cuda_density_fitting_batch(
        systems, auxiliary_template, options.density_fitting_relative_threshold,
        options.density_fitting_memory_budget_bytes, device_id, preparation_status,
        options.compute_forces, options.diis_history);
  }

  std::size_t nbf = 0;
  std::size_t naux = 0;
  for (std::size_t source = 0; source < systems.size(); ++source) {
    host_trace::Item traced_item(source);
    host_trace::Region preparation_trace("prepare_item");
    const std::size_t slot_before = data.size();
    try {
      DensityFittingScfData prepared;
      if (device_id >= 0) {
        if (cached_data_complete) {
          prepared = std::move(*(*prepared_cache)[source]);
        } else if (source >= batched_prepared.size() || !batched_prepared[source].has_value()) {
          outputs[source].status = preparation_status[source];
          continue;
        }
        if (!cached_data_complete) prepared = std::move(*batched_prepared[source]);
      } else {
        const core::System auxiliary =
            density_fitting_auxiliary_for_geometry(auxiliary_template, systems[source]);
        prepared = prepare_density_fitting_data(
            systems[source], auxiliary, options.density_fitting_relative_threshold, device_id,
            options.density_fitting_memory_budget_bytes, options.compute_forces,
            options.diis_history);
      }
      if (source_indices.empty()) {
        nbf = prepared.raw.nbf;
        naux = prepared.raw.naux;
      } else if (prepared.raw.nbf != nbf || prepared.raw.naux != naux) {
        outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        continue;
      }
      const std::size_t occupied = static_cast<std::size_t>(systems[source].electron_count / 2);
      if (occupied > nbf) {
        outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        continue;
      }
      // Validate warm D before allocating a shared plan. Cold frames wait for
      // its qualified provider; no placeholder is submitted to device SCF.
      const Matrix orthogonalizer;
      std::optional<EigenResult> initial_orbitals;
      Matrix density;
      if (initial_densities[source])
        density = initial_guess::normalized_warm_density(systems[source], prepared.one_electron,
                                                         *initial_densities[source]);
      source_indices.push_back(source);
      data.push_back(std::move(prepared));
      orthogonalizers.push_back(orthogonalizer);
      densities.push_back(std::move(density));
      orbitals.push_back(std::move(initial_orbitals).value_or(EigenResult{}));
      diis.emplace_back(options.diis_history, true);
      previous_energies.push_back(std::numeric_limits<double>::infinity());
      outputs[source].scf.initial_density_used = initial_densities[source] != nullptr;
    } catch (const std::bad_alloc&) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      densities.resize(slot_before);
      orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument&) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      densities.resize(slot_before);
      orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    } catch (const generativeqc::Error& error) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      densities.resize(slot_before);
      orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = error.status();
      outputs[source].detail = error.what();
    } catch (const std::exception& error) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      densities.resize(slot_before);
      orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      outputs[source].detail = error.what();
    }
  }
  if (data.empty()) return outputs;
  trace_df_resolved_budget(data.front().resolved_budget);

  CudaDensityFittingPlanPtr owned_plan(nullptr, &destroy_cuda_density_fitting_jk_plan);
  CudaDensityFittingJkPlan* plan = cached_plan == nullptr ? nullptr : *cached_plan;
  if (plan != nullptr && (cuda_density_fitting_jk_plan_batch_size(plan) != data.size() ||
                          !cuda_density_fitting_scf_policy_matches(plan))) {
    // Item-level preparation may shrink a runnable subset after a warm cache
    // was created. Never submit vectors with a different fixed batch stride to
    // the old plan; discard it and rebuild for the surviving systems. Exchange
    // policy changes also require replanning its frozen factor reservation.
    destroy_cuda_density_fitting_jk_plan(plan);
    plan = nullptr;
    if (cached_plan != nullptr) *cached_plan = nullptr;
  }
  std::vector<CudaDensityFittingMetricDiagnostic> metric_diagnostics;
  const auto ensure_plan = [&]() {
    try {
      if (plan == nullptr) {
        const std::size_t occupied =
            static_cast<std::size_t>(systems[source_indices.front()].electron_count / 2);
        std::vector<core::System> orbital_systems;
        std::vector<core::System> auxiliary_systems;
        orbital_systems.reserve(source_indices.size());
        auxiliary_systems.reserve(source_indices.size());
        for (const std::size_t source : source_indices) {
          orbital_systems.push_back(systems[source]);
          auxiliary_systems.push_back(
              density_fitting_auxiliary_for_geometry(auxiliary_template, systems[source]));
        }
        owned_plan = make_cuda_density_fitting_batch_plan(data, options, device_id, occupied, false,
                                                          &metric_diagnostics, &orbital_systems,
                                                          &auxiliary_systems);
        plan = owned_plan.get();
        if (cached_plan != nullptr) {
          *cached_plan = owned_plan.release();
        }
      }
    } catch (const std::bad_alloc&) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
      return false;
    } catch (const std::invalid_argument&) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      return false;
    } catch (const generativeqc::Error& error) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = error.status();
        outputs[source].detail = error.what();
      }
      return false;
    } catch (const std::exception& error) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_CUDA_ERROR;
        outputs[source].detail = error.what();
      }
      return false;
    }
    return true;
  };
  if (!ensure_plan()) return outputs;
  const auto resolved_storage = cuda_density_fitting_pair_storage(plan);
  for (auto& item : data) {
    item.value_storage_request = current_storage_request;
    item.value_storage = resolved_storage;
  }
  std::vector<std::size_t> survivors;
  survivors.reserve(data.size());
  for (std::size_t slot = 0; slot < data.size(); ++slot) {
    const auto source = source_indices[slot];
    host_trace::Item traced_item(source);
    host_trace::Region preparation_trace("prepare_initial_frame");
    try {
      const auto eigen = df_setup_eigen(plan, slot);
      orthogonalizers[slot] = initial_guess::prepare_overlap_orthogonalizer(
          systems[source], data[slot].one_electron.overlap, nbf,
          overlap_caches ? (*overlap_caches)[source] : nullptr, eigen);
      const auto occupied = static_cast<std::size_t>(systems[source].electron_count / 2);
      std::optional<EigenResult> initial;
      std::size_t retained_bytes = cuda_density_fitting_seed_host_numeric_bytes(plan);
      for (std::size_t retained_slot = 0; retained_slot < data.size(); ++retained_slot) {
        retained_bytes = runtime::add_capacity(
            retained_bytes,
            runtime::add_capacity(df_seed_retained_capacity(data[retained_slot]),
                                  runtime::vector_capacities(orthogonalizers[retained_slot],
                                                             densities[retained_slot])));
      }
      auto candidate =
          prepare_df_huckel_density(systems[source], data[slot], options, initial_densities[source],
                                    outputs[source].scf.preliminary_guess, eigen, retained_bytes);
      const bool retained_warm =
          initial_densities[source] && data.size() == 1 &&
          cuda_density_fitting_rhf_warm_matches(
              plan, *initial_densities[source], data[slot].one_electron.hcore,
              data[slot].one_electron.overlap, orthogonalizers[slot], occupied,
              data[slot].one_electron.nuclear_repulsion);
      // Exact accepted same-geometry D already passed electron-trace and
      // determinant checks. Normalizing it again breaks its retained frame.
      densities[slot] =
          candidate ? std::move(*candidate)
          : retained_warm
              ? *initial_densities[source]
              : prepare_initial_density(systems[source], data[slot].one_electron,
                                        orthogonalizers[slot], occupied, initial_densities[source],
                                        initial, df_initial_orbital_request(), eigen);
      orbitals[slot] = std::move(initial).value_or(EigenResult{});
      survivors.push_back(slot);
    } catch (const std::bad_alloc&) {
      outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument&) {
      outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    } catch (const generativeqc::Error& error) {
      outputs[source].status = error.status();
    } catch (...) {
      outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
  }
  if (survivors.size() != data.size()) {
    // The old plan's fixed batch stride includes failed sources. Free it
    // before rebuilding once, retain good detached X/D, and never execute an
    // invalid initial frame. The per-source cache remains owned by its source.
    if (owned_plan.get() == plan)
      owned_plan.reset();
    else
      destroy_cuda_density_fitting_jk_plan(plan);
    plan = nullptr;
    if (cached_plan) *cached_plan = nullptr;
    const auto compact = [&](auto& values) {
      for (std::size_t target = 0; target < survivors.size(); ++target)
        if (target != survivors[target]) values[target] = std::move(values[survivors[target]]);
      while (values.size() > survivors.size()) values.pop_back();
    };
    compact(source_indices);
    compact(data);
    compact(orthogonalizers);
    compact(densities);
    compact(orbitals);
    compact(diis);
    compact(previous_energies);
    metric_diagnostics.clear();
    if (data.empty() || !ensure_plan()) return outputs;
  }
  if (output_diagnostics != nullptr) {
    for (std::size_t slot = 0; slot < metric_diagnostics.size(); ++slot) {
      metric_diagnostics[slot].system_index = source_indices[slot];
    }
    *output_diagnostics = metric_diagnostics;
  }
  if (!data.empty() && data.front().resolved_budget.value_bytes != 0U) {
    for (DensityFittingScfData& item : data) {
      discard_density_fitting_tensor_storage(item);
    }
  }

  // A compatible bucket can advance every density without host staging.  The
  // device driver returns only scalar convergence records and the final
  // densities needed by the existing analytic-force oracle.  If a provider
  // rejects the batched eigensolve or does not converge all items, retain the
  // independently isolated host-orchestrated path below.
  {
    const std::size_t matrix_size = nbf * nbf;
    std::vector<double> hcore(data.size() * matrix_size);
    std::vector<double> overlap(data.size() * matrix_size);
    std::vector<double> orthogonalizer(data.size() * matrix_size);
    std::vector<double> initial_density(data.size() * matrix_size);
    std::vector<double> nuclear(data.size());
    std::vector<std::int32_t> occupied(data.size());
    for (std::size_t slot = 0; slot < data.size(); ++slot) {
      std::copy(data[slot].one_electron.overlap.begin(), data[slot].one_electron.overlap.end(),
                overlap.begin() + slot * matrix_size);
      std::copy(data[slot].one_electron.hcore.begin(), data[slot].one_electron.hcore.end(),
                hcore.begin() + slot * matrix_size);
      std::copy(orthogonalizers[slot].begin(), orthogonalizers[slot].end(),
                orthogonalizer.begin() + slot * matrix_size);
      std::copy(densities[slot].begin(), densities[slot].end(),
                initial_density.begin() + slot * matrix_size);
      nuclear[slot] = data[slot].one_electron.nuclear_repulsion;
      occupied[slot] = static_cast<std::int32_t>(systems[source_indices[slot]].electron_count / 2);
    }
    std::vector<double> device_final_density;
    std::vector<CudaDensityFittingDeviceScfItem> device_records;
    std::string device_detail;
    const bool qualified_standard_owner =
        std::all_of(source_indices.begin(), source_indices.end(), [&](auto index) {
          const auto& system = systems[index];
          return system.ecp_terms.empty() &&
                 std::none_of(system.atoms.begin(), system.atoms.end(),
                              [](const auto& atom) { return atom.ecp_core != 0; });
        });
    const bool orbital_convergence = cuda_df_orbital_convergence(options, qualified_standard_owner);
    const generativeqc_status device_status = host_trace::call("device_scf_submission_wait", [&] {
      return run_cuda_density_fitting_rhf_device_scf(
          plan, hcore, orthogonalizer, initial_density, occupied, nuclear, options.max_iterations,
          options.energy_tolerance, options.density_tolerance, device_final_density, device_records,
          device_detail, overlap, cuda_df_iteration_diis_history(options),
          !options.export_physical_reference && qualified_standard_owner, orbital_convergence);
    });
    if (device_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY ||
        device_status == GENERATIVEQC_STATUS_CUDA_ERROR) {
      for (const auto source : source_indices) {
        outputs[source].status = device_status;
        outputs[source].detail = device_detail;
      }
      return outputs;
    }
    runtime::df_progress::number("compact_dispatch_status", device_status);
    const bool device_converged =
        device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == data.size() &&
        std::all_of(device_records.begin(), device_records.end(),
                    [](const CudaDensityFittingDeviceScfItem& item) { return item.converged; });
    for (std::size_t slot = 0; slot < data.size(); ++slot) {
      auto& result = outputs[source_indices[slot]].scf;
      if (device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == data.size())
        result.fock_builds += device_records[slot].fock_builds;
      else
        result.preliminary_guess.work_counters_complete = false;
    }
    if (device_converged) {
      for (std::size_t slot = 0; slot < data.size(); ++slot) {
        const std::size_t source = source_indices[slot];
        host_trace::Item traced_item(source);
        densities[slot].assign(device_final_density.begin() + slot * matrix_size,
                               device_final_density.begin() + (slot + 1) * matrix_size);
        ScfResult& result = outputs[source].scf;
        result.iterations = device_records[slot].iterations;
        result.energy = device_records[slot].energy;
        result.energy_change = device_records[slot].energy_change;
        result.density_rms = device_records[slot].density_rms;
        result.converged = true;
        try {
          finalize_density_fitting_rhf(
              data[slot], orthogonalizers[slot], static_cast<std::size_t>(occupied[slot]),
              densities[slot], options, result, plan, slot, true,
              systems[source].ecp_terms.empty() &&
                  std::none_of(systems[source].atoms.begin(), systems[source].atoms.end(),
                               [](const auto& atom) { return atom.ecp_core != 0; }));
          outputs[source].status = GENERATIVEQC_STATUS_SUCCESS;
        } catch (const std::bad_alloc&) {
          outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        } catch (const std::invalid_argument& error) {
          outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
          outputs[source].detail = error.what();
        } catch (const generativeqc::Error& error) {
          outputs[source].status = error.status();
          outputs[source].detail = error.what();
        } catch (const std::exception& error) {
          outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
          outputs[source].detail = error.what();
        }
      }
      return outputs;
    }
  }

  const std::size_t matrix_size = nbf * nbf;
  std::vector<double> batch_density(data.size() * matrix_size);
  host_trace::Region retry_trace("diis_retry");
  runtime::df_progress::label("seed_generation", "original_caller_density");
  std::vector<bool> active(data.size(), true);
  std::size_t active_count = data.size();
  for (unsigned iteration = 1; iteration <= options.max_iterations && active_count != 0;
       ++iteration) {
    host_trace::Region retry_iteration("diis_retry_iteration");
    runtime::df_progress::number("iteration", iteration);
    for (std::size_t slot = 0; slot < densities.size(); ++slot) {
      std::copy(densities[slot].begin(), densities[slot].end(),
                batch_density.begin() + slot * matrix_size);
    }
    std::vector<double> coulomb;
    std::vector<double> exchange;
    std::string detail;
    const generativeqc_status jk_status =
        execute_cuda_density_fitting_rhf_jk(plan, batch_density, coulomb, exchange, detail);
    // This provider evaluates inactive lanes too; count all semantic work.
    for (const auto source : source_indices) ++outputs[source].scf.fock_builds;
    if (jk_status != GENERATIVEQC_STATUS_SUCCESS) {
      for (std::size_t slot = 0; slot < source_indices.size(); ++slot) {
        if (active[slot]) {
          outputs[source_indices[slot]].status = jk_status;
          outputs[source_indices[slot]].detail = detail;
        }
        active[slot] = false;
      }
      break;
    }

    for (std::size_t slot = 0; slot < data.size(); ++slot) {
      if (!active[slot]) continue;
      const std::size_t source = source_indices[slot];
      host_trace::Item traced_item(source);
      try {
        Matrix fock = data[slot].one_electron.hcore;
        const double* j = coulomb.data() + slot * matrix_size;
        const double* k = exchange.data() + slot * matrix_size;
        for (std::size_t element = 0; element < matrix_size; ++element) {
          fock[element] += j[element] - 0.5 * k[element];
        }
        preserve_fock_symmetry(fock, nbf);
        const double energy =
            electronic_energy(densities[slot], data[slot].one_electron.hcore, fock) +
            data[slot].one_electron.nuclear_repulsion;
        const Matrix residual =
            nbf >= 16
                ? solver::cpu_commutator_residual(fock, densities[slot],
                                                  data[slot].one_electron.overlap, nbf)
                : commutator_residual(fock, densities[slot], data[slot].one_electron.overlap, nbf);
        const Matrix effective_fock = diis[slot].update(fock, residual);
        orbitals[slot] = host_trace::with_reason(host_trace::EigenReason::fallback, [&] {
          return iteration_df_eigen(effective_fock, data[slot].one_electron.overlap,
                                    orthogonalizers[slot], nbf, plan, slot);
        });
        Matrix next_density =
            density_from_orbitals(orbitals[slot].vectors, nbf,
                                  static_cast<std::size_t>(systems[source].electron_count / 2));
        const auto proposed_density_rms = density_rms(next_density, densities[slot]);
        // The compact solve already failed. A bounded convex startup avoids
        // core-guess charge sloshing; retire its history before strict DIIS.
        // Gate the undamped proposal, never the artificially smaller mixed step.
        if (iteration <= 32 && proposed_density_rms > options.density_tolerance) {
          for (std::size_t element = 0; element < matrix_size; ++element)
            next_density[element] = 0.5 * next_density[element] + 0.5 * densities[slot][element];
          if (iteration == 32) diis[slot].clear();
        }
        ScfResult& result = outputs[source].scf;
        result.iterations = iteration;
        result.energy = energy;
        result.energy_change = std::isfinite(previous_energies[slot])
                                   ? std::abs(energy - previous_energies[slot])
                                   : std::numeric_limits<double>::infinity();
        result.density_rms = proposed_density_rms;
        if (iteration > 1 && result.energy_change < options.energy_tolerance &&
            result.density_rms < options.density_tolerance) {
          densities[slot] = std::move(next_density);
          result.converged = true;
          active[slot] = false;
          --active_count;
        } else {
          previous_energies[slot] = energy;
          densities[slot] = std::move(next_density);
        }
      } catch (const std::bad_alloc&) {
        outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        active[slot] = false;
        --active_count;
      } catch (const generativeqc::Error& error) {
        outputs[source].status = error.status();
        outputs[source].detail = error.what();
        active[slot] = false;
        --active_count;
      } catch (const std::exception& error) {
        outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
        outputs[source].detail = error.what();
        active[slot] = false;
        --active_count;
      }
    }
  }

  retry_trace.finish();
  for (std::size_t slot = 0; slot < source_indices.size(); ++slot) {
    const std::size_t source = source_indices[slot];
    host_trace::Item traced_item(source);
    ScfResult& result = outputs[source].scf;
    if (outputs[source].status != GENERATIVEQC_STATUS_INTERNAL_ERROR) {
      continue;
    }
    if (!result.converged) {
      outputs[source].status = GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
      continue;
    }
    try {
      finalize_density_fitting_rhf(data[slot], orthogonalizers[slot],
                                   static_cast<std::size_t>(systems[source].electron_count / 2),
                                   densities[slot], options, result, plan, slot);
      outputs[source].status = GENERATIVEQC_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
      outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument& error) {
      outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      outputs[source].detail = error.what();
    } catch (const generativeqc::Error& error) {
      outputs[source].status = error.status();
      outputs[source].detail = error.what();
    } catch (const std::exception& error) {
      outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      outputs[source].detail = error.what();
    }
  }
  return outputs;
}

std::vector<RhfBucketItem> run_uhf_density_fitting_cuda_bucket_impl(
    const std::vector<core::System>& systems, const std::optional<core::System>& auxiliary_template,
    const ScfOptions& options, const std::vector<const std::vector<double>*>& initial_densities,
    int device_id, std::vector<CudaDensityFittingMetricDiagnostic>* output_diagnostics,
    CudaDensityFittingJkPlan** cached_plan,
    std::vector<std::optional<DensityFittingScfData>>* prepared_cache,
    const std::vector<initial_guess::OverlapOrthogonalizer*>* overlap_caches) {
  host_trace::Region endpoint_trace("run_uhf_density_fitting_cuda_bucket_impl");
  for (const auto& system : systems)
    cuda_execution::require_cuda_df_spin_domain(system, FockSpin::Unrestricted);
  reject_cuda_df_preliminary_guess(options);
  if (overlap_caches && (overlap_caches->size() != systems.size() ||
                         std::any_of(overlap_caches->begin(), overlap_caches->end(),
                                     [](auto* cache) { return !cache; })))
    throw std::invalid_argument("DF overlap cache views do not match the source systems");
  if (options.hooks || options.strict_initial_density)
    throw std::invalid_argument("SCF proposal callbacks require the CPU reference backend");

  if (systems.size() != initial_densities.size()) {
    throw std::invalid_argument("CUDA density-fitting UHF bucket density count mismatch");
  }
  std::vector<RhfBucketItem> outputs(systems.size());
  if (systems.empty()) return outputs;

  std::vector<std::size_t> source_indices;
  std::vector<DensityFittingScfData> data;
  std::vector<Matrix> orthogonalizers;
  std::vector<Matrix> alpha_densities;
  std::vector<Matrix> beta_densities;
  std::vector<EigenResult> alpha_orbitals;
  std::vector<EigenResult> beta_orbitals;
  std::vector<Diis> diis;
  std::vector<double> previous_energies;
  if (prepared_cache != nullptr && prepared_cache->size() != systems.size()) {
    prepared_cache->assign(systems.size(), std::nullopt);
  }
  struct PreparedCacheGuard {
    std::vector<std::optional<DensityFittingScfData>>* cache{};
    std::vector<DensityFittingScfData>* data{};
    ~PreparedCacheGuard() {
      if (cache == nullptr || data == nullptr) return;
      if (cache->size() != data->size()) {
        cache->clear();
        return;
      }
      try {
        for (std::size_t slot = 0; slot < data->size(); ++slot) {
          (*cache)[slot] = std::move((*data)[slot]);
        }
      } catch (...) {
        cache->clear();
      }
    }
  } cache_guard{prepared_cache, &data};
  std::vector<generativeqc_status> preparation_status;
  std::vector<std::optional<DensityFittingScfData>> batched_prepared;
  const bool cached_data_complete =
      prepared_cache != nullptr && prepared_cache->size() == systems.size() &&
      std::all_of(
          prepared_cache->begin(), prepared_cache->end(), [&options, device_id](const auto& item) {
            return item.has_value() &&
                   (device_id < 0 || item->value_storage == requested_df_pair_storage()) &&
                   one_electron_response_policy_matches(*item,
                                                        options.density_fitting_memory_budget_bytes,
                                                        options.compute_forces && device_id >= 0) &&
                   df_response_policy_matches(*item, options.density_fitting_memory_budget_bytes,
                                              options.density_fitting_relative_threshold,
                                              options.compute_forces && device_id >= 0);
          });
  if (cached_plan != nullptr && *cached_plan != nullptr &&
      (!cached_data_complete ||
       cuda_density_fitting_pair_storage(*cached_plan) != requested_df_pair_storage() ||
       cuda_density_fitting_scf_value_budget(*cached_plan) !=
           (*prepared_cache)[0]->resolved_budget.value_bytes ||
       cuda_density_fitting_scf_diis_history(*cached_plan) != options.diis_history)) {
    // Source-backed fleets deliberately retain no full host DF tensors.
    // The device plan must still replan on energy/force allowance changes,
    // before the new preparation starts; a host-cache check alone misses it.
    destroy_cuda_density_fitting_jk_plan(*cached_plan);
    *cached_plan = nullptr;
  }
  if (device_id >= 0 && !cached_data_complete) {
    // Property/provider changes replace the old host live set. Keeping old
    // derivative tensors while preparing the new chunk would defeat its cap.
    if (prepared_cache)
      for (auto& item : *prepared_cache) item.reset();
    batched_prepared = prepare_cuda_density_fitting_batch(
        systems, auxiliary_template, options.density_fitting_relative_threshold,
        options.density_fitting_memory_budget_bytes, device_id, preparation_status,
        options.compute_forces, options.diis_history);
  }
  std::size_t nbf = 0;
  std::size_t naux = 0;
  for (std::size_t source = 0; source < systems.size(); ++source) {
    host_trace::Item traced_item(source);
    host_trace::Region preparation_trace("prepare_item");
    const std::size_t slot_before = data.size();
    try {
      DensityFittingScfData prepared;
      if (device_id >= 0) {
        if (cached_data_complete) {
          prepared = std::move(*(*prepared_cache)[source]);
        } else if (source >= batched_prepared.size() || !batched_prepared[source].has_value()) {
          outputs[source].status = preparation_status[source];
          continue;
        }
        if (!cached_data_complete) prepared = std::move(*batched_prepared[source]);
      } else {
        const core::System auxiliary =
            density_fitting_auxiliary_for_geometry(auxiliary_template, systems[source]);
        prepared = prepare_density_fitting_data(
            systems[source], auxiliary, options.density_fitting_relative_threshold, device_id,
            options.density_fitting_memory_budget_bytes, options.compute_forces,
            options.diis_history);
      }
      if (source_indices.empty()) {
        nbf = prepared.raw.nbf;
        naux = prepared.raw.naux;
      } else if (prepared.raw.nbf != nbf || prepared.raw.naux != naux) {
        outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        continue;
      }
      const auto [alpha_occupied, beta_occupied] = spin_occupations(systems[source]);
      if (alpha_occupied > nbf || beta_occupied > nbf) {
        outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        continue;
      }
      const Matrix orthogonalizer;
      std::optional<EigenResult> initial_alpha_orbitals, initial_beta_orbitals;
      Matrix alpha_density, beta_density;
      if (initial_densities[source])
        std::tie(alpha_density, beta_density) = initial_guess::normalized_warm_uhf_density(
            prepared.one_electron, alpha_occupied, beta_occupied, *initial_densities[source]);
      source_indices.push_back(source);
      data.push_back(std::move(prepared));
      orthogonalizers.push_back(orthogonalizer);
      alpha_densities.push_back(std::move(alpha_density));
      beta_densities.push_back(std::move(beta_density));
      alpha_orbitals.push_back(std::move(initial_alpha_orbitals).value_or(EigenResult{}));
      beta_orbitals.push_back(std::move(initial_beta_orbitals).value_or(EigenResult{}));
      diis.emplace_back(options.diis_history, true);
      previous_energies.push_back(std::numeric_limits<double>::infinity());
      outputs[source].scf.initial_density_used = initial_densities[source] != nullptr;
    } catch (const std::bad_alloc&) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      alpha_densities.resize(slot_before);
      beta_densities.resize(slot_before);
      alpha_orbitals.resize(slot_before);
      beta_orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument&) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      alpha_densities.resize(slot_before);
      beta_densities.resize(slot_before);
      alpha_orbitals.resize(slot_before);
      beta_orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    } catch (...) {
      source_indices.resize(slot_before);
      data.resize(slot_before);
      orthogonalizers.resize(slot_before);
      alpha_densities.resize(slot_before);
      beta_densities.resize(slot_before);
      alpha_orbitals.resize(slot_before);
      beta_orbitals.resize(slot_before);
      while (diis.size() > slot_before) diis.pop_back();
      previous_energies.resize(slot_before);
      outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
  }
  if (data.empty()) return outputs;
  trace_df_resolved_budget(data.front().resolved_budget);

  CudaDensityFittingPlanPtr owned_plan(nullptr, &destroy_cuda_density_fitting_jk_plan);
  CudaDensityFittingJkPlan* plan = cached_plan == nullptr ? nullptr : *cached_plan;
  if (plan != nullptr && (cuda_density_fitting_jk_plan_batch_size(plan) != data.size() ||
                          !cuda_density_fitting_scf_policy_matches(plan))) {
    // Replan the batch stride and policy-specific lazy SCF reservation together.
    destroy_cuda_density_fitting_jk_plan(plan);
    plan = nullptr;
    if (cached_plan != nullptr) *cached_plan = nullptr;
  }
  std::vector<CudaDensityFittingMetricDiagnostic> metric_diagnostics;
  const auto ensure_plan = [&]() {
    try {
      if (plan == nullptr) {
        const auto [alpha_occupied, beta_occupied] =
            spin_occupations(systems[source_indices.front()]);
        std::vector<core::System> orbital_systems;
        std::vector<core::System> auxiliary_systems;
        orbital_systems.reserve(source_indices.size());
        auxiliary_systems.reserve(source_indices.size());
        for (const std::size_t source : source_indices) {
          orbital_systems.push_back(systems[source]);
          auxiliary_systems.push_back(
              density_fitting_auxiliary_for_geometry(auxiliary_template, systems[source]));
        }
        owned_plan = make_cuda_density_fitting_batch_plan(
            data, options, device_id, std::max(alpha_occupied, beta_occupied), true,
            &metric_diagnostics, &orbital_systems, &auxiliary_systems);
        plan = owned_plan.get();
        if (cached_plan != nullptr) {
          *cached_plan = owned_plan.release();
        }
      }
    } catch (const std::bad_alloc&) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
      return false;
    } catch (const std::invalid_argument&) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      return false;
    } catch (...) {
      for (const std::size_t source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_CUDA_ERROR;
      }
      return false;
    }
    return true;
  };
  if (!ensure_plan()) return outputs;
  std::vector<std::size_t> survivors;
  survivors.reserve(data.size());
  for (std::size_t slot = 0; slot < data.size(); ++slot) {
    const auto source = source_indices[slot];
    host_trace::Item traced_item(source);
    host_trace::Region preparation_trace("prepare_initial_frame");
    try {
      const auto eigen = df_setup_eigen(plan, slot);
      orthogonalizers[slot] = initial_guess::prepare_overlap_orthogonalizer(
          systems[source], data[slot].one_electron.overlap, nbf,
          overlap_caches ? (*overlap_caches)[source] : nullptr, eigen);
      const auto [alpha_occupied, beta_occupied] = spin_occupations(systems[source]);
      std::optional<EigenResult> initial_alpha, initial_beta;
      std::tie(alpha_densities[slot], beta_densities[slot]) = prepare_initial_uhf_density(
          data[slot].one_electron, orthogonalizers[slot], alpha_occupied, beta_occupied,
          initial_densities[source], initial_alpha, initial_beta, df_initial_orbital_request(),
          eigen);
      alpha_orbitals[slot] = std::move(initial_alpha).value_or(EigenResult{});
      beta_orbitals[slot] = std::move(initial_beta).value_or(EigenResult{});
      survivors.push_back(slot);
    } catch (const std::bad_alloc&) {
      outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument&) {
      outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    } catch (...) {
      outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
  }
  if (survivors.size() != data.size()) {
    // The old plan's fixed batch stride includes failed sources. Free it
    // before rebuilding once, retain good detached X/D, and never execute an
    // invalid initial frame. The per-source cache remains owned by its source.
    if (owned_plan.get() == plan)
      owned_plan.reset();
    else
      destroy_cuda_density_fitting_jk_plan(plan);
    plan = nullptr;
    if (cached_plan) *cached_plan = nullptr;
    const auto compact = [&](auto& values) {
      for (std::size_t target = 0; target < survivors.size(); ++target)
        if (target != survivors[target]) values[target] = std::move(values[survivors[target]]);
      while (values.size() > survivors.size()) values.pop_back();
    };
    compact(source_indices);
    compact(data);
    compact(orthogonalizers);
    compact(alpha_densities);
    compact(beta_densities);
    compact(alpha_orbitals);
    compact(beta_orbitals);
    compact(diis);
    compact(previous_energies);
    metric_diagnostics.clear();
    if (data.empty() || !ensure_plan()) return outputs;
  }
  if (output_diagnostics != nullptr) {
    for (std::size_t slot = 0; slot < metric_diagnostics.size(); ++slot) {
      metric_diagnostics[slot].system_index = source_indices[slot];
    }
    *output_diagnostics = metric_diagnostics;
  }

  if (!data.empty() && data.front().resolved_budget.value_bytes != 0U) {
    for (DensityFittingScfData& item : data) {
      discard_density_fitting_tensor_storage(item);
    }
  }

  {
    const std::size_t matrix_size = nbf * nbf;
    std::vector<double> hcore(data.size() * matrix_size);
    std::vector<double> overlap(data.size() * matrix_size);
    std::vector<double> orthogonalizer(data.size() * matrix_size);
    std::vector<double> initial_alpha(data.size() * matrix_size);
    std::vector<double> initial_beta(data.size() * matrix_size);
    std::vector<double> nuclear(data.size());
    std::vector<std::int32_t> alpha_occupied(data.size());
    std::vector<std::int32_t> beta_occupied(data.size());
    for (std::size_t slot = 0; slot < data.size(); ++slot) {
      std::copy(data[slot].one_electron.overlap.begin(), data[slot].one_electron.overlap.end(),
                overlap.begin() + slot * matrix_size);
      std::copy(data[slot].one_electron.hcore.begin(), data[slot].one_electron.hcore.end(),
                hcore.begin() + slot * matrix_size);
      std::copy(orthogonalizers[slot].begin(), orthogonalizers[slot].end(),
                orthogonalizer.begin() + slot * matrix_size);
      std::copy(alpha_densities[slot].begin(), alpha_densities[slot].end(),
                initial_alpha.begin() + slot * matrix_size);
      std::copy(beta_densities[slot].begin(), beta_densities[slot].end(),
                initial_beta.begin() + slot * matrix_size);
      nuclear[slot] = data[slot].one_electron.nuclear_repulsion;
      const auto occupations = spin_occupations(systems[source_indices[slot]]);
      alpha_occupied[slot] = static_cast<std::int32_t>(occupations.first);
      beta_occupied[slot] = static_cast<std::int32_t>(occupations.second);
    }
    std::vector<double> device_final_alpha;
    std::vector<double> device_final_beta;
    std::vector<CudaDensityFittingDeviceScfItem> device_records;
    std::string device_detail;
    const generativeqc_status device_status = host_trace::call("device_scf_submission_wait", [&] {
      return run_cuda_density_fitting_uhf_device_scf(
          plan, hcore, orthogonalizer, initial_alpha, initial_beta, alpha_occupied, beta_occupied,
          nuclear, options.max_iterations, options.energy_tolerance, options.density_tolerance,
          device_final_alpha, device_final_beta, device_records, device_detail, overlap,
          cuda_df_iteration_diis_history(options));
    });
    if (device_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) {
      for (const auto source : source_indices) {
        outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        outputs[source].detail = device_detail;
      }
      return outputs;
    }
    runtime::df_progress::number("compact_dispatch_status", device_status);
    const bool have_device_records =
        device_status == GENERATIVEQC_STATUS_SUCCESS && device_records.size() == data.size();
    // A completed compact attempt consumed this work even if one item exhausted
    // its iterations and the host restarts the entire bucket.
    for (std::size_t slot = 0; slot < data.size(); ++slot) {
      auto& result = outputs[source_indices[slot]].scf;
      if (have_device_records)
        result.fock_builds += device_records[slot].fock_builds;
      else
        result.preliminary_guess.work_counters_complete = false;
    }
    const bool device_converged =
        have_device_records &&
        std::all_of(device_records.begin(), device_records.end(),
                    [](const CudaDensityFittingDeviceScfItem& item) { return item.converged; });
    if (device_converged) {
      for (std::size_t slot = 0; slot < data.size(); ++slot) {
        const std::size_t source = source_indices[slot];
        host_trace::Item traced_item(source);
        alpha_densities[slot].assign(device_final_alpha.begin() + slot * matrix_size,
                                     device_final_alpha.begin() + (slot + 1) * matrix_size);
        beta_densities[slot].assign(device_final_beta.begin() + slot * matrix_size,
                                    device_final_beta.begin() + (slot + 1) * matrix_size);
        ScfResult& result = outputs[source].scf;
        result.iterations = device_records[slot].iterations;
        result.energy = device_records[slot].energy;
        result.energy_change = device_records[slot].energy_change;
        result.density_rms = device_records[slot].density_rms;
        result.converged = true;
        try {
          const auto occupations = spin_occupations(systems[source]);
          finalize_density_fitting_uhf(data[slot], orthogonalizers[slot], occupations.first,
                                       occupations.second, alpha_densities[slot],
                                       beta_densities[slot], options, result, plan, slot, true);
          outputs[source].status = GENERATIVEQC_STATUS_SUCCESS;
        } catch (const std::bad_alloc&) {
          outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        } catch (const std::invalid_argument&) {
          outputs[source].status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        } catch (...) {
          outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
        }
      }
      return outputs;
    }
  }

  const std::size_t matrix_size = nbf * nbf;
  std::vector<double> batch_alpha(data.size() * matrix_size);
  std::vector<double> batch_beta(data.size() * matrix_size);
  host_trace::Region retry_trace("diis_retry");
  runtime::df_progress::label("seed_generation", "original_caller_density");
  std::vector<bool> active(data.size(), true);
  std::size_t active_count = data.size();
  for (unsigned iteration = 1; iteration <= options.max_iterations && active_count != 0;
       ++iteration) {
    host_trace::Region retry_iteration("diis_retry_iteration");
    runtime::df_progress::number("iteration", iteration);
    for (std::size_t slot = 0; slot < alpha_densities.size(); ++slot) {
      std::copy(alpha_densities[slot].begin(), alpha_densities[slot].end(),
                batch_alpha.begin() + slot * matrix_size);
      std::copy(beta_densities[slot].begin(), beta_densities[slot].end(),
                batch_beta.begin() + slot * matrix_size);
    }
    std::vector<double> coulomb;
    std::vector<double> alpha_exchange;
    std::vector<double> beta_exchange;
    std::string detail;
    const generativeqc_status jk_status = execute_cuda_density_fitting_uhf_jk(
        plan, batch_alpha, batch_beta, coulomb, alpha_exchange, beta_exchange, detail);
    record_uhf_bucket_jk_receipt(outputs, source_indices, active, jk_status, detail);
    if (jk_status != GENERATIVEQC_STATUS_SUCCESS) break;
    for (std::size_t slot = 0; slot < data.size(); ++slot) {
      if (!active[slot]) continue;
      const std::size_t source = source_indices[slot];
      host_trace::Item traced_item(source);
      try {
        const auto [alpha_occupied, beta_occupied] = spin_occupations(systems[source]);
        Matrix alpha_fock = data[slot].one_electron.hcore;
        Matrix beta_fock = data[slot].one_electron.hcore;
        const double* j = coulomb.data() + slot * matrix_size;
        const double* ak = alpha_exchange.data() + slot * matrix_size;
        const double* bk = beta_exchange.data() + slot * matrix_size;
        for (std::size_t element = 0; element < matrix_size; ++element) {
          alpha_fock[element] += j[element] - ak[element];
          beta_fock[element] += j[element] - bk[element];
        }
        preserve_fock_symmetry(alpha_fock, nbf);
        preserve_fock_symmetry(beta_fock, nbf);
        const double energy =
            uhf_electronic_energy(alpha_densities[slot], beta_densities[slot],
                                  data[slot].one_electron.hcore, alpha_fock, beta_fock) +
            data[slot].one_electron.nuclear_repulsion;
        const Matrix alpha_residual =
            nbf >= 16 ? solver::cpu_commutator_residual(alpha_fock, alpha_densities[slot],
                                                        data[slot].one_electron.overlap, nbf)
                      : commutator_residual(alpha_fock, alpha_densities[slot],
                                            data[slot].one_electron.overlap, nbf);
        const Matrix beta_residual =
            nbf >= 16 ? solver::cpu_commutator_residual(beta_fock, beta_densities[slot],
                                                        data[slot].one_electron.overlap, nbf)
                      : commutator_residual(beta_fock, beta_densities[slot],
                                            data[slot].one_electron.overlap, nbf);
        const Matrix effective_joined = diis[slot].update(
            concatenate(alpha_fock, beta_fock), concatenate(alpha_residual, beta_residual));
        std::tie(alpha_fock, beta_fock) = split_spin_matrices(effective_joined, matrix_size);
        alpha_orbitals[slot] = host_trace::with_reason(host_trace::EigenReason::fallback, [&] {
          return iteration_df_eigen(alpha_fock, data[slot].one_electron.overlap,
                                    orthogonalizers[slot], nbf, plan, slot);
        });
        beta_orbitals[slot] = host_trace::with_reason(host_trace::EigenReason::fallback, [&] {
          return iteration_df_eigen(beta_fock, data[slot].one_electron.overlap,
                                    orthogonalizers[slot], nbf, plan, slot);
        });
        Matrix next_alpha =
            density_from_orbitals(alpha_orbitals[slot].vectors, nbf, alpha_occupied, 1.0);
        Matrix next_beta =
            density_from_orbitals(beta_orbitals[slot].vectors, nbf, beta_occupied, 1.0);
        ScfResult& result = outputs[source].scf;
        result.iterations = iteration;
        result.energy = energy;
        result.energy_change = std::isfinite(previous_energies[slot])
                                   ? std::abs(energy - previous_energies[slot])
                                   : std::numeric_limits<double>::infinity();
        result.density_rms = density_rms(concatenate(next_alpha, next_beta),
                                         concatenate(alpha_densities[slot], beta_densities[slot]));
        if (iteration > 1 && result.energy_change < options.energy_tolerance &&
            result.density_rms < options.density_tolerance) {
          alpha_densities[slot] = std::move(next_alpha);
          beta_densities[slot] = std::move(next_beta);
          result.converged = true;
          active[slot] = false;
          --active_count;
        } else {
          previous_energies[slot] = energy;
          alpha_densities[slot] = std::move(next_alpha);
          beta_densities[slot] = std::move(next_beta);
        }
      } catch (const std::bad_alloc&) {
        outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        active[slot] = false;
        --active_count;
      } catch (...) {
        outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
        active[slot] = false;
        --active_count;
      }
    }
  }

  retry_trace.finish();
  for (std::size_t slot = 0; slot < source_indices.size(); ++slot) {
    const std::size_t source = source_indices[slot];
    host_trace::Item traced_item(source);
    ScfResult& result = outputs[source].scf;
    if (outputs[source].status != GENERATIVEQC_STATUS_INTERNAL_ERROR) {
      continue;
    }
    if (!result.converged) {
      outputs[source].status = GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
      continue;
    }
    try {
      const auto [alpha_occupied, beta_occupied] = spin_occupations(systems[source]);
      finalize_density_fitting_uhf(data[slot], orthogonalizers[slot], alpha_occupied, beta_occupied,
                                   alpha_densities[slot], beta_densities[slot], options, result,
                                   plan, slot);
      outputs[source].status = GENERATIVEQC_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
      outputs[source].status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (...) {
      outputs[source].status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
  }
  return outputs;
}

#endif  // GENERATIVEQC_HAS_CUDA

#if GENERATIVEQC_HAS_CUDA

ScfResult run_rhf_density_fitting_cuda(const core::System& system,
                                       const core::System& auxiliary_system,
                                       const ScfOptions& options, int device_id,
                                       const std::vector<double>* initial_density,
                                       initial_guess::OverlapOrthogonalizer* overlap_cache) {
  initial_guess::PreliminaryDiagnostic diagnostic;
  ScfResult result;
  try {
    result = run_rhf_density_fitting_cuda_impl(system, auxiliary_system, options, device_id,
                                               initial_density, overlap_cache, &diagnostic);
    if (result.converged || diagnostic.outcome != initial_guess::PreliminaryOutcome::Used)
      return result;
    diagnostic.discarded_target_iterations = result.iterations;
    diagnostic.discarded_target_fock_builds = result.fock_builds;
    diagnostic.work_counters_complete = result.preliminary_guess.work_counters_complete;
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const generativeqc::Error& error) {
    if (diagnostic.outcome != initial_guess::PreliminaryOutcome::Used ||
        error.status() != GENERATIVEQC_STATUS_NUMERICAL_FAILURE)
      throw;
    diagnostic.work_counters_complete = false;
  } catch (const std::runtime_error&) {
    if (diagnostic.outcome != initial_guess::PreliminaryOutcome::Used) throw;
    diagnostic.work_counters_complete = false;
  }
  // The failed call has released its arena. Never overlap it with a retry,
  // rerun atomic preparation, or replace the requested DF target by exact HF.
  auto cold_options = options;
  cold_options.preliminary_guess.reset();
  diagnostic.outcome = initial_guess::PreliminaryOutcome::TargetRetried;
  diagnostic.target_attempts = 2;
  result = run_rhf_density_fitting_cuda_impl(system, auxiliary_system, cold_options, device_id,
                                             nullptr, overlap_cache);
  result.preliminary_guess = diagnostic;
  return result;
}

namespace {
/** Retry only failed seeded items, after retiring the shared bucket arena.
 * Successful neighbors keep their results; CUDA/OOM errors remain terminal. */
void retry_df_huckel_items(
    std::vector<RhfBucketItem>& results, const std::vector<core::System>& systems,
    const std::optional<core::System>& auxiliary_template, const ScfOptions& options, int device_id,
    CudaDensityFittingJkPlan** cached_plan,
    const std::vector<initial_guess::OverlapOrthogonalizer*>* overlap_caches) {
  if (!options.preliminary_guess) return;
  for (std::size_t source = 0; source < results.size(); ++source) {
    auto& item = results[source];
    auto diagnostic = item.scf.preliminary_guess;
    if (diagnostic.outcome != initial_guess::PreliminaryOutcome::Used ||
        (item.status != GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
         item.status != GENERATIVEQC_STATUS_SCF_NOT_CONVERGED))
      continue;
    if (cached_plan && *cached_plan) {
      destroy_cuda_density_fitting_jk_plan(*cached_plan);
      *cached_plan = nullptr;
    }
    diagnostic.discarded_target_iterations = item.scf.iterations;
    diagnostic.discarded_target_fock_builds = item.scf.fock_builds;
    if (item.status != GENERATIVEQC_STATUS_SCF_NOT_CONVERGED)
      diagnostic.work_counters_complete = false;
    diagnostic.outcome = initial_guess::PreliminaryOutcome::TargetRetried;
    diagnostic.target_attempts = 2;
    auto cold_options = options;
    cold_options.preliminary_guess.reset();
    try {
      const auto auxiliary =
          density_fitting_auxiliary_for_geometry(auxiliary_template, systems[source]);
      item.scf = run_rhf_density_fitting_cuda_impl(
          systems[source], auxiliary, cold_options, device_id, nullptr,
          overlap_caches ? (*overlap_caches)[source] : nullptr);
      item.status =
          item.scf.converged ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
    } catch (const std::bad_alloc&) {
      item.status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const generativeqc::Error& error) {
      item.status = error.status();
      diagnostic.work_counters_complete = false;
    } catch (...) {
      item.status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      diagnostic.work_counters_complete = false;
    }
    item.scf.preliminary_guess = diagnostic;
  }
}
}  // namespace

ScfResult run_uhf_density_fitting_cuda(const core::System& system,
                                       const core::System& auxiliary_system,
                                       const ScfOptions& options, int device_id,
                                       const std::vector<double>* initial_density,
                                       initial_guess::OverlapOrthogonalizer* overlap_cache) {
  return run_uhf_density_fitting_cuda_impl(system, auxiliary_system, options, device_id,
                                           initial_density, overlap_cache);
}

std::vector<RhfBucketItem> run_rhf_density_fitting_cuda_bucket(
    const std::vector<core::System>& systems, const std::optional<core::System>& auxiliary_template,
    const ScfOptions& options, const std::vector<const std::vector<double>*>& initial_densities,
    int device_id, std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics) {
  auto results = run_rhf_density_fitting_cuda_bucket_impl(systems, auxiliary_template, options,
                                                          initial_densities, device_id, diagnostics,
                                                          nullptr, nullptr, nullptr);
  retry_df_huckel_items(results, systems, auxiliary_template, options, device_id, nullptr, nullptr);
  return results;
}

std::vector<RhfBucketItem> run_rhf_density_fitting_cuda_bucket_cached(
    CudaDensityFittingJkPlan** plan, const std::vector<core::System>& systems,
    const std::optional<core::System>& auxiliary_template, const ScfOptions& options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics,
    std::vector<std::optional<DensityFittingScfData>>* prepared_cache,
    const std::vector<initial_guess::OverlapOrthogonalizer*>* overlap_caches) {
  auto results = run_rhf_density_fitting_cuda_bucket_impl(systems, auxiliary_template, options,
                                                          initial_densities, device_id, diagnostics,
                                                          plan, prepared_cache, overlap_caches);
  retry_df_huckel_items(results, systems, auxiliary_template, options, device_id, plan,
                        overlap_caches);
  return results;
}

std::vector<RhfBucketItem> run_uhf_density_fitting_cuda_bucket(
    const std::vector<core::System>& systems, const std::optional<core::System>& auxiliary_template,
    const ScfOptions& options, const std::vector<const std::vector<double>*>& initial_densities,
    int device_id, std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics) {
  return run_uhf_density_fitting_cuda_bucket_impl(systems, auxiliary_template, options,
                                                  initial_densities, device_id, diagnostics,
                                                  nullptr, nullptr, nullptr);
}

std::vector<RhfBucketItem> run_uhf_density_fitting_cuda_bucket_cached(
    CudaDensityFittingJkPlan** plan, const std::vector<core::System>& systems,
    const std::optional<core::System>& auxiliary_template, const ScfOptions& options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics,
    std::vector<std::optional<DensityFittingScfData>>* prepared_cache,
    const std::vector<initial_guess::OverlapOrthogonalizer*>* overlap_caches) {
  return run_uhf_density_fitting_cuda_bucket_impl(systems, auxiliary_template, options,
                                                  initial_densities, device_id, diagnostics, plan,
                                                  prepared_cache, overlap_caches);
}

#endif  // GENERATIVEQC_HAS_CUDA

#if !GENERATIVEQC_HAS_CUDA
ScfResult run_cuda_independent_fock_strategy(const core::System&, const core::System*,
                                             const ScfOptions&, int, const std::vector<double>*) {
  throw std::runtime_error("CUDA Fock providers are unavailable in this build");
}

// Keep diagnostics identical to the CUDA backend's small persistent-ERI
// policy without exposing an implementation tuning threshold through the ABI.
constexpr std::size_t kDiagnosticPersistentEriAoLimit = 16;

CudaRhfBasisLayoutStats inspect_rhf_cuda_basis_layout(const std::vector<core::System>& systems) {
  if (systems.empty()) {
    throw std::invalid_argument("a CUDA RHF basis layout requires systems");
  }
  const std::size_t nbf = molecule::ao_count(systems.front());
  const std::size_t direct_nbf = molecule::cartesian_ao_count(systems.front());
  std::size_t shell_count = 0;
  std::size_t shell_pair_count = 0;
  std::size_t shell_quartet_count = 0;
  std::size_t unique_primitives = 0;
  std::size_t expanded_primitives = 0;
  for (const core::System& system : systems) {
    if (molecule::ao_count(system) != nbf || molecule::cartesian_ao_count(system) != direct_nbf) {
      throw std::invalid_argument("systems do not belong to one CUDA RHF bucket");
    }
    shell_count += system.shells.size();
    const std::size_t system_shell_pairs = system.shells.size() * (system.shells.size() + 1) / 2;
    shell_pair_count += system_shell_pairs;
    shell_quartet_count += system_shell_pairs * (system_shell_pairs + 1) / 2;
    for (const core::Shell& shell : system.shells) {
      unique_primitives += shell.primitives.size();
      expanded_primitives +=
          molecule::cartesian_count(shell.angular_momentum) * shell.primitives.size();
    }
  }
  const std::size_t ao_count = systems.size() * nbf;
  const std::size_t direct_ao_count = systems.size() * direct_nbf;
  const std::size_t device_basis_bytes =
      (systems.size() + 1) * sizeof(std::int64_t) +
      shell_count * (sizeof(std::int32_t) + sizeof(std::uint8_t)) +
      3 * (shell_count + 1) * sizeof(std::int64_t) +
      2 * (systems.size() + 1) * sizeof(std::int64_t) +
      shell_pair_count * 3 * sizeof(std::int32_t) +
      ao_count * (sizeof(std::int32_t) + sizeof(std::uint8_t) +
                  3 * molecule::kMaximumAoExpansionTerms * sizeof(std::uint8_t) +
                  molecule::kMaximumAoExpansionTerms * sizeof(double)) +
      direct_ao_count * (sizeof(std::int32_t) + 3 * sizeof(std::uint8_t) + sizeof(double)) +
      (direct_nbf == nbf || nbf <= kDiagnosticPersistentEriAoLimit
           ? 0
           : systems.size() * nbf * direct_nbf * sizeof(double)) +
      unique_primitives * 2 * sizeof(double);
  return {systems.size(),
          shell_count,
          shell_pair_count,
          shell_quartet_count,
          ao_count,
          unique_primitives,
          expanded_primitives,
          device_basis_bytes,
          detail::direct_topology_requires_bounded_streaming(shell_quartet_count),
          detail::direct_topology_requires_bounded_streaming(shell_quartet_count)
              ? detail::kBoundedDirectQueueCapacity
              : 0};
}

ScfResult run_rhf_cuda(const core::System&, const ScfOptions&, int, const std::vector<double>*,
                       std::shared_ptr<const integrals::ElectronInteractionSource>*,
                       CudaRhfSourceHandoff*) {
  throw std::runtime_error("the library was built without CUDA support");
}

ScfResult run_rhf_cuda_cached(CudaRhfBucketPlan**, const core::System&, const ScfOptions&, int,
                              const std::vector<double>*, bool* execution_plan_reused,
                              std::shared_ptr<const integrals::ElectronInteractionSource>*,
                              CudaRhfSourceHandoff*) {
  if (execution_plan_reused) *execution_plan_reused = false;
  throw std::runtime_error("the library was built without CUDA support");
}

bool reclaim_rhf_cuda_reference_plan(
    CudaRhfBucketPlan**, std::shared_ptr<const integrals::ElectronInteractionSource>&) noexcept {
  return false;
}

struct CudaRhfSourceHandoff;
ScfResult run_rhf_cuda_with_source(const core::System&, const ScfOptions&, int,
                                   const std::vector<double>*, CudaRhfSourceHandoff&) {
  throw std::runtime_error("the library was built without CUDA support");
}

std::size_t hf_cuda_owned_device_bytes(const CudaRhfBucketPlan*) noexcept { return 0; }

std::size_t hf_cuda_retained_numeric_bytes(const CudaRhfBucketPlan*) noexcept { return 0; }

ScfResult run_uhf_cuda(const core::System&, const ScfOptions&, int, const std::vector<double>*) {
  throw std::runtime_error("the library was built without CUDA support");
}

ScfResult run_rhf_density_fitting_cuda(const core::System&, const core::System&, const ScfOptions&,
                                       int, const std::vector<double>*,
                                       initial_guess::OverlapOrthogonalizer*) {
  throw std::runtime_error("the library was built without CUDA support");
}

ScfResult run_uhf_density_fitting_cuda(const core::System&, const core::System&, const ScfOptions&,
                                       int, const std::vector<double>*,
                                       initial_guess::OverlapOrthogonalizer*) {
  throw std::runtime_error("the library was built without CUDA support");
}

std::vector<RhfBucketItem> run_rhf_density_fitting_cuda_bucket(
    const std::vector<core::System>& systems, const std::optional<core::System>&, const ScfOptions&,
    const std::vector<const std::vector<double>*>&, int,
    std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics) {
  if (diagnostics != nullptr) diagnostics->clear();
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_rhf_density_fitting_cuda_bucket_cached(
    CudaDensityFittingJkPlan**, const std::vector<core::System>& systems,
    const std::optional<core::System>&, const ScfOptions&,
    const std::vector<const std::vector<double>*>&, int,
    std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics,
    std::vector<std::optional<DensityFittingScfData>>*,
    const std::vector<initial_guess::OverlapOrthogonalizer*>*) {
  if (diagnostics != nullptr) diagnostics->clear();
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_uhf_density_fitting_cuda_bucket(
    const std::vector<core::System>& systems, const std::optional<core::System>&, const ScfOptions&,
    const std::vector<const std::vector<double>*>&, int,
    std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics) {
  if (diagnostics != nullptr) diagnostics->clear();
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_uhf_density_fitting_cuda_bucket_cached(
    CudaDensityFittingJkPlan**, const std::vector<core::System>& systems,
    const std::optional<core::System>&, const ScfOptions&,
    const std::vector<const std::vector<double>*>&, int,
    std::vector<CudaDensityFittingMetricDiagnostic>* diagnostics,
    std::vector<std::optional<DensityFittingScfData>>*,
    const std::vector<initial_guess::OverlapOrthogonalizer*>*) {
  if (diagnostics != nullptr) diagnostics->clear();
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_rhf_cuda_bucket(const std::vector<core::System>& systems,
                                               const ScfOptions&,
                                               const std::vector<const std::vector<double>*>&, int,
                                               bool, bool) {
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_rhf_cuda_bucket_cached(
    CudaRhfBucketPlan**, const std::vector<core::System>& systems, const ScfOptions&,
    const std::vector<const std::vector<double>*>&, int, bool, bool) {
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_uhf_cuda_bucket(const std::vector<core::System>& systems,
                                               const ScfOptions&,
                                               const std::vector<const std::vector<double>*>&, int,
                                               bool, bool) {
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

std::vector<RhfBucketItem> run_uhf_cuda_bucket_cached(
    CudaRhfBucketPlan**, const std::vector<core::System>& systems, const ScfOptions&,
    const std::vector<const std::vector<double>*>&, int, bool, bool) {
  std::vector<RhfBucketItem> outputs(systems.size());
  for (RhfBucketItem& output : outputs) {
    output.status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return outputs;
}

void destroy_rhf_cuda_bucket_plan(CudaRhfBucketPlan*) noexcept {}

void set_rhf_cuda_bucket_warm_start_updates(CudaRhfBucketPlan*, bool) noexcept {}

void clear_rhf_cuda_bucket_warm_starts(CudaRhfBucketPlan*) noexcept {}

bool get_rhf_cuda_shell_class_profile(const CudaRhfBucketPlan*,
                                      CudaRhfShellClassProfile&) noexcept {
  return false;
}

bool get_rhf_cuda_ppps_queue_profile(const CudaRhfBucketPlan*, CudaPppsQueueProfile&) noexcept {
  return false;
}

bool get_rhf_cuda_eigensolver_diagnostic(const CudaRhfBucketPlan*,
                                         CudaEigensolverDiagnostic&) noexcept {
  return false;
}

bool get_rhf_cuda_inactive_eigensolver_profile(const CudaRhfBucketPlan*,
                                               CudaInactiveEigensolverProfile&) noexcept {
  return false;
}
#endif

}  // namespace generativeqc::scf
