#include "hf/df_reference.hpp"

#include <stdexcept>
#include <utility>

#include "hf/df_reference_status.hpp"
#include "posthf/capacity.hpp"
#include "scf/cuda_df_gradient.hpp"
#include "scf/df_response_weights.hpp"
#include "scf/mean_field.hpp"

namespace generativeqc::hf {
#if GENERATIVEQC_HAS_CUDA
namespace {
/** The SCF plan receipt does not include the separately owned prepared cache. */
std::size_t retained_prepared_bytes(const scf::DensityFittingScfData& data) {
  using posthf::checked_add;
  using posthf::checked_mul;
  const auto& one = data.one_electron;
  const auto& raw = data.raw;
  std::size_t bytes = 0;
  for (const auto* values :
       {&one.overlap, &one.hcore, &one.eri, &one.overlap_derivative, &one.hcore_derivative,
        &one.eri_derivative, &one.nuclear_repulsion_derivative, &raw.metric, &raw.three_center,
        &raw.metric_derivative, &raw.three_center_derivative, &data.three_center.values,
        &data.three_center.auxiliary_major_values})
    bytes = checked_add(bytes, checked_mul(values->capacity(), sizeof(double)));
  for (const auto* source :
       {&data.df_gradient_orbital, &data.df_gradient_auxiliary, &data.one_electron_gradient_system})
    if (*source) bytes = checked_add(bytes, posthf::source_capacity(**source));
  return bytes;
}
}  // namespace
#endif

DFReference::~DFReference() {
#if GENERATIVEQC_HAS_CUDA
  scf::destroy_cuda_density_fitting_jk_plan(plan_);
#endif
}

scf::ScfResult DFReference::solve(const core::System& orbital, const core::System& auxiliary,
                                  scf::ScfOptions options, int device,
                                  const std::vector<double>* initial_density) {
#if GENERATIVEQC_HAS_CUDA
  if (plan_ || identity_) throw std::logic_error("DF reference owners are single-frame");
  const auto budget = options.reference_memory_budget_bytes;
  // The DF planner uses a separate cap for each side. Allow at most half the
  // endpoint budget across host and device for preparation and SCF together.
  const auto value_budget = budget / 4;
  if (!value_budget) throw std::length_error("DF reference has no numeric allowance");
  orbital_ = orbital;
  auxiliary_ = auxiliary;
  device_ = device;
  options.compute_forces = false;
  options.export_physical_reference = true;
  options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
  options.density_fitting_host_retry = false;
  options.density_fitting_memory_budget_bytes = value_budget;
  std::vector<scf::CudaDensityFittingMetricDiagnostic> diagnostics;
  auto results = scf::run_rhf_density_fitting_cuda_bucket_cached(
      &plan_, {*orbital_}, auxiliary_, options, {initial_density}, device, &diagnostics, &data_);
  require_df_reference_result(results);
  if (diagnostics.size() != 1 || data_.size() != 1 || !data_.front())
    throw std::logic_error("DF reference has no unique forward receipt and prepared cache");
  metric_diagnostic_ = diagnostics.front();
  auto result = std::move(results.front().scf);
  identity_.emplace(orbital, *result.reference);
  reference_ = result.reference;
  // The plan's resident bounds include lazy SCF storage. Setup scratch and
  // unused allowance are not carried into correlation; the cached host data
  // and geometry/frame copies still coexist with the plan.
  using posthf::checked_add;
  const auto plan_bytes =
      checked_add(metric_diagnostic_.host_resident_bytes, metric_diagnostic_.device_resident_bytes);
  const auto frame_bytes = checked_add(
      identity_->storage_bytes(),
      checked_add(posthf::source_capacity(*orbital_), posthf::source_capacity(*auxiliary_)));
  storage_bytes_ =
      checked_add(checked_add(plan_bytes, frame_bytes), retained_prepared_bytes(*data_.front()));
  if (storage_bytes_ > budget) throw std::length_error("DF reference exceeds numeric allowance");
  return result;
#else
  throw std::runtime_error("DF reference requires a CUDA-enabled build");
#endif
}

bool DFReference::matches(const core::System& system, const PhysicalReference& reference,
                          int device) const {
  return plan_ && identity_ && reference_.get() == &reference && reference.density_fitted &&
         device == device_ && identity_->matches(system, reference);
}

std::vector<double> DFReference::quadratic_gradient(std::span<const double> density,
                                                    std::size_t maximum_bytes) {
#if GENERATIVEQC_HAS_CUDA
  if (!identity_ || data_.size() != 1 || !data_[0] || !maximum_bytes)
    throw std::invalid_argument("unprepared DF reference derivative");
  const auto& data = *data_[0];
  const scf::DensityFittingDensityResponse term{density, 1.0, 0.25};
  std::vector<double> gradient;
  std::string detail;
  scf::DfGradientResources resources;
  const auto code = scf::execute_cuda_density_fitting_generated_force_response(
      plan_, 0, *orbital_, *auxiliary_, data.raw.three_center, data.raw.metric, {&term, 1}, 0,
      maximum_bytes / 2, 0, gradient, detail, &resources);
  if (code == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (code != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
  if (posthf::checked_add(resources.host_bytes, resources.device_bytes) > maximum_bytes)
    throw std::length_error("DF reference derivative exceeded admitted capacity");
  return gradient;
#else
  throw std::runtime_error("DF reference derivative requires CUDA");
#endif
}
}  // namespace generativeqc::hf
