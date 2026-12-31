#include "scf/cuda_fock_execution.hpp"

#include <cmath>
#include <limits>

#include "scf/cuda/df_jk_internal.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/metadata_upload.hpp"
#include "scf/cuda_density_fitting_device.hpp"
#include "scf/cuda_direct_jk_device.hpp"

namespace generativeqc::scf {
namespace {

bool exact_full_range(const FockTermSpec& term) noexcept {
  return !term.present ||
         (term.approximation == FockApproximation::Exact && term.op == FockOperator::FullRange);
}

bool exact_value_exchange(const FockTermSpec& term) noexcept {
  if (!term.present) return true;
  if (term.approximation != FockApproximation::Exact) return false;
  if (term.op == FockOperator::FullRange) return true;
  return (term.op == FockOperator::ShortRange || term.op == FockOperator::LongRange) &&
         term.omega >= 0.0;
}

bool fitted_full_range(const FockTermSpec& term) noexcept {
  return !term.present || (term.approximation == FockApproximation::DensityFitted &&
                           term.op == FockOperator::FullRange);
}

}  // namespace

PreparedCudaFockBinding prepared_cuda_fock_value_binding(const PreparedFockPlan& plan) noexcept {
  const auto& strategy = plan.strategy();
  if (strategy.backend != FockBackend::Cuda || strategy.spec.derivative_order > 1) return {};

  const bool exact =
      exact_full_range(strategy.spec.coulomb) && exact_value_exchange(strategy.spec.exchange);
  if (exact) {
    auto* source = plan.cuda_direct_source();
    if (!source) return {};
    const auto diagnostic = cuda_direct_jk_plan_diagnostic(source);
    if (!diagnostic.nbf) return {};
    return {cuda_direct_jk_device(source), cuda_direct_jk_stream(source), source, diagnostic.nbf,
            diagnostic.direct_nbf};
  }

  const bool fitted = fitted_full_range(strategy.spec.coulomb) &&
                      (fitted_full_range(strategy.spec.exchange) ||
                       (!strategy.spec.coulomb.present &&
                        strategy.spec.exchange.approximation == FockApproximation::DensityFitted &&
                        strategy.spec.exchange.op == FockOperator::LongRange &&
                        strategy.spec.exchange.omega > 0.0));
  if (!fitted) return {};
  auto* source = plan.cuda_fitted_source();
  if (!source || !plan.diagnostic().nbf) return {};
  return {cuda_density_fitting_device(source), cuda_density_fitting_stream(source), source,
          plan.diagnostic().nbf};
}

PreparedCudaFockBinding prepared_cuda_fock_binding(const PreparedFockPlan& plan) noexcept {
  if (plan.strategy().spec.derivative_order != 0) return {};
  return prepared_cuda_fock_value_binding(plan);
}

PreparedCudaOccupiedFockBinding prepared_cuda_occupied_fock_binding(
    const PreparedFockPlan& plan) noexcept {
  const auto execution = prepared_cuda_fock_binding(plan);
  const auto& strategy = plan.strategy();
  const auto& spec = strategy.spec;
  const bool full_range =
      spec.coulomb.present && fitted_full_range(spec.coulomb) && fitted_full_range(spec.exchange);
  const bool fitted_range = !spec.coulomb.present &&
                            spec.exchange.approximation == FockApproximation::DensityFitted &&
                            spec.exchange.op == FockOperator::LongRange && spec.exchange.omega > 0;
  if (!execution || strategy.backend != FockBackend::Cuda || spec.derivative_order != 0 ||
      !spec.exchange.present || (!full_range && !fitted_range) || !plan.cuda_fitted_source())
    return {};
  return {execution.device_id, execution.stream, execution.source_identity, execution.nbf,
          spec.spin == FockSpin::Unrestricted};
}

PreparedCudaOccupiedProjectionBinding prepared_cuda_occupied_projection_binding(
    const PreparedFockPlan& plan, std::size_t rank) noexcept {
  const auto execution = prepared_cuda_occupied_fock_binding(plan);
  auto* source = plan.cuda_fitted_source();
  if (!execution || execution.unrestricted || !source || !rank || !source->naux ||
      source->batch_size != 1 || source->completed_occupied_projection_rank != rank ||
      !source->projection_scratch_generation ||
      source->projection_scratch_generation == std::numeric_limits<std::uint64_t>::max() ||
      source->streamed || !source->resident_exchange_enabled || source->row_tile != source->nbf ||
      !source->three_center || !source->auxiliary_tile_values ||
      source->metric_full_rank.size() != 1 || !source->metric_full_rank[0] || rank > source->nbf ||
      rank > static_cast<std::size_t>(std::numeric_limits<int>::max()) / source->naux)
    return {};
  const bool packed = df_packed_pairs(source->value_storage.pairs);
  const bool complete_projection =
      packed ? rank <= source->value_storage.rank_capacity : source->auxiliary_tile == source->naux;
  if (!complete_projection) return {};
  return {execution.device_id,
          execution.stream,
          execution.source_identity,
          source->auxiliary_tile_values,
          source->nbf,
          source->naux,
          rank,
          source->projection_scratch_generation};
}

PreparedCudaDirectDerivativeBinding prepared_cuda_direct_derivative_binding(
    const PreparedFockPlan& plan) noexcept {
  const auto& strategy = plan.strategy();
  if (strategy.backend != FockBackend::Cuda || strategy.spec.derivative_order != 0) return {};
  auto* source = plan.cuda_direct_source();
  if (!source) return {};
  const auto diagnostic = cuda_direct_jk_plan_diagnostic(source);
  if (!diagnostic.nbf || !diagnostic.coordinates_per_item || diagnostic.derivative_order < 1)
    return {};
  return {cuda_direct_jk_device(source),
          cuda_direct_jk_stream(source),
          source,
          diagnostic.nbf,
          diagnostic.coordinates_per_item,
          diagnostic.device_bytes,
          diagnostic.derivative_order};
}

generativeqc_status execute_prepared_cuda_direct_rsh_energy_derivatives(
    const PreparedFockPlan& plan, const ResolvedFockBuild& long_range_correction,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& derivatives, std::string& detail) {
  const auto binding = prepared_cuda_direct_derivative_binding(plan);
  auto* source = plan.cuda_direct_source();
  const auto& primary = plan.strategy();
  const auto& p = primary.spec;
  const auto& c = long_range_correction.spec;
  if (!binding || !source) {
    detail = "prepared CUDA Fock owner did not retain Direct first-derivative capability";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const bool valid_primary = primary.backend == FockBackend::Cuda && p.derivative_order == 0 &&
                             p.coulomb.present &&
                             p.coulomb.approximation == FockApproximation::Exact &&
                             p.coulomb.op == FockOperator::FullRange && p.exchange.present &&
                             p.exchange.approximation == FockApproximation::Exact &&
                             p.exchange.op == FockOperator::FullRange;
  const bool valid_correction =
      long_range_correction.backend == FockBackend::Cuda && c.derivative_order == 0 &&
      c.spin == p.spin && !c.coulomb.present && c.exchange.present &&
      c.exchange.approximation == FockApproximation::Exact &&
      c.exchange.op == FockOperator::LongRange && c.exchange.omega > 0.0 &&
      long_range_correction.screening_tolerance == primary.screening_tolerance;
  if (!valid_primary || !valid_correction) {
    detail = "prepared CUDA RSH derivative plans have incompatible scientific identity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return execute_cuda_direct_rsh_energy_derivatives_item(
      source, 0, p.spin, p.coulomb.coefficient, p.exchange.coefficient,
      p.exchange.coefficient + c.exchange.coefficient, c.exchange.omega, density, beta, derivatives,
      detail);
}

generativeqc_status execute_prepared_cuda_direct_rsh_energy_derivatives_device(
    const PreparedFockPlan& plan, const ResolvedFockBuild& long_range_correction,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail) {
  const auto binding = prepared_cuda_direct_derivative_binding(plan);
  auto* source = plan.cuda_direct_source();
  const auto& primary = plan.strategy();
  const auto& p = primary.spec;
  const auto& c = long_range_correction.spec;
  if (!binding || !source) {
    detail = "prepared CUDA Fock owner did not retain Direct first-derivative capability";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const bool valid_primary = primary.backend == FockBackend::Cuda && p.derivative_order == 0 &&
                             p.coulomb.present &&
                             p.coulomb.approximation == FockApproximation::Exact &&
                             p.coulomb.op == FockOperator::FullRange && p.exchange.present &&
                             p.exchange.approximation == FockApproximation::Exact &&
                             p.exchange.op == FockOperator::FullRange;
  const bool valid_correction =
      long_range_correction.backend == FockBackend::Cuda && c.derivative_order == 0 &&
      c.spin == p.spin && !c.coulomb.present && c.exchange.present &&
      c.exchange.approximation == FockApproximation::Exact &&
      c.exchange.op == FockOperator::LongRange && c.exchange.omega > 0.0 &&
      long_range_correction.screening_tolerance == primary.screening_tolerance;
  if (!valid_primary || !valid_correction || matrix_elements != binding.nbf * binding.nbf) {
    detail = "prepared CUDA resident RSH derivative has incompatible scientific identity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  auto status = execute_cuda_direct_shell_rsh_energy_derivatives_device(
      source, p.spin, p.coulomb.coefficient, p.exchange.coefficient,
      p.exchange.coefficient + c.exchange.coefficient, c.exchange.omega, density, beta,
      matrix_elements, derivatives, detail);
  if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
    return execute_cuda_direct_rsh_energy_derivatives_device(
        source, p.spin, p.coulomb.coefficient, p.exchange.coefficient,
        p.exchange.coefficient + c.exchange.coefficient, c.exchange.omega, density, beta,
        matrix_elements, derivatives, detail);
  }
  return status;
}
generativeqc_status consume_prepared_cuda_direct_rsh_energy_derivatives_device(
    const PreparedFockPlan& plan, const ResolvedFockBuild& long_range_correction,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail, bool allow_spatial_default) {
  const auto binding = prepared_cuda_direct_derivative_binding(plan);
  auto* source = plan.cuda_direct_source();
  const auto& primary = plan.strategy();
  const auto& p = primary.spec;
  const auto& c = long_range_correction.spec;
  if (!binding || !source) {
    detail = "prepared CUDA Fock owner did not retain Direct first-derivative capability";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const bool valid_primary =
      primary.backend == FockBackend::Cuda && p.derivative_order == 0 && p.coulomb.present &&
      p.coulomb.approximation == FockApproximation::Exact &&
      p.coulomb.op == FockOperator::FullRange &&
      (!p.exchange.present || (p.exchange.approximation == FockApproximation::Exact &&
                               p.exchange.op == FockOperator::FullRange));
  const bool valid_correction =
      long_range_correction.backend == FockBackend::Cuda && c.derivative_order == 0 &&
      c.spin == p.spin && !c.coulomb.present && c.exchange.present &&
      c.exchange.approximation == FockApproximation::Exact &&
      c.exchange.op == FockOperator::LongRange && c.exchange.omega > 0.0 &&
      long_range_correction.screening_tolerance == primary.screening_tolerance;
  if (!valid_primary || !valid_correction || matrix_elements != binding.nbf * binding.nbf) {
    detail = "prepared CUDA resident RSH derivative has incompatible scientific identity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (p.exchange.present && c.exchange.omega == 0.3 && c.exchange.coefficient != 0.0 &&
      std::isfinite(p.exchange.coefficient / c.exchange.coefficient)) {
    // Preserve the host derivative adapter's specialized full/LR traversals.
    // Both callbacks borrow the same prepared stream: the consumer must copy
    // the full-range channels before the LR traversal reuses their storage.
    // Its existing RangeCorrection transport reconstructs SR = Full - LR;
    // neither a host force array nor another integral owner is needed.
    // The method owner authenticates the full-range composition for the
    // density-first s/p/d schedule; the LR traversal below is unchanged.
    const auto status = consume_prepared_cuda_direct_shell_full_range_derivatives_device(
        plan, density, beta, matrix_elements, consumer, detail, true, allow_spatial_default);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    return consume_cuda_direct_shell_rsh_energy_derivatives_device(
        source, p.spin, 0.0, 0.0, c.exchange.coefficient, c.exchange.omega, density, beta,
        matrix_elements,
        [&](const CudaDerivativeSourceView& value) {
          if (value.kind != CudaDerivativeSourceKind::RangeSeparatedJk || value.channels != 3)
            throw std::invalid_argument("LR provider returned incompatible source rows");
          auto correction = value;
          correction.kind = CudaDerivativeSourceKind::RangeCorrection;
          correction.values += 2 * correction.coordinates;
          correction.channels = 1;
          consumer(correction);
        },
        detail);
  }
  // Other radial schedules, and vanishing/too-small corrections for which
  // recomposition has no finite ratio, retain the complete fused source.
  const auto short_weight = p.exchange.present ? p.exchange.coefficient : 0.0;
  return consume_cuda_direct_shell_rsh_energy_derivatives_device(
      source, p.spin, p.coulomb.coefficient, short_weight, short_weight + c.exchange.coefficient,
      c.exchange.omega, density, beta, matrix_elements, consumer, detail);
}

generativeqc_status consume_prepared_cuda_direct_long_range_derivatives_device(
    const PreparedFockPlan& correction, const double* density, const double* beta,
    std::size_t matrix_elements, const CudaDerivativeSourceConsumer& consume, std::string& detail) {
  const auto binding = prepared_cuda_direct_derivative_binding(correction);
  const auto& spec = correction.strategy().spec;
  if (!binding || !consume || !density || spec.coulomb.present || !spec.exchange.present ||
      spec.exchange.approximation != FockApproximation::Exact ||
      spec.exchange.op != FockOperator::LongRange || !(spec.exchange.omega > 0) ||
      matrix_elements != binding.nbf * binding.nbf ||
      (spec.spin == FockSpin::Unrestricted ? !beta : beta != nullptr)) {
    detail = "invalid independent exact LR derivative lease";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return consume_cuda_direct_shell_rsh_energy_derivatives_device(
      correction.cuda_direct_source(), spec.spin, 0, 0, spec.exchange.coefficient,
      spec.exchange.omega, density, beta, matrix_elements,
      [&](const CudaDerivativeSourceView& value) {
        if (value.kind != CudaDerivativeSourceKind::RangeSeparatedJk || value.channels != 3)
          throw std::invalid_argument("LR provider returned incompatible source rows");
        auto lr = value;
        lr.kind = CudaDerivativeSourceKind::RangeCorrection;
        lr.values += 2 * lr.coordinates;
        lr.channels = 1;
        consume(lr);
      },
      detail);
}

generativeqc_status execute_prepared_cuda_direct_long_range_derivatives_device(
    const PreparedFockPlan& correction, const double* density, const double* beta,
    std::size_t matrix_elements, std::vector<double>& derivatives, std::string& detail) {
  derivatives.clear();
  const auto binding = prepared_cuda_direct_derivative_binding(correction);
  auto* source = correction.cuda_direct_source();
  const auto& model = correction.strategy();
  const auto& spec = model.spec;
  // The DF main owner is not allowed to act as a Direct LR source. An
  // independent correction must retain exactly its original radial identity,
  // screening/omega/coefficients and first-derivative device capability.
  const bool isolated_lr =
      model.backend == FockBackend::Cuda && spec.derivative_order == 0 && !spec.coulomb.present &&
      spec.exchange.present && spec.exchange.approximation == FockApproximation::Exact &&
      spec.exchange.op == FockOperator::LongRange && spec.exchange.omega > 0.0 &&
      std::isfinite(spec.exchange.omega) && std::isfinite(spec.exchange.coefficient);
  if (!binding || !source || !isolated_lr || density == nullptr ||
      matrix_elements != binding.nbf * binding.nbf ||
      (spec.spin == FockSpin::Unrestricted ? beta == nullptr : beta != nullptr)) {
    detail =
        "prepared LR derivative requires an isolated exact CUDA correction with a first-order "
        "lease";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  // The canonical Direct RSH consumer publishes [J, SR-K, LR-K]. Selecting
  // only its LR term with coefficients (0, 0, cLR) avoids a second radial
  // derivative implementation. The first two rows must be *exactly* zero:
  // silently accepting work from them could double-count DF primary J/K.
  std::vector<double> three_sources;
  auto status = execute_cuda_direct_shell_rsh_energy_derivatives_device(
      source, spec.spin, 0.0, 0.0, spec.exchange.coefficient, spec.exchange.omega, density, beta,
      matrix_elements, three_sources, detail);
  if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED)
    status = execute_cuda_direct_rsh_energy_derivatives_device(
        source, spec.spin, 0.0, 0.0, spec.exchange.coefficient, spec.exchange.omega, density, beta,
        matrix_elements, three_sources, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const auto coordinates = binding.coordinates_per_item;
  if (three_sources.size() != 3 * coordinates) {
    detail = "prepared LR derivative returned an incompatible source layout";
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
  for (std::size_t i = 0; i < three_sources.size(); ++i) {
    if (!std::isfinite(three_sources[i])) {
      detail = "prepared LR derivative is nonfinite";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    if (i < 2 * coordinates && three_sources[i] != 0.0) {
      detail = "prepared LR derivative unexpectedly published full-range or short-range work";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
  }
  derivatives.assign(three_sources.begin() + 2 * coordinates, three_sources.end());
  detail.clear();
  return GENERATIVEQC_STATUS_SUCCESS;
}

static bool prepared_full_range_derivative_domain(const PreparedFockPlan& plan,
                                                  std::size_t matrix_elements) {
  const auto binding = prepared_cuda_direct_derivative_binding(plan);
  auto* source = plan.cuda_direct_source();
  const auto& strategy = plan.strategy();
  const auto& spec = strategy.spec;
  return binding && source && strategy.backend == FockBackend::Cuda && spec.derivative_order == 0 &&
         spec.coulomb.present && spec.coulomb.approximation == FockApproximation::Exact &&
         spec.coulomb.op == FockOperator::FullRange &&
         (!spec.exchange.present || (spec.exchange.approximation == FockApproximation::Exact &&
                                     spec.exchange.op == FockOperator::FullRange)) &&
         matrix_elements == binding.nbf * binding.nbf;
}

generativeqc_status execute_prepared_cuda_direct_shell_full_range_derivatives_device(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, std::vector<double>& derivatives, std::string& detail,
    bool separate_sources, bool allow_spatial_default, DirectForcePrecisionRequest* precision) {
  if (!prepared_full_range_derivative_domain(plan, matrix_elements)) {
    detail = "prepared CUDA shell derivative has incompatible full-range scientific identity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const auto& spec = plan.strategy().spec;
  return execute_cuda_direct_shell_full_range_derivatives_device(
      plan.cuda_direct_source(), spec.spin, spec.coulomb.coefficient,
      spec.exchange.present ? spec.exchange.coefficient : 0.0, density, beta, matrix_elements,
      derivatives, detail, separate_sources, allow_spatial_default, precision);
}

generativeqc_status consume_prepared_cuda_direct_shell_full_range_derivatives_device(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, const CudaDerivativeSourceConsumer& consumer, std::string& detail,
    bool separate_sources, bool allow_spatial_default, DirectForcePrecisionRequest* precision) {
  if (!prepared_full_range_derivative_domain(plan, matrix_elements)) {
    detail = "prepared CUDA shell derivative has incompatible full-range scientific identity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const auto& spec = plan.strategy().spec;
  return consume_cuda_direct_shell_full_range_derivatives_device(
      plan.cuda_direct_source(), spec.spin, spec.coulomb.coefficient,
      spec.exchange.present ? spec.exchange.coefficient : 0.0, density, beta, matrix_elements,
      consumer, detail, separate_sources, allow_spatial_default, precision);
}

generativeqc_status enqueue_prepared_cuda_fock(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, double* coulomb, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, bool mixed_coulomb, std::string& detail,
    std::uint64_t* mixed_coulomb_work_count, bool mixed_exchange,
    const cuda_execution::MatrixLibraryResources* matrix_resources, bool allow_derivative_plan) {
  if (mixed_exchange && !mixed_coulomb) {
    detail = "mixed exchange requires the shared mixed Coulomb recurrence";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!mixed_coulomb && mixed_coulomb_work_count) {
    detail = "prepared CUDA Fock received a mixed-work counter for strict execution";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto binding = allow_derivative_plan ? prepared_cuda_fock_value_binding(plan)
                                             : prepared_cuda_fock_binding(plan);
  if (!binding) {
    detail = "prepared CUDA Fock owner has no single-provider resident value execution";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  auto* exact = plan.cuda_direct_source();
  auto* fitted = plan.cuda_fitted_source();
  if (exact) {
    if (fitted) {
      detail = "prepared CUDA Fock facade refuses mixed resident providers";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    auto value_spec = plan.strategy().spec;
    value_spec.derivative_order = 0;
    return mixed_coulomb
               ? enqueue_cuda_direct_jk_device_mixed_j(exact, value_spec, density, beta,
                                                       matrix_elements, coulomb, alpha_exchange,
                                                       beta_exchange, numerical_error, detail,
                                                       mixed_coulomb_work_count, mixed_exchange)
               : enqueue_cuda_direct_jk_device(exact, value_spec, density, beta, matrix_elements,
                                               coulomb, alpha_exchange, beta_exchange,
                                               numerical_error, detail, nullptr, matrix_resources);
  }

  if (!fitted) {
    detail = "prepared CUDA Fock source became unavailable";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (mixed_coulomb) {
    detail = "prepared density-fitted CUDA Fock does not support mixed Coulomb precision";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const auto& spec = plan.strategy().spec;
  const bool unrestricted = spec.spin == FockSpin::Unrestricted;
  const bool valid_outputs =
      (spec.coulomb.present ? coulomb != nullptr : coulomb == nullptr) &&
      (spec.exchange.present ? alpha_exchange != nullptr : alpha_exchange == nullptr) &&
      (spec.exchange.present && unrestricted ? beta_exchange != nullptr : beta_exchange == nullptr);
  if (matrix_elements != binding.nbf * binding.nbf || numerical_error == nullptr ||
      density == nullptr || (unrestricted ? beta == nullptr : beta != nullptr) || !valid_outputs) {
    detail = "prepared density-fitted CUDA Fock buffers, spin or dimensions are invalid";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto reset = cudaMemsetAsync(numerical_error, 0, sizeof(*numerical_error), binding.stream);
  if (reset != cudaSuccess) {
    detail =
        std::string("reset prepared density-fitted CUDA Fock status: ") + cudaGetErrorString(reset);
    return cuda_execution::source_cuda_status(reset);
  }

  const JkTermSelection terms{spec.coulomb.present, spec.exchange.present};
  return spec.spin == FockSpin::Unrestricted
             ? execute_cuda_density_fitting_uhf_jk_device(fitted, density, beta, coulomb,
                                                          alpha_exchange, beta_exchange, detail,
                                                          terms, FockMatrixLayout::RowMajor)
             : execute_cuda_density_fitting_rhf_jk_device(fitted, density, coulomb, alpha_exchange,
                                                          detail, terms,
                                                          FockMatrixLayout::RowMajor);
}

generativeqc_status enqueue_prepared_cuda_fock_proposal(const PreparedFockPlan& plan,
                                                        const double* density,
                                                        std::size_t matrix_elements,
                                                        double* coulomb, double* exchange,
                                                        int* numerical_error, double screening,
                                                        std::string& detail) {
  if (!prepared_cuda_fock_binding(plan) || !plan.cuda_direct_source() ||
      plan.cuda_fitted_source() || !exact_full_range(plan.strategy().spec.coulomb) ||
      !exact_full_range(plan.strategy().spec.exchange)) {
    detail = "provisional screening requires one exact Direct CUDA provider";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return enqueue_cuda_direct_jk_proposal_device(plan.cuda_direct_source(), plan.strategy().spec,
                                                density, matrix_elements, coulomb, exchange,
                                                numerical_error, screening, detail);
}

generativeqc_status enqueue_prepared_cuda_occupied_fock(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, const PreparedCudaOccupiedFockInput& occupied, double* coulomb,
    double* alpha_exchange, double* beta_exchange, int* numerical_error, std::string& detail,
    bool mixed_exchange, bool* executed_mixed_exchange) {
  if (executed_mixed_exchange) *executed_mixed_exchange = false;
  const auto binding = prepared_cuda_occupied_fock_binding(plan);
  auto* fitted = plan.cuda_fitted_source();
  if (!binding || !fitted) {
    detail = "prepared CUDA Fock owner has no occupied-factor fitted execution";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const bool unrestricted = binding.unrestricted;
  const bool with_coulomb = plan.strategy().spec.coulomb.present;
  const bool valid_factors =
      occupied.alpha_rank <= binding.nbf &&
      (!occupied.alpha_rank || occupied.alpha_coefficients != nullptr) &&
      (unrestricted ? occupied.beta_rank <= binding.nbf &&
                          (!occupied.beta_rank || occupied.beta_coefficients != nullptr)
                    : occupied.beta_rank == 0 && occupied.beta_coefficients == nullptr);
  const bool valid_buffers = matrix_elements == binding.nbf * binding.nbf && density != nullptr &&
                             (with_coulomb ? coulomb != nullptr : coulomb == nullptr) &&
                             alpha_exchange != nullptr && numerical_error != nullptr &&
                             (unrestricted ? beta != nullptr && beta_exchange != nullptr
                                           : beta == nullptr && beta_exchange == nullptr);
  if (!valid_factors || !valid_buffers) {
    detail = "prepared occupied fitted Fock buffers, factors, spin or dimensions are invalid";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  const auto reset = cudaMemsetAsync(numerical_error, 0, sizeof(*numerical_error), binding.stream);
  if (reset != cudaSuccess) {
    detail = std::string("reset prepared occupied fitted CUDA Fock status: ") +
             cudaGetErrorString(reset);
    return cuda_execution::source_cuda_status(reset);
  }

  if (with_coulomb) {
    const JkTermSelection coulomb_only{true, false};
    const auto status =
        unrestricted
            ? execute_cuda_density_fitting_uhf_jk_device(fitted, density, beta, coulomb, nullptr,
                                                         nullptr, detail, coulomb_only,
                                                         FockMatrixLayout::RowMajor)
            : execute_cuda_density_fitting_rhf_jk_device(fitted, density, coulomb, nullptr, detail,
                                                         coulomb_only, FockMatrixLayout::RowMajor);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }

  // The range owner carries its own transformed factors and metric. Occupied
  // contraction changes only the factorization of D, never the radial operator.
  bool alpha_mixed = false;
  auto status = cuda_df::build_occupied_exchange(
      *fitted, 0, occupied.alpha_coefficients, occupied.alpha_rank, true, unrestricted ? 1.0 : 2.0,
      alpha_exchange, detail, mixed_exchange, &alpha_mixed);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  bool beta_mixed = false;
  if (unrestricted) {
    status = cuda_df::build_occupied_exchange(*fitted, 0, occupied.beta_coefficients,
                                              occupied.beta_rank, true, 1.0, beta_exchange, detail,
                                              mixed_exchange, &beta_mixed);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  if (executed_mixed_exchange) *executed_mixed_exchange = alpha_mixed || beta_mixed;
  return status;
}

generativeqc_status enqueue_prepared_cuda_rsh_values(
    const PreparedFockPlan& plan, const ResolvedFockBuild& correction, const double* density,
    const double* beta, std::size_t matrix_elements, double* coulomb, double* full_alpha_exchange,
    double* full_beta_exchange, double* range_alpha_exchange, double* range_beta_exchange,
    int* primary_error, int* range_error, std::string& detail) {
  const auto binding = prepared_cuda_fock_binding(plan);
  auto* source = plan.cuda_direct_source();
  const auto& primary = plan.strategy();
  const auto& p = primary.spec;
  const auto& c = correction.spec;
  const bool valid_primary = binding && source && primary.backend == FockBackend::Cuda &&
                             p.derivative_order == 0 && p.coulomb.present &&
                             p.coulomb.approximation == FockApproximation::Exact &&
                             p.coulomb.op == FockOperator::FullRange && p.exchange.present &&
                             p.exchange.approximation == FockApproximation::Exact &&
                             p.exchange.op == FockOperator::FullRange;
  const bool valid_correction =
      correction.backend == FockBackend::Cuda && c.derivative_order == 0 && c.spin == p.spin &&
      !c.coulomb.present && c.exchange.present &&
      c.exchange.approximation == FockApproximation::Exact &&
      (c.exchange.op == FockOperator::ShortRange || c.exchange.op == FockOperator::LongRange) &&
      c.exchange.omega > 0.0 && correction.screening_tolerance == primary.screening_tolerance;
  if (!valid_primary || !valid_correction) {
    detail = "prepared CUDA RSH value plans have incompatible scientific identity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return enqueue_cuda_direct_rsh_values_device(source, p, c, density, beta, matrix_elements,
                                               coulomb, full_alpha_exchange, full_beta_exchange,
                                               range_alpha_exchange, range_beta_exchange,
                                               primary_error, range_error, detail);
}

generativeqc_status enqueue_prepared_cuda_exchange_correction(
    const PreparedFockPlan& plan, const ResolvedFockBuild& correction, const double* density,
    const double* beta, std::size_t matrix_elements, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, std::string& detail, bool mixed_exchange, std::uint64_t* mixed_work_count,
    const CudaDirectGeometryLr* geometry_lr, bool* executed_geometry_rys) {
  if (executed_geometry_rys) *executed_geometry_rys = false;
  const auto binding = prepared_cuda_fock_binding(plan);
  auto* source = plan.cuda_direct_source();
  const auto& primary = plan.strategy();
  const auto& spec = correction.spec;
  if (spec.exchange.approximation == FockApproximation::DensityFitted) {
    // A fitted correction owns its omega-specific metric and three-center
    // source. Dispatch that complete owner through the shared DF executor;
    // the Direct-only correction adapter cannot reproduce its Hamiltonian.
    if (!binding || !plan.cuda_fitted_source() || primary != correction || spec.coulomb.present ||
        !spec.exchange.present || spec.exchange.op != FockOperator::LongRange ||
        spec.exchange.omega <= 0.0 || mixed_exchange) {
      detail = "CUDA fitted range correction requires its matching FP64 LR owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    return enqueue_prepared_cuda_fock(plan, density, beta, matrix_elements, nullptr, alpha_exchange,
                                      beta_exchange, numerical_error, false, detail);
  }
  if (!binding || !source || correction.backend != FockBackend::Cuda ||
      spec.derivative_order != 0 || spec.spin != primary.spec.spin || spec.coulomb.present ||
      !spec.exchange.present || spec.exchange.approximation != FockApproximation::Exact ||
      (spec.exchange.op != FockOperator::LongRange &&
       spec.exchange.op != FockOperator::ShortRange) ||
      spec.exchange.omega <= 0.0 || correction.screening_tolerance != primary.screening_tolerance) {
    detail = "CUDA range correction is incompatible with the prepared primary Fock owner";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  if (mixed_exchange)
    return enqueue_cuda_direct_jk_device_mixed_j(source, spec, density, beta, matrix_elements,
                                                 nullptr, alpha_exchange, beta_exchange,
                                                 numerical_error, detail, mixed_work_count, true);
  if (geometry_lr && !beta && !beta_exchange && spec.exchange.op == FockOperator::LongRange)
    return enqueue_cuda_direct_geometry_lr(*geometry_lr, source, spec, density, matrix_elements,
                                           alpha_exchange, numerical_error, detail,
                                           executed_geometry_rys);
  return enqueue_cuda_direct_jk_device(source, spec, density, beta, matrix_elements, nullptr,
                                       alpha_exchange, beta_exchange, numerical_error, detail);
}

}  // namespace generativeqc::scf
