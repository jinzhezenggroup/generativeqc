#include "scf/cuda/direct_jk_source_lease.hpp"

#include <algorithm>
#include <cmath>

#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/host_cache_budget.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/cuda/direct_jk_source_policy.hpp"
#include "scf/cuda/runtime_support.hpp"

namespace generativeqc::scf::cuda_execution {
namespace {
bool optional_refusal(generativeqc_status status) {
  return status == GENERATIVEQC_STATUS_OUT_OF_MEMORY ||
         status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
}

/** Zero refuses a combination without changing the raw source's contract. */
double combined_exchange_scale(FockBuildSpec full, FockBuildSpec range,
                               FockOperator source_operator, double omega) {
  if (source_operator != FockOperator::LongRange || full.spin != FockSpin::Restricted ||
      range.spin != FockSpin::Restricted || !full.exchange.present ||
      full.exchange.op != FockOperator::FullRange || full.exchange.omega != 0.0 ||
      range.coulomb.present || !range.exchange.present || range.exchange.op != source_operator ||
      range.exchange.omega != omega || !std::isfinite(full.exchange.coefficient) ||
      !std::isfinite(range.exchange.coefficient) || full.exchange.coefficient == 0.0 ||
      range.exchange.coefficient == 0.0 ||
      full.exchange.approximation != FockApproximation::Exact ||
      range.exchange.approximation != FockApproximation::Exact)
    return 0.0;
  const double scale = full.exchange.coefficient / range.exchange.coefficient;
  return std::isfinite(scale) ? scale : 0.0;
}
}  // namespace

DirectJkSourceLease::~DirectJkSourceLease() {
  // Consumers have retired captured borrowers; drain outstanding work before
  // releasing the immutable source and compensation scratch.
  if (stream_) (void)cudaStreamSynchronize(stream_);
  release_values();
}

void DirectJkSourceLease::release_values() noexcept {
  direct_.reset();
  if (scratch_) (void)runtime::resource_cuda_free(scratch_);
  if (error_) (void)runtime::resource_cuda_free(error_);
  if (census_) (void)runtime::resource_cuda_free(census_);
  scratch_ = nullptr;
  error_ = nullptr;
  census_ = nullptr;
  last_error_ = nullptr;
}

generativeqc_status DirectJkSourceLease::prepare(
    int device, const std::vector<core::System>& systems, unsigned maximum_iterations,
    std::size_t direct_nbf, std::size_t required, std::size_t budget, const char* selection_value,
    const char* trace_name, bool cold_phase, bool generic_fock, double screening,
    std::size_t value_ceiling, bool own_outputs, DirectJkSourceAutoPolicy auto_policy,
    std::uint32_t bucket_mask, unsigned spins, bool fit_buckets_to_capacity,
    std::size_t host_ceiling, std::uint32_t host_bucket_mask, std::size_t host_tile_bytes,
    std::size_t disk_ceiling, std::uint32_t disk_bucket_mask, const std::string& disk_directory,
    const DirectJkExchangeCombination* combination, bool require_shared_lr_population) {
  using namespace posthf;
  if (prepared_) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  prepared_ = true;
  if (spins != 1 && spins != 2) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if ((source_operator_ != FockOperator::FullRange &&
       source_operator_ != FockOperator::ShortRange &&
       source_operator_ != FockOperator::LongRange) ||
      !std::isfinite(source_omega_) || source_omega_ < 0.0 ||
      (source_operator_ == FockOperator::FullRange && source_omega_ != 0.0))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  runtime::df_progress::Scope trace(trace_name, "cuda_completed");
  const auto finish = [&](generativeqc_status status, bool admitted = false) {
    const auto diagnostic = cuda_direct_jk_plan_diagnostic(direct_.get());
    completed_values_ = diagnostic.resident_values_completed;
    runtime::df_progress::Scope::label("selection", selection_);
    runtime::df_progress::Scope::label("admission", reason_.c_str());
    runtime::df_progress::Scope::number("source_values_submitted",
                                        diagnostic.resident_values_submitted);
    runtime::df_progress::Scope::number("source_values_completed",
                                        diagnostic.resident_values_completed);
    runtime::df_progress::Scope::number("source_values_built", value_count_);
    runtime::df_progress::Scope::number("source_value_bytes", value_bytes_);
    runtime::df_progress::Scope::number("additional_numeric_capacity_bytes", capacity_bytes_);
    // A host publication allocation can refuse after every ERI has completed.
    // Observe that discarded work before retiring the unpublished provider.
    if (status != GENERATIVEQC_STATUS_SUCCESS || !admitted) release_values();
    trace.finish(status == GENERATIVEQC_STATUS_SUCCESS ? (admitted ? "accepted" : "refused")
                                                       : "failed");
    return status;
  };
  const auto refuse_optional = [&] {
    // Provider preparation may fail in metadata/scratch cudaMalloc before its
    // optional-value allocator clears last-error. Retire only that OOM, and
    // fence the borrowed stream so a concurrent execution fault cannot become
    // an apparently successful exact fallback.
    const auto pending = cudaGetLastError();
    const auto drain = cudaStreamSynchronize(stream_);
    if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
      return finish(cuda_status(pending));
    if (drain != cudaSuccess) return finish(cuda_status(drain));
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  };
  const auto selection = direct_jk_source_selection(selection_value);
  if (selection == DirectJkSourceSelection::disabled) {
    selection_ = "disabled";
    reason_ = "disabled";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  if (selection == DirectJkSourceSelection::invalid) {
    selection_ = "invalid";
    reason_ = "invalid resident value selection (expected auto, 0 or 1)";
    return finish(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  selection_ = selection == DirectJkSourceSelection::forced ? "forced" : "auto";
  if (bucket_mask >= (1U << 28)) {
    reason_ = "invalid resident bucket mask or value ceiling";
    return finish(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  if (require_shared_lr_population &&
      (bucket_mask != (1U << 28) - 1 || source_operator_ != FockOperator::LongRange ||
       mixed_recurrence_ || combination || host_ceiling || disk_ceiling)) {
    reason_ = "fitted LR cache requires the complete strict canonical GPU source";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  if (!bucket_mask || !value_ceiling) {
    reason_ = "no resident bucket selected";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  if (systems.size() != 1) return finish(GENERATIVEQC_STATUS_SUCCESS);
  const auto& system = systems.front();
  if (mixed_recurrence_ &&
      (spins != 1 || std::any_of(system.shells.begin(), system.shells.end(),
                                 [](const auto& shell) { return shell.angular_momentum > 2; }))) {
    reason_ = "mixed source requires restricted through-d values";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  const auto nbf = molecule::ao_count(system);
  if (selection == DirectJkSourceSelection::automatic) {
    unsigned maximum_angular = 0;
    for (const auto& shell : system.shells)
      maximum_angular = std::max(maximum_angular, shell.angular_momentum);
    if (const auto* refusal =
            direct_jk_source_auto_refusal(nbf, direct_nbf, maximum_iterations, maximum_angular,
                                          cold_phase, generic_fock, auto_policy, screening)) {
      reason_ = refusal;
      return finish(GENERATIVEQC_STATUS_SUCCESS);
    }
  }
  std::size_t primitives = 0;
  for (const auto& shell : system.shells)
    primitives = checked_add(primitives, shell.primitives.size());
  auto direct_bound = cuda_direct_coulomb_device_bytes(1, nbf, system.atoms.size(),
                                                       system.shells.size(), primitives, 0);
  if (screening > 0.0) {
    std::size_t layout_bytes = 0;
    const auto layout_status = cuda_direct_jk_resident_layout_device_bytes(
        systems.size(), direct_nbf, layout_bytes, reason_);
    if (optional_refusal(layout_status)) return refuse_optional();
    if (layout_status != GENERATIVEQC_STATUS_SUCCESS) return finish(layout_status);
    // Ordinary Direct admission may refuse optional rows and remain exact.
    // A compact source needs those rows, including transient sort/scan space.
    direct_bound = checked_add(direct_bound, layout_bytes);
  }
  matrix_elements_ = checked_mul(nbf, nbf);
  output_elements_ = own_outputs ? checked_mul(1U + spins, matrix_elements_) : 0;
  correction_elements_ = checked_mul(2U * spins, checked_mul(direct_nbf, direct_nbf));
  const auto scratch_bytes =
      checked_mul(checked_add(output_elements_, correction_elements_), sizeof(double));
  // Match the common response owner's conservative host-preparation inventory;
  // explicit scratch includes the diagnostic integer and last-action census.
  const auto bucket_layout_bytes = !mixed_recurrence_ && !fit_buckets_to_capacity &&
                                           bucket_mask == (1U << 28) - 1 &&
                                           source_operator_ == FockOperator::FullRange
                                       ? 0
                                       : checked_mul(systems.size(), 28 * sizeof(std::size_t));
  const auto overhead = checked_add(
      bucket_layout_bytes,
      checked_add(
          checked_add(checked_mul(5, direct_bound), checked_mul(6, source_capacity(system))),
          checked_add(scratch_bytes, sizeof(int) + 2 * sizeof(std::uint64_t))));
  const auto numeric_allowance = direct_jk_source_allowance(
      nbf, maximum_iterations, required, overhead, budget, value_ceiling, auto_policy);
  auto allowance = numeric_allowance;
  if (!allowance) {
    reason_ = "reuse or numeric capacity refusal";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  std::size_t available = 0, total = 0;
  auto error = cudaMemGetInfo(&available, &total);
  if (error != cudaSuccess) return finish(cuda_status(error));
  const auto device_overhead =
      checked_add(direct_bound, scratch_bytes + sizeof(int) + 2 * sizeof(std::uint64_t));
  // Leave room for allocator/context rounding; neither free memory nor this
  // reserve replaces the complete numeric admission above.
  const auto reserve = checked_add(device_overhead, 256ULL << 20);
  allowance = std::min(allowance, available > reserve ? available - reserve : 0);
  if (!allowance) {
    reason_ = "free device capacity refusal";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  CudaDirectJkPlan* raw = nullptr;
  CudaDirectJkDiagnostic diagnostic;
  capacity_bytes_ = overhead;
  auto status = create_cuda_direct_jk_resident_plan_on_stream(
      device, systems, screening, direct_bound, stream_, &raw, diagnostic, reason_,
      !mixed_recurrence_ && source_operator_ != FockOperator::FullRange);
  direct_.reset(raw);
  if (optional_refusal(status)) return refuse_optional();
  if (status != GENERATIVEQC_STATUS_SUCCESS) return finish(status);
  status = prepare_cuda_direct_jk_resident_layout(direct_.get(), reason_);
  if (optional_refusal(status)) return refuse_optional();
  if (status != GENERATIVEQC_STATUS_SUCCESS) return finish(status);
  diagnostic = cuda_direct_jk_plan_diagnostic(direct_.get());
  if (diagnostic.device_bytes > direct_bound ||
      diagnostic.host_preparation_bytes + diagnostic.host_bytes >
          checked_add(checked_mul(4, direct_bound), checked_mul(6, source_capacity(system)))) {
    reason_ = "Direct provider exceeded admitted inventory";
    return finish(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  }
  // The conservative preparation bound is charged to the complete numeric
  // budget. Once that storage exists, live free memory already excludes it;
  // reserve only the remaining scratch/diagnostics and the same runtime margin.
  error = cudaMemGetInfo(&available, &total);
  if (error != cudaSuccess) return finish(cuda_status(error));
  const auto remaining_reserve =
      checked_add(scratch_bytes + sizeof(int) + 2 * sizeof(std::uint64_t), 256ULL << 20);
  allowance = std::min(numeric_allowance,
                       available > remaining_reserve ? available - remaining_reserve : 0);
  source_value_count_ = cuda_direct_jk_resident_value_bytes(direct_.get()) / sizeof(double);
  source_screening_ = screening;
  auto selected_values =
      cuda_direct_jk_selected_resident_value_bytes(direct_.get(), bucket_mask) / sizeof(double);
  auto required_values =
      checked_mul(selected_values, mixed_recurrence_ ? sizeof(float) : sizeof(double));
  if (fit_buckets_to_capacity && required_values > allowance) {
    std::array<std::size_t, 28> bucket_bytes{};
    for (unsigned bucket = 0; bucket < bucket_bytes.size(); ++bucket)
      bucket_bytes[bucket] =
          checked_mul(cuda_direct_jk_selected_resident_value_bytes(direct_.get(), 1U << bucket) /
                          sizeof(double),
                      mixed_recurrence_ ? sizeof(float) : sizeof(double));
    bucket_mask = direct_jk_fit_resident_buckets(bucket_bytes, allowance, bucket_mask);
    selected_values =
        cuda_direct_jk_selected_resident_value_bytes(direct_.get(), bucket_mask) / sizeof(double);
    required_values =
        checked_mul(selected_values, mixed_recurrence_ ? sizeof(float) : sizeof(double));
  }
  runtime::df_progress::Scope::number("selected_source_bucket_mask", bucket_mask);
  const auto compensation_elements = cuda_direct_jk_compensation_elements(direct_.get(), spins);
  runtime::df_progress::Scope::number("required_source_value_bytes", required_values);
  runtime::df_progress::Scope::number("source_value_allowance_bytes", allowance);
  runtime::df_progress::Scope::number("free_device_bytes_after_preparation", available);
  runtime::df_progress::Scope::number("source_preparation_device_bound_bytes", direct_bound);
  runtime::df_progress::Scope::number("canonical_compensation_elements", compensation_elements);
  runtime::df_progress::Scope::number("required_compensation_elements", correction_elements_);
  const auto inverse_bytes = require_shared_lr_population
                                 ? checked_mul(checked_mul(direct_nbf, direct_nbf), sizeof(std::int32_t))
                                 : 0;
  runtime::df_progress::Scope::number("required_source_inverse_bytes", inverse_bytes);
  if (!canonical_lr_source_fits(required_values, inverse_bytes, allowance) ||
      compensation_elements != correction_elements_) {
    reason_ = "canonical domain or value capacity refusal";
    return finish(GENERATIVEQC_STATUS_SUCCESS);
  }
  // Admission is a transient peak, not retained storage. Keep the reservation
  // even when a later publication refuses and the exact fallback succeeds.
  capacity_bytes_ = checked_add(overhead, checked_add(required_values, inverse_bytes));
  error = runtime::resource_cuda_malloc(reinterpret_cast<void**>(&scratch_), scratch_bytes);
  if (error == cudaSuccess)
    error = runtime::resource_cuda_malloc(reinterpret_cast<void**>(&error_), sizeof(int));
  if (error == cudaSuccess)
    error = runtime::resource_cuda_malloc(reinterpret_cast<void**>(&census_),
                                          2 * sizeof(std::uint64_t));
  if (error != cudaSuccess) {
    reason_ = "optional scratch allocation refusal";
    if (error == cudaErrorMemoryAllocation) {
      const auto pending = cudaGetLastError();
      return finish(pending == cudaSuccess || pending == cudaErrorMemoryAllocation
                        ? GENERATIVEQC_STATUS_SUCCESS
                        : cuda_status(pending));
    }
    return finish(cuda_status(error));
  }
  runtime::df_progress::Scope::number(
      "source_values_requested",
      required_values / (mixed_recurrence_ ? sizeof(float) : sizeof(double)));
  runtime::df_progress::Scope::label("source_precision", mixed_recurrence_ ? "fp32" : "fp64");
  runtime::df_progress::Scope::number("admitted_optional_capacity_bytes", capacity_bytes_);
  // Incomplete or mixed sources keep their raw identity, including exact
  // uncached replay. Only a complete unpublished GPU allocation may bind both
  // radial terms before its first value is constructed.
  const double full_scale = combination && !mixed_recurrence_ && spins == 1 &&
                                    bucket_mask == (1U << 28) - 1 &&
                                    required_values / sizeof(double) == source_value_count_
                                ? combined_exchange_scale(combination->full, combination->range,
                                                          source_operator_, source_omega_)
                                : 0.0;
  runtime::df_progress::Scope::number("combined_source_build", full_scale != 0.0);
  runtime::df_progress::Scope::number("source_radial_terms", full_scale != 0.0 ? 2U : 1U);
  status =
      mixed_recurrence_
          ? prepare_cuda_direct_jk_mixed_resident_values(
                direct_.get(), allowance, reason_, source_operator_, source_omega_, bucket_mask)
          : prepare_cuda_direct_jk_range_resident_values(direct_.get(), allowance, bucket_mask,
                                                         source_operator_, source_omega_, reason_,
                                                         full_scale, require_shared_lr_population);
  if (optional_refusal(status)) {
    return refuse_optional();
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS) return finish(status);
  diagnostic = cuda_direct_jk_plan_diagnostic(direct_.get());
  value_bytes_ = diagnostic.resident_value_bytes;
  value_count_ = diagnostic.resident_value_count;
  if (full_scale != 0.0) {
    combined_exchange_ = true;
    combined_source_build_ = true;
    combined_full_term_ = combination->full.exchange;
    combined_range_term_ = combination->range.exchange;
  }
  // Direct construction may borrow a bounded inverse map within the source
  // allowance. Retain that conservative transient bound, not just live ERIs.
  capacity_bytes_ = checked_add(
      overhead, full_scale != 0.0 ? allowance : checked_add(value_bytes_, inverse_bytes));
  // The existing GPU selection has priority. Host capacity is additional,
  // explicitly bounded storage, including both pinned and device staging pairs.
  if (host_ceiling && !mixed_recurrence_ &&
      (source_operator_ == FockOperator::LongRange ||
       source_operator_ == FockOperator::FullRange) &&
      value_count_ < source_value_count_) {
    const auto used = checked_add(required, capacity_bytes_);
    const auto remaining = used < budget ? budget - used : 0;
    error = cudaMemGetInfo(&available, &total);
    if (error != cudaSuccess) return finish(cuda_status(error));
    constexpr std::size_t device_reserve = 256ULL << 20;
    const auto device_available = available > device_reserve ? available - device_reserve : 0;
    // Like the RHF response tier, leave at least half of each allowance for
    // values and descriptors after accounting for two pinned and two device
    // tiles. Clamp before charging staging: a large hint must not starve the
    // cache or overflow the device reservation.
    auto tile = std::min({host_tile_bytes, device_available / 2, host_ceiling / 4, remaining / 8});
    tile -= tile % sizeof(double);
    const auto host_allowance = tile ? std::min(host_ceiling, remaining - 2 * tile) : 0;
    if (host_allowance) {
      status = prepare_cuda_direct_jk_host_values(direct_.get(), host_allowance, device_available,
                                                  tile, host_bucket_mask, reason_);
      if (optional_refusal(status)) {
        // Roll back only the optional host tier. Do not discard a profitable
        // GPU source or hide a driver/numerical error behind Direct fallback.
        const auto pending = cudaGetLastError();
        const auto drain = cudaStreamSynchronize(stream_);
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
          return finish(cuda_status(pending));
        if (drain != cudaSuccess) return finish(cuda_status(drain));
      } else if (status != GENERATIVEQC_STATUS_SUCCESS) {
        return finish(status);
      }
    }
    host_value_bytes_ = cuda_direct_jk_host_value_bytes(direct_.get());
    host_capacity_bytes_ = cuda_direct_jk_host_capacity_bytes(direct_.get());
    value_count_ += host_value_bytes_ / sizeof(double);
    capacity_bytes_ = checked_add(capacity_bytes_, host_capacity_bytes_);
  }
  // Disk values are optional reconstructible storage, separate from numeric
  // RAM capacity. Existing GPU/RAM buckets and their staging always win first.
  if (disk_ceiling && !mixed_recurrence_ && value_count_ < source_value_count_ &&
      (source_operator_ == FockOperator::LongRange ||
       source_operator_ == FockOperator::FullRange)) {
    const auto used = checked_add(required, capacity_bytes_);
    const auto remaining = used < budget ? budget - used : 0;
    error = cudaMemGetInfo(&available, &total);
    if (error != cudaSuccess) return finish(cuda_status(error));
    const auto device_available = available > (256ULL << 20) ? available - (256ULL << 20) : 0;
    const auto staging_allowance = std::min(remaining, runtime::automatic_host_cache_bytes());
    status = prepare_cuda_direct_jk_disk_values(direct_.get(), disk_ceiling, device_available,
                                                staging_allowance, host_tile_bytes,
                                                disk_bucket_mask, disk_directory, reason_);
    if (optional_refusal(status)) {
      const auto pending = cudaGetLastError();
      const auto drain = cudaStreamSynchronize(stream_);
      if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
        return finish(cuda_status(pending));
      if (drain != cudaSuccess) return finish(cuda_status(drain));
    } else if (status != GENERATIVEQC_STATUS_SUCCESS) {
      return finish(status);
    }
    disk_value_bytes_ = cuda_direct_jk_disk_value_bytes(direct_.get());
    value_count_ += disk_value_bytes_ / sizeof(double);
    const auto total_host_capacity = cuda_direct_jk_host_capacity_bytes(direct_.get());
    capacity_bytes_ = checked_add(capacity_bytes_, total_host_capacity - host_capacity_bytes_);
    host_capacity_bytes_ = total_host_capacity;
  }
  runtime::df_progress::Scope::number("disk_source_value_bytes", disk_value_bytes_);
  runtime::df_progress::Scope::number("disk_source_build_write_bytes", disk_value_bytes_);
  runtime::df_progress::Scope::number("host_source_value_bytes", host_value_bytes_);
  runtime::df_progress::Scope::number("host_source_capacity_bytes", host_capacity_bytes_);
  runtime::df_progress::Scope::number("host_source_build_d2h_bytes", host_value_bytes_);

  if (host_value_bytes_ || disk_value_bytes_) {
    reason_ = "admitted FP64 GPU/RAM/disk values plus exact Direct buckets";
    return finish(GENERATIVEQC_STATUS_SUCCESS, true);
  }
  reason_ = combined_source_build_
                ? "admitted directly constructed coefficient-bound complete FP64 exchange source"
            : mixed_recurrence_
                ? (value_count_ == source_value_count_
                       ? "admitted phase-local canonical FP32 values with FP64 contraction"
                       : "admitted partial canonical FP32 values plus mixed Direct buckets")
                : (value_count_ == source_value_count_
                       ? "admitted phase-local canonical FP64 values"
                       : "admitted partial canonical FP64 values plus exact Direct buckets");
  return finish(GENERATIVEQC_STATUS_SUCCESS, true);
}

generativeqc_status DirectJkSourceLease::enqueue(FockBuildSpec spec, const double* density,
                                                 double* coulomb, double* exchange,
                                                 int* numerical_error, double screening,
                                                 std::string& detail, const double* beta,
                                                 double* beta_exchange) {
  if (combined_exchange_) {
    detail = "raw action cannot consume a coefficient-bound combined exchange source";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return enqueue_impl(spec, density, coulomb, exchange, numerical_error, screening, detail, beta,
                      beta_exchange);
}

generativeqc_status DirectJkSourceLease::combine_full_exchange(
    FockBuildSpec full, FockBuildSpec range, std::size_t maximum_transient_bytes) {
  if (combined_exchange_)
    return full.spin == FockSpin::Restricted && range.spin == FockSpin::Restricted &&
                   !range.coulomb.present && full.exchange == combined_full_term_ &&
                   range.exchange == combined_range_term_
               ? GENERATIVEQC_STATUS_SUCCESS
               : GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!active() || last_error_ || mixed_recurrence_ || value_count_ != source_value_count_ ||
      host_value_bytes_ || disk_value_bytes_)
    return GENERATIVEQC_STATUS_SUCCESS;
  const double scale = combined_exchange_scale(full, range, source_operator_, source_omega_);
  if (scale == 0.0 || maximum_transient_bytes < value_bytes_) return GENERATIVEQC_STATUS_SUCCESS;
  runtime::df_progress::Scope trace("cuda_ks_combined_range_source_prepare", "cuda_completed");
  std::size_t available = 0, total = 0;
  const auto error = cudaMemGetInfo(&available, &total);
  if (error != cudaSuccess) return cuda_status(error);
  constexpr std::size_t reserve = 512ULL << 20;
  if (available <= reserve || value_bytes_ > available - reserve) {
    trace.finish("capacity_refused");
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  const auto ceiling = std::min(maximum_transient_bytes, available - reserve);
  const auto previous_reason = reason_;
  const auto status =
      prepare_cuda_direct_jk_combined_range_values(direct_.get(), scale, ceiling, reason_);
  completed_values_ += cuda_direct_jk_plan_diagnostic(direct_.get()).resident_values_completed;
  if (optional_refusal(status)) {
    reason_ = previous_reason;
    trace.finish("capacity_refused");
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    trace.finish("failed");
    // A failed mutation cannot lend its poisoned values to a later raw action.
    release_values();
    return status;
  }
  combined_exchange_ = true;
  combined_full_term_ = full.exchange;
  combined_range_term_ = range.exchange;
  reason_ = "admitted coefficient-bound complete FP64 full/LR exchange source";
  runtime::df_progress::Scope::number("additional_full_source_values", source_value_count_);
  runtime::df_progress::Scope::number("retained_source_value_bytes", value_bytes_);
  runtime::df_progress::Scope::number("transient_source_allowance_bytes", ceiling);
  trace.finish("accepted");
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status DirectJkSourceLease::enqueue_combined_exchange(
    FockBuildSpec full, FockBuildSpec range, const double* density, double* exchange,
    int* numerical_error, double screening, std::string& detail) {
  if (!combined_exchange_ || full.spin != FockSpin::Restricted ||
      range.spin != FockSpin::Restricted || range.coulomb.present || !full.exchange.present ||
      full.exchange.op != FockOperator::FullRange || full.exchange.omega != 0.0 ||
      full.exchange != combined_full_term_ || range.exchange != combined_range_term_) {
    detail = "combined exchange source coefficient or operator identity mismatch";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return enqueue_impl(range, density, nullptr, exchange, numerical_error, screening, detail,
                      nullptr, nullptr);
}

generativeqc_status DirectJkSourceLease::enqueue_impl(FockBuildSpec spec, const double* density,
                                                      double* coulomb, double* exchange,
                                                      int* numerical_error, double screening,
                                                      std::string& detail, const double* beta,
                                                      double* beta_exchange) {
  if (!active()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  // An immutable lease never silently switches operator or range parameter.
  // This also prevents its census from treating fallback work as cache reuse.
  const bool matches = source_operator_ == FockOperator::FullRange
                           ? !spec.exchange.present || spec.exchange.op == FockOperator::FullRange
                           : !spec.coulomb.present && spec.exchange.present &&
                                 spec.exchange.op == source_operator_ &&
                                 spec.exchange.omega == source_omega_;
  if (!matches) {
    detail = "resident source radial identity mismatch";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  runtime::df_progress::Scope action("cuda_eri_source_action", "cuda_enqueued");
  runtime::df_progress::Scope::number("combined_full_lr_exchange", combined_exchange_);
  runtime::df_progress::Scope::number("radial_terms_per_exchange", combined_exchange_ ? 2U : 1U);
  runtime::df_progress::Scope::number("canonical_values", source_value_count_);
  runtime::df_progress::Scope::number(
      "gpu_cached_values", value_count_ - (host_value_bytes_ + disk_value_bytes_) / sizeof(double));
  runtime::df_progress::Scope::number("host_cached_values", host_value_bytes_ / sizeof(double));
  runtime::df_progress::Scope::number("direct_values_at_source_threshold",
                                      source_value_count_ - value_count_);
  runtime::df_progress::Scope::number("disk_cached_values", disk_value_bytes_ / sizeof(double));
  runtime::df_progress::Scope::number("disk_read_bytes", disk_value_bytes_);
  runtime::df_progress::Scope::number("host_h2d_bytes", host_value_bytes_ + disk_value_bytes_);
  auto* correction = scratch_ + output_elements_;
  last_error_ = numerical_error ? numerical_error : error_;
  if (mixed_recurrence_ && (spec.spin != FockSpin::Restricted || beta || beta_exchange)) {
    detail = "mixed resident source requires restricted density";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto status =
      mixed_recurrence_
          ? enqueue_cuda_direct_jk_mixed_resident_device(
                direct_.get(), spec, density, matrix_elements_, coulomb, exchange, correction,
                correction_elements_, last_error_, screening, census_, detail)
          : enqueue_cuda_direct_jk_compensated_device(
                direct_.get(), spec, density, matrix_elements_, coulomb, exchange, correction,
                correction_elements_, last_error_, screening, census_, detail, true, beta,
                beta_exchange);
  if (status == GENERATIVEQC_STATUS_SUCCESS) last_screening_ = screening;
  return status;
}

generativeqc_status DirectJkSourceLease::audit() {
  if (!active() || !last_error_) return GENERATIVEQC_STATUS_SUCCESS;
  int failure = 0;
  std::uint64_t census[2]{};
  auto error = cudaMemcpyAsync(&failure, last_error_, sizeof(int), cudaMemcpyDeviceToHost, stream_);
  if (error == cudaSuccess)
    error = cudaMemcpyAsync(census, census_, sizeof(census), cudaMemcpyDeviceToHost, stream_);
  // Host destinations must survive completion even on a failed submission.
  const auto drain = cudaStreamSynchronize(stream_);
  if (error != cudaSuccess) return cuda_status(error);
  if (drain != cudaSuccess) return cuda_status(drain);
  const auto uncached = source_value_count_ - value_count_;
  // Compact rows freeze the preparation predicate, not a stricter consumer
  // predicate. Every row is still visited; only Direct evaluations can shrink.
  const bool valid_evaluations = last_screening_ == source_screening_
                                     ? census[1] == uncached
                                     : last_screening_ > source_screening_ && census[1] <= uncached;
  if (failure || census[0] != source_value_count_ || !valid_evaluations)
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  return GENERATIVEQC_STATUS_SUCCESS;
}

void DirectJkSourceLease::observe_completed(std::size_t physical_focks) const noexcept {
  runtime::df_progress::Scope::label("phase_resident_values_selection", selection_);
  runtime::df_progress::Scope::label("resident_value_admission", reason_.c_str());
  runtime::df_progress::Scope::number("phase_resident_value_bytes", value_bytes_);
  runtime::df_progress::Scope::number("phase_host_value_bytes", host_value_bytes_);
  runtime::df_progress::Scope::number("phase_disk_value_bytes", disk_value_bytes_);
  runtime::df_progress::Scope::number("phase_disk_read_bytes_per_action", disk_value_bytes_);
  runtime::df_progress::Scope::number("phase_host_h2d_bytes_per_action",
                                      host_value_bytes_ + disk_value_bytes_);
  runtime::df_progress::Scope::number("phase_host_capacity_bytes", host_capacity_bytes_);
  runtime::df_progress::Scope::number("phase_resident_values_built", value_count_);
  runtime::df_progress::Scope::number("phase_canonical_source_values", source_value_count_);
  runtime::df_progress::Scope::number("phase_direct_values_per_action",
                                      active() ? source_value_count_ - value_count_ : 0);
  runtime::df_progress::Scope::number("phase_resident_fock_actions", active() ? physical_focks : 0);
  runtime::df_progress::Scope::number("phase_additional_numeric_capacity_bytes", capacity_bytes_);
}

}  // namespace generativeqc::scf::cuda_execution
