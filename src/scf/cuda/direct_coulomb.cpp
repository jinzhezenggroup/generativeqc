#include "scf/cuda/direct_coulomb.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "runtime/cuda_target_info.hpp"
#include "runtime/resource_cuda.cuh"
#include "runtime/resource_usage.hpp"
#include "scf/aot_shell_registry.hpp"
#include "scf/cuda/basis_transform_kernels.hpp"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/direct_bounded_dddd.hpp"
#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_density_bounds.hpp"
#include "scf/cuda/direct_fock_lowering.hpp"
#include "scf/cuda/direct_jk_kernels.hpp"
#include "scf/cuda/direct_pair_cache.hpp"
#include "scf/cuda/direct_rys_derivatives.hpp"
#include "scf/cuda/direct_rys_values.hpp"
#include "scf/cuda/direct_schwarz_kernels.hpp"
#include "scf/cuda/metadata_upload.hpp"
#include "scf/cuda/queue_plan.hpp"
#include "scf/cuda/structured_matrix.hpp"
#include "scf/cuda_direct_jk.hpp"

namespace generativeqc::scf::cuda_execution {
namespace {
void check(cudaError_t error) {
  if (error != cudaSuccess) throw error;
}
std::size_t product(std::size_t a, std::size_t b) { return runtime::size_mul(a, b); }
unsigned blocks(std::size_t elements) { return static_cast<unsigned>((elements + 127) / 128); }

/** Both planes belong to the admitted J owner, never to a K/force borrower. */
runtime::CompensatedOutput generated_coulomb_output(const GeneratedCoulombPlan& plan) {
  const auto elements = product(product(static_cast<std::size_t>(plan.batch.batch_size),
                                        static_cast<std::size_t>(plan.batch.direct_nbf)),
                                static_cast<std::size_t>(plan.batch.direct_nbf));
  return {plan.coulomb, plan.coulomb + elements};
}
}  // namespace

void configure_direct_weighted_force_response(DeviceBatch& batch) noexcept {
  const auto* selector = std::getenv("GENERATIVEQC_DIRECT_WEIGHTED_FORCE_RESPONSES");
  batch.direct_force_relative_response =
      select_direct_weighted_force_response(selector ? selector : "");
  const auto* separable = std::getenv("GENERATIVEQC_DIRECT_FORCE_PAIR_SEPARABLE");
  // Capture the exact-pair preference once; source-specific proof and finite
  // checks still precede publication, with the strict nuclear worker as fallback.
  batch.direct_force_pair_separable = !separable || std::string_view(separable) == "1";
  const auto* long_range = std::getenv("GENERATIVEQC_DIRECT_LR_WEIGHTED_FORCES");
  batch.direct_force_lr_weighted = !long_range || std::string_view(long_range) == "1";
}

bool direct_fp32_block_screening_requested() noexcept {
  const auto* selection = std::getenv("GENERATIVEQC_DIRECT_FP32_BLOCK_SCREENING");
  return selection && std::string_view(selection) == "1";
}

void configure_direct_block_screening(DeviceBatch& batch) noexcept {
  batch.direct_fp32_block_screening = direct_fp32_block_screening_requested();
}

void configure_direct_coulomb_recurrence(DeviceBatch& batch) noexcept {
  configure_direct_block_screening(batch);
  configure_direct_weighted_force_response(batch);
  batch.direct_coulomb_reachable = cuda_policy::direct_coulomb_reachable_mode();
  batch.direct_hermite_convolution = cuda_policy::direct_hermite_convolution_mode();
  batch.direct_pair_materialized_values = cuda_policy::direct_pair_materialized_values_requested();
  batch.direct_pair_materialized_derivatives =
      cuda_policy::direct_pair_materialized_derivatives_requested();
  batch.direct_pair_cooperative_derivatives =
      cuda_policy::direct_pair_cooperative_derivatives_requested();
  const auto* page = std::getenv("GENERATIVEQC_EXPERIMENT_ORDER7_FORCE_PAGE");
  batch.direct_order_seven_page_size = select_direct_order_seven_page_size(page ? page : "");
  const auto* dddd = std::getenv("GENERATIVEQC_EXPERIMENT_DDDD_FORCE_CLASS_MAJOR");
  // The existing class-major owner avoids rescanning unrelated pair classes.
  // Its materialized-cache, angular-domain and topology guards still select
  // the original generic fallback when this owner cannot execute. Keep the
  // historical diagnostic spelling as an explicit opt-out / forced-path knob.
  batch.direct_dddd_force_class_major = !dddd || std::string_view(dddd) == "1";
  const auto* census = std::getenv("GENERATIVEQC_DIRECT_FORCE_CENSUS");
  const auto* split = std::getenv("GENERATIVEQC_DIRECT_FORCE_CENSUS_SPLIT_LOW");
  batch.direct_force_split_low = census && *census && split && std::string_view(split) == "1";
}

GeneratedCoulombPlan::~GeneratedCoulombPlan() {
  // The outer provider still owns this stream and all borrowed geometry.
  if (stream) (void)cudaStreamSynchronize(stream);
  for (void* pointer : allocations) (void)runtime::resource_cuda_free(pointer);
}

std::unique_ptr<GeneratedCoulombPlan> prepare_generated_coulomb(
    const HostBatch& host, DeviceBatch borrowed, cudaStream_t stream, int device, double screening,
    std::size_t budget, bool allow_bounded_shell_fallback,
    detail::BoundedDirectHostSchedule* bounded_schedule) try {
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, device));
  generated::select_profile_for_device(device, properties.major, properties.minor);
  const auto schedule = cuda_policy::resolve_direct_jk_schedule_policy(
      runtime::cuda_target_info_from_properties(properties));
  const auto present = present_direct_shell_class_mask(host);
  const auto generated_mask =
      generated::enabled_fock_shell_class_mask() & kGeneratedStreamingFockShellClassMask;
  const auto value_mask = generated_mask | kNativeStreamingFockShellClassMask;
  const auto value_class_mask = present & value_mask;
  const bool value_capability = value_class_mask == present;
  if (!value_capability && !allow_bounded_shell_fallback) return {};
  std::vector<std::uint32_t> order, offsets;
  if (!make_bounded_stream_shell_pair_order(host, order, offsets)) return {};
  const std::size_t batch = borrowed.batch_size;
  const auto matrix = product(product(batch, host.nbf), host.nbf);
  const auto cartesian = product(product(batch, host.direct_nbf), host.direct_nbf);
  const auto rectangular = product(product(batch, host.nbf), host.direct_nbf);
  // The HF packer omits C for Cartesian and tiny persistent-ERI systems.
  // Reconstruct only that metadata from its existing normalized AO expansion;
  // no basis/recurrence equations are introduced by this runtime adapter.
  std::vector<double> expanded_transform;
  const auto* transform = &host.ao_to_direct_transform;
  if (transform->empty()) {
    expanded_transform.assign(rectangular, 0.0);
    for (std::size_t ao = 0; ao < batch * host.nbf; ++ao) {
      const auto shell = host.ao_shells[ao];
      const auto system = ao / host.nbf;
      for (unsigned term = 0; term < host.ao_term_counts[ao]; ++term) {
        const auto term_index = ao * 3 + term;
        for (auto source = host.shell_direct_ao_offsets[shell];
             source < host.shell_direct_ao_offsets[shell + 1]; ++source) {
          if (!std::equal(host.ao_term_angular.begin() + term_index * 3,
                          host.ao_term_angular.begin() + term_index * 3 + 3,
                          host.direct_ao_angular.begin() + source * 3))
            continue;
          const auto column = static_cast<std::size_t>(source) - system * host.direct_nbf;
          expanded_transform[system * host.nbf * host.direct_nbf + ao % host.nbf +
                             column * host.nbf] =
              host.ao_term_coefficients[term_index] / host.direct_ao_coefficients[source];
        }
      }
    }
    transform = &expanded_transform;
  }
  const auto pairs = host.shell_pair_first.size();
  std::vector<std::int32_t> projection_spans;
  std::size_t projection_span_elements = 0;
  for (bool public_rows : {true, false}) {
    const auto dimension = public_rows ? host.nbf : host.direct_nbf;
    const auto target_dimension = public_rows ? host.direct_nbf : host.nbf;
    const auto& ao_shells = public_rows ? host.ao_shells : host.direct_ao_shells;
    const auto& shell_offsets = public_rows ? host.shell_direct_ao_offsets : host.shell_ao_offsets;
    for (std::size_t item = 0; item < batch; ++item)
      for (std::size_t ao = 0; ao < dimension; ++ao) {
        const auto shell = ao_shells[item * dimension + ao];
        const auto begin = shell_offsets[shell] - item * target_dimension;
        const auto end = shell_offsets[shell + 1U] - item * target_dimension;
        if (begin >= end || end > target_dimension)
          throw std::logic_error("invalid generated J projection span");
        projection_spans.push_back(static_cast<std::int32_t>(begin));
        projection_spans.push_back(static_cast<std::int32_t>(end));
        projection_span_elements += end - begin;
      }
  }
  const auto primitive_pairs = static_cast<std::size_t>(host.shell_pair_primitive_offsets.back());
  const auto classes = detail::kDirectQuartetShellClassCount;
  constexpr std::size_t pair_classes = detail::kDirectShellPairClassCount;
  std::size_t required = 0;
  const auto charge = [&](std::size_t count, std::size_t width) {
    required = runtime::size_add(required, product(count, width));
  };
#define COULOMB_METADATA(F)        \
  F(system_shell_offsets);         \
  F(system_shell_pair_offsets);    \
  F(shell_ao_offsets);             \
  F(shell_direct_ao_offsets);      \
  F(shell_pair_systems);           \
  F(shell_pair_first);             \
  F(shell_pair_second);            \
  F(shell_pair_primitive_offsets); \
  F(direct_ao_shells);             \
  F(direct_ao_angular);            \
  F(direct_ao_coefficients)
#define COUNT(field) charge(host.field.size(), sizeof(host.field[0]))
  COULOMB_METADATA(COUNT);
#undef COUNT
  charge(rectangular, sizeof(double));  // C is also present for identity transforms.
  charge(projection_spans.size(), sizeof(std::int32_t));
  charge(order.size() + offsets.size(), sizeof(std::uint32_t));
  charge(primitive_pairs, sizeof(PrimitivePairData));
  charge(cartesian, 4 * sizeof(double));  // Density, J, J correction and Cartesian Schwarz.
  charge(rectangular, sizeof(double));
  charge(matrix, 2 * sizeof(double));  // Total spin density and zero one-electron term.
  charge(pairs, sizeof(double));
  charge(pairs, sizeof(ShellPairDensityBounds));
  charge(batch, sizeof(double));
  charge(product(batch, pair_classes), sizeof(double));
  charge(batch, sizeof(std::uint8_t));
  charge(classes, sizeof(std::uint32_t));
  charge(1, sizeof(GeneratedShellPairStream));
  if (required > budget || cartesian > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return {};
  auto plan = std::make_unique<GeneratedCoulombPlan>();
  plan->batch = borrowed;
  // This geometry owner must not write another owner's optional metadata.
  // The exchange layer installs its own charged caches when it needs them.
  plan->batch.direct_fp32_block_bounds = nullptr;
  plan->batch.direct_fp32_density_bounds = nullptr;
  configure_direct_coulomb_recurrence(plan->batch);
  if (!host.shell_angular.empty())
    plan->batch.direct_maximum_shell_angular =
        *std::max_element(host.shell_angular.begin(), host.shell_angular.end());
  plan->batch.total_shell_pairs = pairs;
  plan->stream = stream;
  plan->fp32_fp64_ratio = properties.singleToDoublePrecisionPerfRatio;
  plan->screening = screening;
  plan->class_mask = present;
  plan->value_class_mask = value_class_mask;
  plan->rys_fock_mask = prepare_direct_fock_rys_mask(false) & value_class_mask;
  plan->value_capability = value_capability;
  // Reuse the target-legal HF worker and recurrence-stack policy; a prepared
  // KS owner must not rely on an earlier HF call having raised the CUDA limit.
  plan->worker_blocks = static_cast<unsigned>(properties.multiProcessorCount) *
                        schedule.persistent_quartet_warps_per_sm;
  try {
    // Growing the optional recurrence stack can reserve device memory too.
    // Keep that failure on the same bounded fallback path as explicit buffers.
    // Through-d value and derivative consumers are qualified at 16 KiB. The
    // larger f/unknown ceiling otherwise costs several GiB of driver backing
    // on large GPUs, even when the selected recurrence never needs it.
    const auto required_stack =
        plan->batch.direct_maximum_shell_angular <= 2
            ? std::min(schedule.cuda_stack_limit_bytes, std::size_t{16} << 10)
            : schedule.cuda_stack_limit_bytes;
    check(plan->stack_lease.acquire(required_stack));
    auto allocate = [&](std::size_t count, std::size_t width, const void* values = nullptr) {
      void* pointer{};
      const auto bytes = product(count, width);
      check(runtime::resource_cuda_malloc(&pointer, bytes));
      try {
        plan->allocations.push_back(pointer);
      } catch (...) {
        (void)runtime::resource_cuda_free(pointer);
        throw;
      }
      plan->device_bytes += bytes;
      if (values) check(cudaMemcpyAsync(pointer, values, bytes, cudaMemcpyHostToDevice, stream));
      return pointer;
    };
#define UPLOAD(field)                                           \
  plan->batch.field = static_cast<decltype(plan->batch.field)>( \
      allocate(host.field.size(), sizeof(host.field[0]), host.field.data()))
    COULOMB_METADATA(UPLOAD);
#undef UPLOAD
#undef COULOMB_METADATA
    plan->batch.ao_to_direct_transform =
        static_cast<const double*>(allocate(transform->size(), sizeof(double), transform->data()));
    plan->projection_spans = static_cast<const std::int32_t*>(
        allocate(projection_spans.size(), sizeof(std::int32_t), projection_spans.data()));
    plan->projection_span_elements = projection_span_elements;
    plan->projection_dense_elements = product(2, rectangular);
    auto* primitive_cache =
        static_cast<PrimitivePairData*>(allocate(primitive_pairs, sizeof(PrimitivePairData)));
    plan->batch.shell_primitive_pairs = primitive_cache;
    auto doubles = [&](std::size_t count) {
      return static_cast<double*>(allocate(count, sizeof(double)));
    };
    plan->density = doubles(cartesian);
    plan->coulomb = doubles(product(cartesian, 2U));
    plan->schwarz = doubles(cartesian);
    plan->temporary = doubles(rectangular);
    plan->total_density = doubles(matrix);
    plan->zero = doubles(matrix);
    plan->shell_bounds = doubles(pairs);
    plan->shell_pair_density_bounds =
        static_cast<ShellPairDensityBounds*>(allocate(pairs, sizeof(ShellPairDensityBounds)));
    plan->system_density_bounds = doubles(batch);
    plan->system_pair_density_bounds = doubles(product(batch, pair_classes));
    plan->active = static_cast<std::uint8_t*>(allocate(batch, sizeof(std::uint8_t)));
    plan->heads = static_cast<std::uint32_t*>(allocate(classes, sizeof(std::uint32_t)));
    check(cudaMemsetAsync(plan->active, 1, batch, stream));
    check(cudaMemsetAsync(plan->zero, 0, matrix * sizeof(double), stream));
    check(cudaMemsetAsync(plan->shell_bounds, 0, pairs * sizeof(double), stream));
    launch_build_shell_primitive_pair_cache_kernel(static_cast<unsigned>(pairs),
                                                   detail::kDirectQuartetThreads, 0, stream,
                                                   plan->batch, primitive_cache);
    check(cudaGetLastError());
    const auto cartesian_pairs = host.direct_nbf * (host.direct_nbf + 1) / 2;
    launch_build_schwarz_and_shell_pair_bounds_packed_kernel(
        static_cast<unsigned>(batch * cartesian_pairs), kSchwarzThreads, 0, stream, plan->batch,
        cartesian_pairs, plan->schwarz, plan->shell_bounds);
    check(cudaGetLastError());
    std::vector<double> bounds(pairs);
    check(cudaMemcpyAsync(bounds.data(), plan->shell_bounds, pairs * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (double bound : bounds)
      if (!std::isfinite(bound)) throw std::runtime_error("nonfinite generated J Schwarz bound");
    // Reuse the required geometry readback, not a new force-time download.
    if (bounded_schedule)
      *bounded_schedule =
          detail::make_bounded_direct_schedule(host.system_shell_pair_offsets, bounds, screening);
    // Descending bounds are a correctness precondition for generated ket-tail
    // termination, not just a performance ordering. Sort every class/system.
    for (std::size_t cls = 0; cls < detail::kDirectShellPairClassCount; ++cls)
      for (std::size_t item = 0; item < batch; ++item) {
        const auto index = cls * (batch + 1) + item;
        std::stable_sort(order.begin() + offsets[index], order.begin() + offsets[index + 1],
                         [&](auto a, auto b) { return bounds[a] > bounds[b]; });
      }
    const auto* device_order =
        static_cast<const std::uint32_t*>(allocate(order.size(), sizeof(order[0]), order.data()));
    const auto* device_offsets = static_cast<const std::uint32_t*>(
        allocate(offsets.size(), sizeof(offsets[0]), offsets.data()));
    plan->pair_order = device_order;
    plan->pair_class_offsets = device_offsets;
    const auto& b = plan->batch;
    const GeneratedShellPairStream topology{
        b.batch_size,
        static_cast<std::uint32_t>(b.direct_nbf),
        b.system_shell_offsets,
        b.system_shell_pair_offsets,
        b.shell_atoms,
        b.shell_angular,
        b.shell_direct_ao_offsets,
        b.shell_primitive_offsets,
        b.shell_pair_systems,
        b.shell_pair_first,
        b.shell_pair_second,
        plan->pair_order,
        plan->pair_class_offsets,
        plan->shell_bounds,
        reinterpret_cast<const detail::GeneratedShellPairDensityBounds*>(
            plan->shell_pair_density_bounds),
        plan->system_density_bounds,
        plan->system_pair_density_bounds,
        nullptr,
        plan->active,
        detail::GeneratedFockConsumer::Coulomb};
    plan->topology =
        static_cast<GeneratedShellPairStream*>(allocate(1, sizeof(topology), &topology));
    check(cudaStreamSynchronize(stream));
    if (plan->device_bytes != required) throw std::logic_error("generated J inventory drift");
    plan->host_preparation_bytes =
        sizeof(*plan) + runtime::vector_capacities(plan->allocations, order, offsets, bounds,
                                                   expanded_transform, projection_spans);
    if (bounded_schedule)
      plan->host_preparation_bytes = runtime::size_add(
          plan->host_preparation_bytes,
          runtime::vector_capacities(bounded_schedule->pair_order, bounded_schedule->block_prefix));
    return plan;
  } catch (cudaError_t error) {
    if (error != cudaErrorMemoryAllocation) throw;
    // The optional owner drains and releases itself before the generic path
    // resumes. A failed allocation must not poison later launch checks.
    (void)cudaGetLastError();
    return {};
  } catch (const std::bad_alloc&) {
    return {};
  }
} catch (const std::bad_alloc&) {
  // Host topology, transform and owner allocations are optional too.
  return {};
}

GeneratedExchangePlan::~GeneratedExchangePlan() {
  if (shared && shared->stream) (void)cudaStreamSynchronize(shared->stream);
  for (void* pointer : allocations) (void)runtime::resource_cuda_free(pointer);
}

std::unique_ptr<GeneratedExchangePlan> prepare_generated_exchange(
    const HostBatch& host, DeviceBatch borrowed, cudaStream_t stream, int device, double screening,
    std::size_t budget, bool force_capability, bool allow_bounded_shell_fallback) try {
  detail::BoundedDirectHostSchedule bounded_schedule;
  const bool indexed = force_capability && cuda_policy::bounded_schwarz_schedule_requested();
  auto shared = prepare_generated_coulomb(host, borrowed, stream, device, screening, budget,
                                          allow_bounded_shell_fallback,
                                          indexed ? &bounded_schedule : nullptr);
  if (!shared) return {};
  const bool bounded_value_capability = allow_bounded_shell_fallback && !shared->value_capability;
  const bool bounded_resources = force_capability || bounded_value_capability;
  const bool fp32_block_screening = bounded_resources && shared->batch.direct_fp32_block_screening;
  const bool angular_force = force_capability && cuda_policy::bounded_angular_force_requested();

  const std::size_t batch = static_cast<std::size_t>(borrowed.batch_size);
  const auto matrix = product(product(batch, host.nbf), host.nbf);
  const auto cartesian = product(product(batch, host.direct_nbf), host.direct_nbf);
  const auto rectangular = product(product(batch, host.nbf), host.direct_nbf);
  const auto pairs = host.shell_pair_first.size();
  constexpr std::size_t pair_classes = detail::kDirectShellPairClassCount;
  constexpr std::size_t quartet_classes = detail::kDirectQuartetShellClassCount;
  const auto atoms = host.atomic_numbers.size();
  const auto pair_blocks = static_cast<std::size_t>(host.system_shell_pair_block_offsets.back());
  if (bounded_resources && pair_blocks > std::numeric_limits<unsigned>::max()) return {};

  std::size_t additional = 0;
  const auto charge = [&](std::size_t count, std::size_t width) {
    additional = runtime::size_add(additional, product(count, width));
  };
  charge(product(2, matrix), sizeof(double));       // Interleaved public alpha/beta input.
  charge(product(2, cartesian), sizeof(double));    // Direct alpha/beta density.
  charge(product(2, cartesian), sizeof(double));    // Direct raw K output.
  charge(product(2, rectangular), sizeof(double));  // Density transform scratch.
  charge(product(2, rectangular), sizeof(double));  // Fock transform scratch.
  charge(product(2, matrix), sizeof(double));       // Interleaved public raw K.
  charge(pairs, sizeof(ShellPairDensityBounds));
  charge(batch, sizeof(double));
  charge(product(batch, pair_classes), sizeof(double));
  charge(quartet_classes, sizeof(std::uint32_t));
  charge(1, sizeof(GeneratedShellPairStream));
  if (bounded_resources) {
    charge(pairs, sizeof(std::uint32_t));
    charge(pair_blocks, sizeof(double));
    if (fp32_block_screening) {
      charge(pair_blocks, sizeof(float));
      charge(batch, sizeof(float));
    }
    charge(4, sizeof(unsigned long long));
    charge(host.system_shell_pair_block_offsets.size(), sizeof(std::int64_t));
    charge(host.system_shell_pair_block_quartet_offsets.size(), sizeof(std::int64_t));
  }
  if (force_capability) charge(product(atoms, 9), sizeof(double));
  if (bounded_value_capability) charge(quartet_classes, sizeof(std::uint32_t));
  if (shared->device_bytes > budget || additional > budget - shared->device_bytes) return {};
  if (!bounded_schedule.block_prefix.empty()) {
    const auto prefix_bytes = product(bounded_schedule.block_prefix.size(), sizeof(std::uint64_t));
    // A tight lease can still use sorted blocks with the old triangular index.
    if (prefix_bytes <= budget - shared->device_bytes - additional)
      charge(bounded_schedule.block_prefix.size(), sizeof(std::uint64_t));
    else
      bounded_schedule.block_prefix.clear();
  }

  // HF and DFT build the same complete psss inventory. The matrix-value
  // packer deliberately skips it, so construct only the requested force lease
  // here, after required storage has been charged and before any upload.
  std::vector<PsssResidentTask> resident_tasks;
  std::vector<std::uint32_t> resident_ket_pairs;
  std::size_t resident_bra_capacity = 0U;
  bool resident_inventory = false;
  if (angular_force && cuda_policy::resident_psss_bra_requested()) {
    try {
      resident_inventory = make_direct_force_resident_bra_schedule(
          host, resident_tasks, resident_ket_pairs, resident_bra_capacity,
          budget - shared->device_bytes - additional);
    } catch (const std::bad_alloc&) {
      // Host metadata is optional as well; the existing bounded lease survives.
      resident_tasks.clear();
      resident_ket_pairs.clear();
      resident_bra_capacity = 0U;
    }
  }
  const auto resident_bytes =
      runtime::size_add(product(resident_tasks.size(), sizeof(PsssResidentTask)),
                        product(resident_ket_pairs.size(), sizeof(std::uint32_t)));
  const bool retain_resident =
      resident_inventory && !resident_ket_pairs.empty() &&
      direct_force_resident_bra_capacity_supported(resident_tasks.size(), resident_bra_capacity);
  if (retain_resident) additional = runtime::size_add(additional, resident_bytes);

  // The owner drains H2D on failed preparation before this staging is freed.
  std::vector<std::uint32_t> bounded_pair_order;
  auto plan = std::make_unique<GeneratedExchangePlan>();
  plan->selection =
      prepare_direct_exchange_selection(shared->value_class_mask, shared->fp32_fp64_ratio);
  plan->shared = std::move(shared);
  plan->force_capability = force_capability;
  plan->angular_force_opt_in = angular_force;
  const auto* spd_selector = std::getenv("GENERATIVEQC_DIRECT_SPD_FORCE_DOMAINS");
  plan->spd_force_schedule =
      force_capability ? select_direct_spd_force_schedule(spd_selector ? spd_selector : "")
                       : DirectSpdForceSchedule::Incumbent;
  plan->bounded_value_capability = bounded_value_capability;
  plan->device_bytes = plan->shared->device_bytes;
  auto allocate = [&](std::size_t count, std::size_t width, const void* values = nullptr) {
    void* pointer{};
    const auto bytes = product(count, width);
    check(runtime::resource_cuda_malloc(&pointer, bytes));
    try {
      plan->allocations.push_back(pointer);
    } catch (...) {
      (void)runtime::resource_cuda_free(pointer);
      throw;
    }
    plan->device_bytes = runtime::size_add(plan->device_bytes, bytes);
    if (values) check(cudaMemcpyAsync(pointer, values, bytes, cudaMemcpyHostToDevice, stream));
    return pointer;
  };
  auto doubles = [&](std::size_t count) {
    return static_cast<double*>(allocate(count, sizeof(double)));
  };
  plan->public_spin = doubles(product(2, matrix));
  plan->direct_spin = doubles(product(2, cartesian));
  plan->direct_exchange = doubles(product(2, cartesian));
  plan->density_temporary = doubles(product(2, rectangular));
  plan->fock_temporary = doubles(product(2, rectangular));
  plan->public_exchange = doubles(product(2, matrix));
  plan->shell_pair_density_bounds =
      static_cast<ShellPairDensityBounds*>(allocate(pairs, sizeof(ShellPairDensityBounds)));
  plan->system_density_bounds = doubles(batch);
  plan->system_pair_density_bounds = doubles(product(batch, pair_classes));
  plan->heads = static_cast<std::uint32_t*>(allocate(quartet_classes, sizeof(std::uint32_t)));
  if (bounded_resources) {
    if (indexed)
      bounded_pair_order = std::move(bounded_schedule.pair_order);
    else {
      bounded_pair_order.resize(pairs);
      std::iota(bounded_pair_order.begin(), bounded_pair_order.end(), 0U);
    }
    plan->bounded_pair_order = static_cast<const std::uint32_t*>(
        allocate(pairs, sizeof(std::uint32_t), bounded_pair_order.data()));
    if (!bounded_schedule.block_prefix.empty()) {
      if (bounded_schedule.block_prefix.size() != pair_blocks + 1U)
        throw std::logic_error("bounded Schwarz row inventory drift");
      plan->bounded_block_domain = {static_cast<const std::uint64_t*>(allocate(
                                        bounded_schedule.block_prefix.size(), sizeof(std::uint64_t),
                                        bounded_schedule.block_prefix.data())),
                                    pair_blocks, bounded_schedule.block_prefix.back()};
    }
    plan->shell_pair_block_bounds = doubles(pair_blocks);
    if (fp32_block_screening) {
      // The shared batch is private to this exchange owner. Its allocations
      // carry both caches; existing reductions refresh them before consumption.
      plan->shared->batch.direct_fp32_block_bounds =
          static_cast<float*>(allocate(pair_blocks, sizeof(float)));
      plan->shared->batch.direct_fp32_density_bounds =
          static_cast<float*>(allocate(batch, sizeof(float)));
    }
    plan->force_cursor = static_cast<unsigned long long*>(allocate(4, sizeof(unsigned long long)));
    plan->shared->batch.total_shell_pair_blocks = host.system_shell_pair_block_offsets.back();
    plan->shared->batch.total_shell_pair_block_quartets =
        host.system_shell_pair_block_quartet_offsets.back();
    plan->shared->batch.system_shell_pair_block_offsets = static_cast<const std::int64_t*>(
        allocate(host.system_shell_pair_block_offsets.size(), sizeof(std::int64_t),
                 host.system_shell_pair_block_offsets.data()));
    plan->shared->batch.system_shell_pair_block_quartet_offsets = static_cast<const std::int64_t*>(
        allocate(host.system_shell_pair_block_quartet_offsets.size(), sizeof(std::int64_t),
                 host.system_shell_pair_block_quartet_offsets.data()));
  }
  if (force_capability) plan->force = doubles(product(atoms, 9));
  if (retain_resident) {
    const auto allocation_begin = plan->allocations.size();
    const auto bytes_before_resident = plan->device_bytes;
    auto release_partial_resident = [&]() {
      // Pending H2D copies own the partial views until this stream drains.
      // Only resident allocations are retired; the required bounded lease lives.
      check(cudaStreamSynchronize(stream));
      while (plan->allocations.size() > allocation_begin) {
        check(runtime::resource_cuda_free(plan->allocations.back()));
        plan->allocations.pop_back();
      }
      plan->device_bytes = bytes_before_resident;
      additional -= resident_bytes;
      (void)cudaGetLastError();
    };
    try {
      const auto* tasks = static_cast<const PsssResidentTask*>(
          allocate(resident_tasks.size(), sizeof(PsssResidentTask), resident_tasks.data()));
      const auto* ket_pairs = static_cast<const std::uint32_t*>(
          allocate(resident_ket_pairs.size(), sizeof(std::uint32_t), resident_ket_pairs.data()));
      // Publish only complete views. Preparation owns uploads; execution uses
      // them on this same stream after the geometry-live primitive cache update.
      plan->force_resident_bra = {tasks, ket_pairs, resident_tasks.size(), resident_bra_capacity};
    } catch (cudaError_t error) {
      if (error != cudaErrorMemoryAllocation) throw;
      release_partial_resident();
    } catch (const std::bad_alloc&) {
      release_partial_resident();
    }
  }
  if (bounded_value_capability) {
    plan->bounded_value_overflow =
        static_cast<std::uint32_t*>(allocate(quartet_classes, sizeof(std::uint32_t)));
    check(cudaMemsetAsync(plan->bounded_value_overflow, 0, quartet_classes * sizeof(std::uint32_t),
                          stream));
  }

  const auto& b = plan->shared->batch;
  const GeneratedShellPairStream topology{
      b.batch_size,
      static_cast<std::uint32_t>(b.direct_nbf),
      b.system_shell_offsets,
      b.system_shell_pair_offsets,
      b.shell_atoms,
      b.shell_angular,
      b.shell_direct_ao_offsets,
      b.shell_primitive_offsets,
      b.shell_pair_systems,
      b.shell_pair_first,
      b.shell_pair_second,
      plan->shared->pair_order,
      plan->shared->pair_class_offsets,
      plan->shared->shell_bounds,
      reinterpret_cast<const detail::GeneratedShellPairDensityBounds*>(
          plan->shell_pair_density_bounds),
      plan->system_density_bounds,
      plan->system_pair_density_bounds,
      nullptr,
      plan->shared->active,
      detail::GeneratedFockConsumer::Exchange,
      plan->selection.task_schedule};
  plan->topology = static_cast<GeneratedShellPairStream*>(allocate(1, sizeof(topology), &topology));
  if (bounded_resources) {
    launch_reduce_bounded_shell_pair_block_bounds_kernel(
        static_cast<unsigned>(pair_blocks), 128U, 128U * sizeof(double), stream, b,
        plan->bounded_pair_order, plan->shared->shell_bounds, plan->shell_pair_block_bounds);
    check(cudaGetLastError());
  }
  check(cudaStreamSynchronize(stream));
  if (plan->device_bytes != runtime::size_add(plan->shared->device_bytes, additional))
    throw std::logic_error("generated K inventory drift");
  plan->host_preparation_bytes = runtime::size_add(
      plan->shared->host_preparation_bytes,
      sizeof(*plan) + runtime::vector_capacities(plan->allocations, bounded_pair_order,
                                                 bounded_schedule.block_prefix, resident_tasks,
                                                 resident_ket_pairs));
  return plan;
} catch (cudaError_t error) {
  if (error != cudaErrorMemoryAllocation) throw;
  (void)cudaGetLastError();
  return {};
} catch (const std::bad_alloc&) {
  return {};
}

namespace {

cudaError_t prepare_generated_exchange_density(GeneratedExchangePlan& p, bool unrestricted,
                                               const double* alpha, const double* beta,
                                               const MatrixLibraryResources* matrices = nullptr) {
  if (alpha == nullptr || (unrestricted ? beta == nullptr : beta != nullptr))
    return cudaErrorInvalidValue;
  auto& shared = *p.shared;
  const auto b = shared.batch;
  const std::size_t batch = static_cast<std::size_t>(b.batch_size);
  const std::size_t public_matrix = product(static_cast<std::size_t>(b.nbf), b.nbf);
  const std::size_t direct_matrix = product(static_cast<std::size_t>(b.direct_nbf), b.direct_nbf);
  const std::size_t public_rectangular = product(static_cast<std::size_t>(b.nbf), b.direct_nbf);
  const std::size_t spin_count = unrestricted ? 2U : 1U;
  const std::size_t cartesian = product(batch, direct_matrix);
  const std::size_t rectangular = product(batch, public_rectangular);

  for (std::size_t system = 0; system < batch; ++system) {
    auto error = cudaMemcpyAsync(p.public_spin + (system * spin_count) * public_matrix,
                                 alpha + system * public_matrix, public_matrix * sizeof(double),
                                 cudaMemcpyDeviceToDevice, shared.stream);
    if (error != cudaSuccess) return error;
    if (unrestricted) {
      error = cudaMemcpyAsync(p.public_spin + (system * spin_count + 1U) * public_matrix,
                              beta + system * public_matrix, public_matrix * sizeof(double),
                              cudaMemcpyDeviceToDevice, shared.stream);
      if (error != cudaSuccess) return error;
    }
  }

  if (matrices) {
    const auto capacity = product(spin_count, cartesian);
    const auto* spans = shared.projection_spans;
    // The K output plane is dead until the shell contraction begins.
    auto status = launch_structured_basis(
        *matrices, tensor::StructuredOperation::DensityRight, b.batch_size, spin_count, b.nbf,
        b.direct_nbf, b.ao_to_direct_transform, p.public_spin, nullptr, shared.active,
        p.density_temporary, p.direct_exchange, capacity, spans);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      status = launch_structured_basis(
          *matrices, tensor::StructuredOperation::DensityLeft, b.batch_size, spin_count, b.nbf,
          b.direct_nbf, b.ao_to_direct_transform, p.density_temporary, nullptr, shared.active,
          p.direct_spin, p.direct_exchange, capacity, shared.projection_spans);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return cudaErrorUnknown;
  } else {
    launch_transform_density_to_direct_right_kernel(
        blocks(product(spin_count, rectangular)), 128, 0, shared.stream, b.batch_size,
        static_cast<std::int32_t>(spin_count), b.nbf, b.direct_nbf, b.ao_to_direct_transform,
        p.public_spin, shared.active, p.density_temporary, shared.projection_spans);
    launch_transform_density_to_direct_left_kernel(
        blocks(product(spin_count, cartesian)), 128, 0, shared.stream, b.batch_size,
        static_cast<std::int32_t>(spin_count), b.nbf, b.direct_nbf, b.ao_to_direct_transform,
        p.density_temporary, shared.active, p.direct_spin, shared.projection_spans);
  }
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;

  constexpr unsigned threads = 128U;
  launch_reduce_shell_pair_density_bounds_kernel(
      unrestricted, static_cast<unsigned>(b.total_shell_pairs), threads,
      3U * threads * sizeof(double), shared.stream, b, p.direct_spin, shared.active,
      p.shell_pair_density_bounds);
  launch_reduce_bounded_system_density_bounds_kernel(
      static_cast<unsigned>(batch), threads,
      detail::kDirectShellPairClassCount * threads * sizeof(double), shared.stream, b,
      p.shell_pair_density_bounds, p.system_density_bounds, p.system_pair_density_bounds);
  return cudaGetLastError();
}

cudaError_t enqueue_generated_coulomb_direct(GeneratedCoulombPlan& p, const double* density,
                                             const double* beta,
                                             const MatrixLibraryResources* matrices = nullptr);
cudaError_t project_generated_coulomb(GeneratedCoulombPlan& p, double* coulomb,
                                      const MatrixLibraryResources* matrices = nullptr);

bool direct_rys_values_enabled() noexcept {
  const auto* disabled = std::getenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES");
  return !disabled || std::string_view(disabled) != "1";
}

bool direct_rys_derivatives_enabled() noexcept {
  const auto* disabled = std::getenv("GENERATIVEQC_DISABLE_DIRECT_RYS_DERIVATIVES");
  return !disabled || std::string_view(disabled) != "1";
}

cudaError_t project_generated_exchange_plane(GeneratedExchangePlan& p, bool unrestricted,
                                             const double* direct_plane, double* alpha_exchange,
                                             double* beta_exchange,
                                             const MatrixLibraryResources* matrices = nullptr) {
  auto& shared = *p.shared;
  const auto b = shared.batch;
  const std::size_t batch = static_cast<std::size_t>(b.batch_size);
  const std::size_t public_matrix = product(static_cast<std::size_t>(b.nbf), b.nbf);
  const std::size_t direct_matrix = product(static_cast<std::size_t>(b.direct_nbf), b.direct_nbf);
  const std::size_t public_rectangular = product(static_cast<std::size_t>(b.nbf), b.direct_nbf);
  const std::size_t spin_count = unrestricted ? 2U : 1U;
  const std::size_t matrix = product(batch, public_matrix);
  const std::size_t cartesian = product(batch, direct_matrix);
  const std::size_t rectangular = product(batch, public_rectangular);

  if (matrices) {
    const auto capacity = product(spin_count, cartesian);
    auto status = launch_structured_basis(
        *matrices, tensor::StructuredOperation::FockLeft, b.batch_size, spin_count, b.nbf,
        b.direct_nbf, b.ao_to_direct_transform, direct_plane, nullptr, shared.active,
        p.fock_temporary, p.direct_spin, capacity, shared.projection_spans);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      status = launch_structured_basis(
          *matrices, tensor::StructuredOperation::FockRight, b.batch_size, spin_count, b.nbf,
          b.direct_nbf, b.ao_to_direct_transform, p.fock_temporary, shared.zero, shared.active,
          p.public_exchange, p.direct_spin, capacity, shared.projection_spans);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return cudaErrorUnknown;
  } else {
    launch_transform_direct_fock_left_kernel(
        blocks(product(spin_count, rectangular)), 128, 0, shared.stream, b.batch_size,
        static_cast<std::int32_t>(spin_count), b.nbf, b.direct_nbf, b.ao_to_direct_transform,
        direct_plane, shared.active, p.fock_temporary, shared.projection_spans);
    launch_transform_direct_fock_right_kernel(
        blocks(product(spin_count, matrix)), 128, 0, shared.stream, b.batch_size,
        static_cast<std::int32_t>(spin_count), b.nbf, b.direct_nbf, b.ao_to_direct_transform,
        p.fock_temporary, shared.zero, shared.active, p.public_exchange, shared.projection_spans);
  }
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;

  for (std::size_t system = 0; system < batch; ++system) {
    error =
        cudaMemcpyAsync(alpha_exchange + system * public_matrix,
                        p.public_exchange + (system * spin_count) * public_matrix,
                        public_matrix * sizeof(double), cudaMemcpyDeviceToDevice, shared.stream);
    if (error != cudaSuccess) return error;
    if (unrestricted) {
      error =
          cudaMemcpyAsync(beta_exchange + system * public_matrix,
                          p.public_exchange + (system * spin_count + 1U) * public_matrix,
                          public_matrix * sizeof(double), cudaMemcpyDeviceToDevice, shared.stream);
      if (error != cudaSuccess) return error;
    }
  }
  return cudaGetLastError();
}

cudaError_t enqueue_generated_exchange_prepared(GeneratedExchangePlan& p, bool unrestricted,
                                                double* alpha_exchange, double* beta_exchange,
                                                DirectCoulombRange range, double omega,
                                                double proposal_screening = -1.0,
                                                const MatrixLibraryResources* matrices = nullptr) {
  const bool full_range = range == DirectCoulombRange::Full;
  cudaError_t error = cudaSuccess;
  auto& shared = *p.shared;
  const double screening = proposal_screening >= 0.0 ? proposal_screening : shared.screening;
  const auto b = shared.batch;
  const std::size_t batch = static_cast<std::size_t>(b.batch_size);
  const std::size_t direct_matrix = product(static_cast<std::size_t>(b.direct_nbf), b.direct_nbf);
  const std::size_t spin_count = unrestricted ? 2U : 1U;
  const std::size_t cartesian = product(batch, direct_matrix);

  error = cudaMemsetAsync(p.direct_exchange, 0,
                          product(product(spin_count, cartesian), sizeof(double)), shared.stream);
  if (error != cudaSuccess) return error;

  if (full_range) {
    error = cudaMemsetAsync(
        p.heads, 0, detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), shared.stream);
    if (error != cudaSuccess) return error;

    std::size_t count = 0;
    const auto* kernels = generated::selected_fock_shell_kernels(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto cls = kernels[i].shell_class;
      if (!(shared.class_mask & kGeneratedStreamingFockShellClassMask & (std::uint64_t{1} << cls)))
        continue;
      error = direct_fock_streaming_launcher(p.selection, cls, unrestricted)(
          cls, shared.stream, unrestricted, shared.worker_blocks, p.topology,
          b.shell_pair_primitive_offsets, b.shell_primitive_pairs, b.direct_ao_coefficients,
          b.positions, screening, false, 0, shared.schwarz, p.direct_spin, p.direct_exchange,
          p.heads + cls, p.admitted_shell_counts ? p.admitted_shell_counts + cls : nullptr,
          nullptr);
      if (error != cudaSuccess) return error;
    }
    if (shared.class_mask & kNativeStreamingFockShellClassMask) {
      launch_bounded_direct_dddd_streaming_kernel(
          unrestricted, DirectScreeningPurpose::Fock, false, shared.worker_blocks, 32, 0,
          shared.stream, b, p.topology, screening, shared.schwarz, p.direct_spin, shared.active,
          p.direct_exchange, p.heads + kDdddShellClass, nullptr,
          p.admitted_shell_counts ? p.admitted_shell_counts + kDdddShellClass : nullptr);
      error = cudaGetLastError();
      if (error != cudaSuccess) return error;
    }
    if (p.bounded_value_capability) {
      if (direct_rys_values_enabled() && b.direct_maximum_shell_angular <= 3U) {
        DirectRysValueLaunch req{};
        req.stream = shared.stream;
        req.worker_blocks = shared.worker_blocks;
        req.batch = b;
        req.topology = p.topology;
        req.screening_tolerance = screening;
        req.schwarz_bounds = shared.schwarz;
        req.unrestricted = unrestricted;
        req.spin_density = p.direct_spin;
        req.active = shared.active;
        req.full_k_out = p.direct_exchange;
        req.range_op = DirectCoulombRange::Full;
        req.skip_class_mask = shared.value_class_mask;
        req.present_class_mask = shared.class_mask;
        req.class_heads = p.heads;
        error = launch_direct_rys_values(req);
        if (error != cudaSuccess) return error;
      } else {
        error = cudaMemsetAsync(p.force_cursor, 0, sizeof(unsigned long long), shared.stream);
        if (error != cudaSuccess) return error;
        launch_bounded_shell_fock_source(
            unrestricted, shared.worker_blocks, shared.stream, b, screening, shared.shell_bounds,
            p.shell_pair_density_bounds, p.bounded_pair_order, p.shell_pair_block_bounds,
            p.system_density_bounds, shared.value_class_mask, p.bounded_value_overflow,
            shared.schwarz, p.direct_spin, shared.active, p.direct_exchange, p.force_cursor, false,
            true);
        error = cudaGetLastError();
        if (error != cudaSuccess) return error;
      }
    }
  } else {
    if (direct_rys_values_enabled() && b.direct_maximum_shell_angular <= 3U) {
      DirectRysValueLaunch req{};
      req.stream = shared.stream;
      req.worker_blocks = shared.worker_blocks;
      req.batch = b;
      req.topology = p.topology;
      req.screening_tolerance = screening;
      req.schwarz_bounds = shared.schwarz;
      req.unrestricted = unrestricted;
      req.spin_density = p.direct_spin;
      req.active = shared.active;
      req.range_k_out = p.direct_exchange;
      req.range_op = range;
      req.omega = omega;
      req.skip_class_mask = 0ULL;
      req.present_class_mask = shared.class_mask;
      req.class_heads = p.heads;
      error = launch_direct_rys_values(req);
      if (error != cudaSuccess) return error;
    } else {
      error = cudaMemsetAsync(p.force_cursor, 0, sizeof(unsigned long long), shared.stream);
      if (error != cudaSuccess) return error;
      launch_bounded_shell_range_exchange_source(
          unrestricted, shared.worker_blocks, shared.stream, b, screening, shared.shell_bounds,
          p.shell_pair_density_bounds, p.bounded_pair_order, p.shell_pair_block_bounds,
          p.system_density_bounds, p.bounded_value_overflow, shared.schwarz, p.direct_spin,
          shared.active, p.direct_exchange, p.force_cursor, range, omega);
      error = cudaGetLastError();
      if (error != cudaSuccess) return error;
    }
  }

  return project_generated_exchange_plane(p, unrestricted, p.direct_exchange, alpha_exchange,
                                          beta_exchange, matrices);
}

cudaError_t enqueue_generated_coulomb_prepared(GeneratedExchangePlan& p, bool unrestricted,
                                               const double* alpha, const double* beta,
                                               double* coulomb,
                                               const MatrixLibraryResources* matrices = nullptr) {
  auto& shared = *p.shared;
  auto error = enqueue_generated_coulomb_direct(shared, alpha, beta, matrices);
  if (error != cudaSuccess) return error;
  if (p.bounded_value_capability) {
    if (direct_rys_values_enabled() && shared.batch.direct_maximum_shell_angular <= 3U) {
      DirectRysValueLaunch req{};
      req.stream = shared.stream;
      req.worker_blocks = shared.worker_blocks;
      req.batch = shared.batch;
      req.topology = shared.topology;
      req.screening_tolerance = shared.screening;
      req.schwarz_bounds = shared.schwarz;
      req.unrestricted = false;
      req.total_density = shared.density;
      req.active = shared.active;
      req.coulomb_out = shared.coulomb;
      req.range_op = DirectCoulombRange::Full;
      req.skip_class_mask = shared.value_class_mask;
      req.present_class_mask = shared.class_mask;
      req.class_heads = shared.heads;
      error = launch_direct_rys_values(req);
      if (error != cudaSuccess) return error;
    } else {
      error = cudaMemsetAsync(p.force_cursor, 0, sizeof(unsigned long long), shared.stream);
      if (error != cudaSuccess) return error;
      auto batch = shared.batch;
      batch.reference_fock_correction = generated_coulomb_output(shared).correction;
      launch_bounded_shell_fock_source(
          false, shared.worker_blocks, shared.stream, batch, shared.screening, shared.shell_bounds,
          p.shell_pair_density_bounds, p.bounded_pair_order, p.shell_pair_block_bounds,
          p.system_density_bounds, shared.value_class_mask, p.bounded_value_overflow,
          shared.schwarz, shared.density, shared.active, shared.coulomb, p.force_cursor, true,
          false);
      error = cudaGetLastError();
      if (error != cudaSuccess) return error;
    }
  }
  return project_generated_coulomb(shared, coulomb, matrices);
}

}  // namespace

cudaError_t enqueue_generated_exchange(GeneratedExchangePlan& p, bool unrestricted,
                                       const double* alpha, const double* beta,
                                       double* alpha_exchange, double* beta_exchange,
                                       DirectCoulombRange range, double omega,
                                       double proposal_screening,
                                       const MatrixLibraryResources* matrices) {
  const bool full_range = range == DirectCoulombRange::Full;
  if (p.shared == nullptr || (!p.shared->value_capability && !p.bounded_value_capability) ||
      (!full_range && !p.bounded_value_capability))
    return cudaErrorNotSupported;
  if (alpha_exchange == nullptr ||
      (unrestricted ? beta_exchange == nullptr : beta_exchange != nullptr) ||
      (!full_range && (!std::isfinite(omega) || omega <= 0.0)))
    return cudaErrorInvalidValue;
  runtime::cuda_trace::TraceOperation trace(
      "direct_k", p.shared->stream,
      {static_cast<std::size_t>(p.shared->batch.batch_size),
       static_cast<std::size_t>(p.shared->batch.nbf), 0, true, true});
  runtime::cuda_trace::trace_counter("prepared_rys_class_mask",
                                     full_range ? p.selection.rys_fock_mask : 0);
  runtime::cuda_trace::trace_counter("transform_public_dimension", p.shared->batch.nbf);
  runtime::cuda_trace::trace_counter("transform_direct_dimension", p.shared->batch.direct_nbf);
  runtime::cuda_trace::trace_counter("transform_span_elements", p.shared->projection_span_elements);
  runtime::cuda_trace::trace_counter("transform_dense_elements",
                                     p.shared->projection_dense_elements);
  if (proposal_screening != -1.0 && (!full_range || !std::isfinite(proposal_screening) ||
                                     proposal_screening < p.shared->screening))
    return cudaErrorInvalidValue;
  auto error = prepare_generated_exchange_density(p, unrestricted, alpha, beta, matrices);
  return error == cudaSuccess
             ? enqueue_generated_exchange_prepared(p, unrestricted, alpha_exchange, beta_exchange,
                                                   range, omega, proposal_screening, matrices)
             : error;
}

static cudaError_t validate_generated_full_range_derivative_inputs(
    const GeneratedExchangePlan& plan, bool unrestricted, const double* beta,
    double coulomb_coefficient, double exchange_coefficient, bool separate_sources, bool bilinear) {
  if (!plan.shared || !plan.force_capability || plan.bounded_pair_order == nullptr ||
      plan.shell_pair_block_bounds == nullptr || plan.force == nullptr ||
      plan.force_cursor == nullptr || !std::isfinite(coulomb_coefficient) ||
      !std::isfinite(exchange_coefficient))
    return cudaErrorInvalidValue;
  if (bilinear && (unrestricted || separate_sources || plan.shared->batch.batch_size != 1 ||
                   plan.shared->screening != 0.0 || beta == nullptr))
    return cudaErrorInvalidValue;
  return cudaSuccess;
}

/** Both adapters validate before entering this queue and own the failure drain.
 * Keeping preflight outside preserves zero-work refusal for borrowed inputs. */
static cudaError_t enqueue_generated_full_range_energy_derivatives(
    GeneratedExchangePlan& p, bool unrestricted, const double* alpha, const double* beta,
    double coulomb_coefficient, double exchange_coefficient, bool separate_sources,
    bool allow_spatial_default, bool bilinear, DirectForcePrecisionRequest* precision) {
  // The two existing projection slots carry D and P, not spin densities.
  // Density screening is disabled: spin bounds do not bound a signed cross term.
  auto error = prepare_generated_exchange_density(p, unrestricted || bilinear, alpha, beta);
  if (error != cudaSuccess) return error;

  auto& shared = *p.shared;
  auto b = shared.batch;
  // A launch-local view keeps strict replay and other owners isolated. The
  // candidate cannot enter the bilinear/range-separated response contracts.
  b.direct_force_fp32 = precision && precision->mixed_weighted && !bilinear;
  b.direct_force_precision_work =
      b.direct_force_fp32 && precision->collect_work ? p.force_cursor + 1 : nullptr;
  if (precision) precision->work = {};
  if (bilinear)
    b.direct_force_seed = p.direct_spin + product(static_cast<std::size_t>(b.direct_nbf),
                                                  static_cast<std::size_t>(b.direct_nbf));
  const std::size_t coordinates = static_cast<std::size_t>(b.total_atoms) * 3U;
  // Total-force consumers combine the compiler-owned cotangents before AD;
  // derivative exports retain independent channels on exactly the same domain.
  const auto output_elements = (separate_sources ? 2U : 1U) * coordinates;
  // A disabled exchange source needs no second cotangent traversal. Preserve
  // the requested two-channel publication: the full reset below leaves K zero
  // while the existing combined kernel writes the sole J contribution to slot 0.
  const bool split_traversal = separate_sources && exchange_coefficient != 0.0;
  runtime::cuda_trace::trace_counter("direct_force_output_channels", separate_sources ? 2U : 1U);
  runtime::cuda_trace::trace_counter("direct_force_traversal_channels", split_traversal ? 2U : 1U);
  error = cudaMemsetAsync(p.heads, 0, detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                          shared.stream);
  if (error != cudaSuccess) return error;
  error = cudaMemsetAsync(p.force, 0, output_elements * sizeof(double), shared.stream);
  if (error != cudaSuccess) return error;
  error = cudaMemsetAsync(p.force_cursor, 0, 4 * sizeof(unsigned long long), shared.stream);
  if (error != cudaSuccess) return error;
  if (coulomb_coefficient != 0.0 || exchange_coefficient != 0.0) {
    if (direct_rys_derivatives_enabled() && !bilinear && !b.direct_force_fp32 &&
        !p.angular_force_opt_in && b.direct_maximum_shell_angular == 3U) {
      DirectRysForceLaunch req{};
      req.stream = shared.stream;
      req.worker_blocks = shared.worker_blocks;
      req.batch = b;
      req.topology = p.topology;
      req.screening_tolerance = shared.screening;
      req.schwarz_bounds = shared.schwarz;
      req.unrestricted = unrestricted;
      req.spin_density = p.direct_spin;
      req.active = shared.active;
      req.force_out = p.force;
      req.mode =
          split_traversal ? DirectRysForceMode::FullSeparate : DirectRysForceMode::FullCombined;
      req.coulomb_coefficient = coulomb_coefficient;
      req.exchange_coefficient = exchange_coefficient;
      req.skip_class_mask = 0ULL;
      req.present_class_mask = shared.class_mask;
      req.class_heads = p.heads;
      error = launch_direct_rys_derivatives(req);
      if (error != cudaSuccess) return error;
    } else if (p.angular_force_opt_in) {
      error = launch_bounded_shell_angular_energy_derivative(
          unrestricted, shared.worker_blocks, shared.stream, b, shared.screening,
          shared.shell_bounds, p.shell_pair_density_bounds, p.bounded_pair_order,
          p.shell_pair_block_bounds, p.system_density_bounds, p.heads, shared.schwarz,
          p.direct_spin, shared.active, p.force, p.force_cursor, DirectCoulombRange::Full, 0.0,
          coulomb_coefficient, exchange_coefficient, p.bounded_block_domain, p.force_resident_bra,
          split_traversal);
      if (error != cudaSuccess) return error;
    } else {
      error = launch_bounded_shell_energy_derivative(
          unrestricted, shared.worker_blocks, shared.stream, b, shared.screening,
          shared.shell_bounds, p.shell_pair_density_bounds, p.bounded_pair_order,
          p.shell_pair_block_bounds, p.system_density_bounds, p.heads, shared.schwarz,
          p.direct_spin, shared.active, p.force, p.force_cursor, coulomb_coefficient,
          exchange_coefficient, p.bounded_block_domain, split_traversal, shared.topology,
          resolve_direct_spd_force_schedule(p.spd_force_schedule, allow_spatial_default));
      if (error != cudaSuccess) return error;
    }
  }
  return cudaSuccess;
}

cudaError_t execute_generated_full_range_energy_derivatives(
    GeneratedExchangePlan& p, bool unrestricted, const double* alpha, const double* beta,
    double coulomb_coefficient, double exchange_coefficient, std::vector<double>& derivatives,
    bool separate_sources, bool allow_spatial_default, bool bilinear,
    DirectForcePrecisionRequest* precision) {
  // Reject inadmissible metadata before allocating output or installing a CUDA
  // drain: no asynchronous work exists yet, so refusal must not synchronize.
  auto error = validate_generated_full_range_derivative_inputs(
      p, unrestricted, beta, coulomb_coefficient, exchange_coefficient, separate_sources, bilinear);
  if (error != cudaSuccess) return error;
  auto& shared = *p.shared;
  const auto& batch = shared.batch;
  runtime::cuda_trace::TraceOperation trace("direct_jk_force", shared.stream,
                                            {static_cast<std::size_t>(batch.batch_size),
                                             static_cast<std::size_t>(batch.nbf), 0, true, true});
  std::vector<double> result((separate_sources ? 2U : 1U) * batch.total_atoms * 3U);
  // Host and resident adapters submit precisely the same derivative traversal.
  // Keep the host allocation alive through every exceptional/ordinary drain.
  struct HostResultDrain {
    cudaStream_t stream;
    bool active{true};
    ~HostResultDrain() {
      if (active) (void)cudaStreamSynchronize(stream);
    }
  } drain{shared.stream};
  error = enqueue_generated_full_range_energy_derivatives(
      p, unrestricted, alpha, beta, coulomb_coefficient, exchange_coefficient, separate_sources,
      allow_spatial_default, bilinear, precision);
  if (error != cudaSuccess) return error;
  error = cudaMemcpyAsync(result.data(), p.force, result.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, shared.stream);
  if (error != cudaSuccess) return error;
  if (precision && precision->mixed_weighted && precision->collect_work) {
    error = cudaMemcpyAsync(precision->work.data(), p.force_cursor + 1, sizeof(precision->work),
                            cudaMemcpyDeviceToHost, shared.stream);
    if (error != cudaSuccess) return error;
  }
  error = cudaStreamSynchronize(shared.stream);
  if (error != cudaSuccess) return error;
  drain.active = false;
  // Native shell force kernels accumulate -dE/dR. This API publishes the
  // derivative convention used by the stationary integral-source reducer.
  for (double& value : result) value = -value;
  derivatives = std::move(result);
  return cudaSuccess;
}

cudaError_t consume_generated_full_range_energy_derivatives(
    GeneratedExchangePlan& plan, bool unrestricted, const double* alpha, const double* beta,
    double coulomb_coefficient, double exchange_coefficient,
    const CudaDerivativeSourceConsumer& consumer, bool separate_sources, bool allow_spatial_default,
    DirectForcePrecisionRequest* precision) {
  if (!plan.shared || !consumer || (!separate_sources && unrestricted))
    return cudaErrorInvalidValue;
  const auto input_status = validate_generated_full_range_derivative_inputs(
      plan, unrestricted, beta, coulomb_coefficient, exchange_coefficient, separate_sources, false);
  if (input_status != cudaSuccess) return input_status;
  auto& shared = *plan.shared;
  int device{};
  const auto device_status = cudaGetDevice(&device);
  if (device_status != cudaSuccess) return device_status;
  cudaStreamCaptureStatus capture{};
  const auto capture_status = cudaStreamIsCapturing(shared.stream, &capture);
  if (capture_status != cudaSuccess) return capture_status;
  if (capture != cudaStreamCaptureStatusNone) {
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL)
    // CuMetal omits the capture-specific error enum. The public adapter has
    // already refused capture as INVALID_ARGUMENT before submission or drain.
    return cudaErrorInvalidValue;
#else
    return cudaErrorStreamCaptureUnsupported;
#endif
  }
  runtime::cuda_trace::TraceOperation trace(
      "direct_jk_force_resident", shared.stream,
      {static_cast<std::size_t>(shared.batch.batch_size),
       static_cast<std::size_t>(shared.batch.nbf), 0, true, true});
  struct SubmissionDrain {
    cudaStream_t stream;
    bool submitted{true};
    ~SubmissionDrain() {
      if (submitted) (void)cudaStreamSynchronize(stream);
    }
  } drain{shared.stream};
  const auto error = enqueue_generated_full_range_energy_derivatives(
      plan, unrestricted, alpha, beta, coulomb_coefficient, exchange_coefficient, separate_sources,
      allow_spatial_default, false, precision);
  if (error != cudaSuccess) return error;
  // Generated Direct kernels publish forces; the stationary source inventory
  // publishes energy derivatives. The consumer retains this explicit sign.
  consumer({separate_sources ? CudaDerivativeSourceKind::FullRangeJk
                             : CudaDerivativeSourceKind::FullRangeJkSum,
            CudaDerivativeConvention::Force, device, reinterpret_cast<void*>(shared.stream),
            plan.force, static_cast<std::size_t>(shared.batch.total_atoms) * 3U,
            separate_sources ? 2U : 1U});
  const bool collect = precision && precision->mixed_weighted && precision->collect_work;
  if (collect) {
    auto status = cudaMemcpyAsync(precision->work.data(), plan.force_cursor + 1,
                                  sizeof(precision->work), cudaMemcpyDeviceToHost, shared.stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(shared.stream);
    if (status != cudaSuccess) return status;
  }
  drain.submitted = false;
  runtime::cuda_trace::trace_counter("host_to_device_bytes", 0);
  runtime::cuda_trace::trace_counter("device_to_host_bytes", collect ? sizeof(precision->work) : 0);
  runtime::cuda_trace::trace_counter("stream_synchronizations", collect ? 1 : 0);
  return cudaSuccess;
}

/** Submit the existing canonical LR shell derivative with a caller-owned sink.
 * Host and resident consumers share this selection; changing transport must
 * not replace the specialized omega=0.3 source with a generic fused traversal.
 * Density bounds, heads, cursor and output must already be prepared/cleared.
 */
static cudaError_t enqueue_generated_long_range_force(GeneratedExchangePlan& p, bool unrestricted,
                                                      double omega, double coefficient,
                                                      double* output) {
  auto& shared = *p.shared;
  if (direct_rys_derivatives_enabled() && !p.angular_force_opt_in &&
      shared.batch.direct_maximum_shell_angular == 3U) {
    DirectRysForceLaunch req{};
    req.stream = shared.stream;
    req.worker_blocks = shared.worker_blocks;
    req.batch = shared.batch;
    req.topology = p.topology;
    req.screening_tolerance = shared.screening;
    req.schwarz_bounds = shared.schwarz;
    req.unrestricted = unrestricted;
    req.spin_density = p.direct_spin;
    req.active = shared.active;
    req.force_out = output;
    req.mode = DirectRysForceMode::LongRangeOnly;
    req.long_exchange_coefficient = coefficient;
    req.omega = omega;
    req.skip_class_mask = 0ULL;
    req.present_class_mask = shared.class_mask;
    req.class_heads = p.heads;
    return launch_direct_rys_derivatives(req);
  }
  if (p.angular_force_opt_in)
    return launch_bounded_shell_angular_energy_derivative(
        unrestricted, shared.worker_blocks, shared.stream, shared.batch, shared.screening,
        shared.shell_bounds, p.shell_pair_density_bounds, p.bounded_pair_order,
        p.shell_pair_block_bounds, p.system_density_bounds, p.heads, shared.schwarz, p.direct_spin,
        shared.active, output, p.force_cursor, DirectCoulombRange::Long, omega, 0.0, coefficient,
        p.bounded_block_domain);
  launch_bounded_shell_range_exchange_derivative(
      unrestricted, shared.worker_blocks, shared.stream, shared.batch, shared.screening,
      shared.shell_bounds, p.shell_pair_density_bounds, p.bounded_pair_order,
      p.shell_pair_block_bounds, p.system_density_bounds, p.heads, shared.schwarz, p.direct_spin,
      shared.active, output, p.force_cursor, DirectCoulombRange::Long, omega, coefficient,
      p.bounded_block_domain);
  return cudaGetLastError();
}

cudaError_t consume_generated_rsh_energy_derivatives(GeneratedExchangePlan& p, bool unrestricted,
                                                     const double* alpha, const double* beta,
                                                     double cj, double short_ck, double long_ck,
                                                     double omega,
                                                     const CudaDerivativeSourceConsumer& consumer) {
  if (!consumer || !p.force_capability || !p.bounded_pair_order || !p.shell_pair_block_bounds ||
      !p.force || !p.force_cursor || !std::isfinite(cj) || !std::isfinite(short_ck) ||
      !std::isfinite(long_ck) || !std::isfinite(omega) || omega <= 0)
    return cudaErrorInvalidValue;
  auto& shared = *p.shared;
  runtime::cuda_trace::TraceOperation trace(
      "direct_rsh_force_resident", shared.stream,
      {static_cast<std::size_t>(shared.batch.batch_size),
       static_cast<std::size_t>(shared.batch.nbf), 0, true, true});
  runtime::CudaStackGrowthScope stack_growth;
  struct Drain {
    cudaStream_t stream;
    bool active{true};
    ~Drain() {
      if (active) (void)cudaStreamSynchronize(stream);
    }
  } drain{shared.stream};
  auto error = prepare_generated_exchange_density(p, unrestricted, alpha, beta);
  if (error != cudaSuccess) return error;
  const auto nc = static_cast<std::size_t>(shared.batch.total_atoms) * 3;
  error = cudaMemsetAsync(p.heads, 0, detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                          shared.stream);
  if (error != cudaSuccess) return error;
  error = cudaMemsetAsync(p.force, 0, 3 * nc * sizeof(double), shared.stream);
  if (error != cudaSuccess) return error;
  error = cudaMemsetAsync(p.force_cursor, 0, sizeof(unsigned long long), shared.stream);
  if (error != cudaSuccess) return error;
  const bool isolated_canonical_lr = omega == 0.3 && cj == 0.0 && short_ck == 0.0;
  if (isolated_canonical_lr) {
    // Mixed DF owns J and full-range K elsewhere. Submit only the exact LR
    // source, directly into its third channel; the first two remain zero.
    error = stack_growth.begin();
    if (error != cudaSuccess) return error;
    error = enqueue_generated_long_range_force(p, unrestricted, omega, long_ck, p.force + 2 * nc);
  } else if (direct_rys_derivatives_enabled() && !p.angular_force_opt_in &&
             shared.batch.direct_maximum_shell_angular == 3U) {
    // Single-pass fused RSH force over all present s/p/d/f classes: publishes
    // [cj * J_full, short_ck * K_sr, long_ck * K_lr] sharing geometry, density
    // tiles, and exact Gauss-Hermite LR==Full shortcuts.
    DirectRysForceLaunch req{};
    req.stream = shared.stream;
    req.worker_blocks = shared.worker_blocks;
    req.batch = shared.batch;
    req.topology = p.topology;
    req.screening_tolerance = shared.screening;
    req.schwarz_bounds = shared.schwarz;
    req.unrestricted = unrestricted;
    req.spin_density = p.direct_spin;
    req.active = shared.active;
    req.force_out = p.force;
    req.mode = DirectRysForceMode::FusedRsh;
    req.coulomb_coefficient = cj;
    req.exchange_coefficient = short_ck;
    req.long_exchange_coefficient = long_ck;
    req.omega = omega;
    req.skip_class_mask = 0ULL;
    req.present_class_mask = shared.class_mask;
    req.class_heads = p.heads;
    error = launch_direct_rys_derivatives(req);
  } else {
    // General RSH retains its qualified fused source traversal and three slots.
    launch_bounded_shell_rsh_derivatives(
        unrestricted, shared.worker_blocks, shared.stream, shared.batch, shared.screening,
        shared.shell_bounds, p.shell_pair_density_bounds, p.bounded_pair_order,
        p.shell_pair_block_bounds, p.system_density_bounds, p.heads, shared.schwarz, p.direct_spin,
        shared.active, p.force, p.force_cursor, omega, cj, short_ck, long_ck);
    error = cudaGetLastError();
  }
  runtime::cuda_trace::trace_counter("isolated_canonical_lr", isolated_canonical_lr ? 1 : 0);
  runtime::cuda_trace::trace_counter("source_channels", 3);
  runtime::cuda_trace::trace_counter("device_to_host_bytes", 0);
  runtime::cuda_trace::trace_counter("host_to_device_bytes", 0);
  if (error != cudaSuccess) return error;
  int device = -1;
  error = cudaGetDevice(&device);
  if (error != cudaSuccess) return error;
  consumer({CudaDerivativeSourceKind::RangeSeparatedJk, CudaDerivativeConvention::Force, device,
            reinterpret_cast<void*>(shared.stream), p.force, nc, 3});
  if (isolated_canonical_lr) {
    error = cudaStreamSynchronize(shared.stream);
    if (error != cudaSuccess) return error;
  }
  drain.active = false;
  return cudaSuccess;
}

cudaError_t execute_generated_rsh_energy_derivatives(GeneratedExchangePlan& p, bool unrestricted,
                                                     const double* alpha, const double* beta,
                                                     double coulomb_coefficient,
                                                     double short_exchange_coefficient,
                                                     double long_exchange_coefficient, double omega,
                                                     std::vector<double>& derivatives) {
  if (!p.force_capability || p.bounded_pair_order == nullptr ||
      p.shell_pair_block_bounds == nullptr || p.force == nullptr || p.force_cursor == nullptr ||
      !std::isfinite(coulomb_coefficient) || !std::isfinite(short_exchange_coefficient) ||
      !std::isfinite(long_exchange_coefficient) || !std::isfinite(omega) || omega <= 0.0)
    return cudaErrorInvalidValue;
  // Bounded decomposition: the fused full-range J/K shell workers plus the
  // packaged omega=0.3 LR workers use two traversals of specialized sources.
  // Keep the three stationary source meanings: SR = Full - LR, with each
  // exchange source carrying its own functional coefficient. Other omegas
  // retain the fused source traversal below.
  if (omega == 0.3) {
    std::vector<double> full;
    auto error = execute_generated_full_range_energy_derivatives(
        p, unrestricted, alpha, beta, coulomb_coefficient, short_exchange_coefficient, full);
    if (error != cudaSuccess) return error;
    auto& shared = *p.shared;
    const auto b = shared.batch;
    const std::size_t coordinates = static_cast<std::size_t>(b.total_atoms) * 3U;
    if (short_exchange_coefficient == 0.0 && long_exchange_coefficient == 0.0) {
      // Disabled exchange must not form potentially overflowing spin products.
      // The full helper already drained its download and supplied a zero K row.
      full.resize(3U * coordinates, 0.0);
      derivatives = std::move(full);
      return cudaSuccess;
    }
    std::vector<double> long_force(coordinates);
    runtime::CudaStackGrowthScope stack_growth;
    struct HostResultDrain {
      cudaStream_t stream;
      bool active{true};
      ~HostResultDrain() {
        if (active) (void)cudaStreamSynchronize(stream);
      }
    } drain{shared.stream};
    error = cudaMemsetAsync(
        p.heads, 0, detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), shared.stream);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(p.force, 0, coordinates * sizeof(double), shared.stream);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(p.force_cursor, 0, sizeof(unsigned long long), shared.stream);
    if (error != cudaSuccess) return error;
    error = stack_growth.begin();
    if (error != cudaSuccess) return error;
    error = enqueue_generated_long_range_force(p, unrestricted, omega, 1.0, p.force);
    if (error != cudaSuccess) return error;
    error = cudaMemcpyAsync(long_force.data(), p.force, coordinates * sizeof(double),
                            cudaMemcpyDeviceToHost, shared.stream);
    if (error != cudaSuccess) return error;
    error = cudaStreamSynchronize(shared.stream);
    if (error != cudaSuccess) return error;
    drain.active = false;
    std::vector<double> result(3U * coordinates);
    for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate) {
      // The full helper publishes derivatives; the shell worker returns force.
      const double long_derivative = -long_force[coordinate];
      result[coordinate] = full[coordinate];
      result[coordinates + coordinate] =
          full[coordinates + coordinate] - short_exchange_coefficient * long_derivative;
      result[2U * coordinates + coordinate] = long_exchange_coefficient * long_derivative;
    }
    derivatives = std::move(result);
    return cudaSuccess;
  }
  auto error = prepare_generated_exchange_density(p, unrestricted, alpha, beta);
  if (error != cudaSuccess) return error;

  auto& shared = *p.shared;
  const auto b = shared.batch;
  const std::size_t coordinates = static_cast<std::size_t>(b.total_atoms) * 3U;
  std::vector<double> result(3U * coordinates);
  // The fused D2H may still be pending when submission or synchronization
  // fails. The retained device owner cannot protect this local host result.
  struct HostResultDrain {
    cudaStream_t stream;
    bool active{true};
    ~HostResultDrain() {
      if (active) (void)cudaStreamSynchronize(stream);
    }
  } drain{shared.stream};
  error = cudaMemsetAsync(p.heads, 0, detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                          shared.stream);
  if (error != cudaSuccess) return error;

  error = cudaMemsetAsync(p.force, 0, 3U * coordinates * sizeof(double), shared.stream);
  if (error != cudaSuccess) return error;
  error = cudaMemsetAsync(p.force_cursor, 0, sizeof(unsigned long long), shared.stream);
  if (error != cudaSuccess) return error;
  launch_bounded_shell_rsh_derivatives(
      unrestricted, shared.worker_blocks, shared.stream, b, shared.screening, shared.shell_bounds,
      p.shell_pair_density_bounds, p.bounded_pair_order, p.shell_pair_block_bounds,
      p.system_density_bounds, p.heads, shared.schwarz, p.direct_spin, shared.active, p.force,
      p.force_cursor, omega, coulomb_coefficient, short_exchange_coefficient,
      long_exchange_coefficient);
  error = cudaGetLastError();
  if (error != cudaSuccess) return error;
  error = cudaMemcpyAsync(result.data(), p.force, 3U * coordinates * sizeof(double),
                          cudaMemcpyDeviceToHost, shared.stream);
  if (error != cudaSuccess) return error;
  error = cudaStreamSynchronize(shared.stream);
  if (error != cudaSuccess) return error;
  drain.active = false;
  for (double& value : result) value = -value;
  derivatives = std::move(result);
  return cudaSuccess;
}

namespace {

cudaError_t enqueue_generated_coulomb_direct(GeneratedCoulombPlan& p, const double* density,
                                             const double* beta,
                                             const MatrixLibraryResources* matrices) {
  auto b = p.batch;
  // J reduces the summed density into its own FP64 metadata. The optional
  // cache belongs to K's spin-aware reduction: overwriting it here would mix
  // bounds during combined J/K and range-separated prepared execution.
  b.direct_fp32_density_bounds = nullptr;
  const auto output = generated_coulomb_output(p);
  // Native DDDD and materialized value consumers use this existing scatter
  // contract. Keep the binding local so shared K/derivative launches cannot
  // write into J's correction plane.
  b.reference_fock_correction = output.correction;
  const auto matrix = std::size_t(b.batch_size) * b.nbf * b.nbf;
  const auto cartesian = std::size_t(b.batch_size) * b.direct_nbf * b.direct_nbf;
  const auto rectangle = std::size_t(b.batch_size) * b.nbf * b.direct_nbf;
  if (beta) {
    cuda_df::launch_sum_spin_density_kernel(blocks(matrix), 128, 0, p.stream, matrix, density, beta,
                                            p.total_density);
    density = p.total_density;
  }
  if (matrices) {
    // J is dead until contraction. Borrow its Cartesian plane for both masked
    // stages instead of allocating another basis-transform workspace.
    auto status =
        launch_structured_basis(*matrices, tensor::StructuredOperation::DensityRight, b.batch_size,
                                1, b.nbf, b.direct_nbf, b.ao_to_direct_transform, density, nullptr,
                                p.active, p.temporary, p.coulomb, cartesian, p.projection_spans);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      status = launch_structured_basis(*matrices, tensor::StructuredOperation::DensityLeft,
                                       b.batch_size, 1, b.nbf, b.direct_nbf,
                                       b.ao_to_direct_transform, p.temporary, nullptr, p.active,
                                       p.density, p.coulomb, cartesian, p.projection_spans);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return cudaErrorUnknown;
  } else {
    launch_transform_density_to_direct_right_kernel(
        blocks(rectangle), 128, 0, p.stream, b.batch_size, 1, b.nbf, b.direct_nbf,
        b.ao_to_direct_transform, density, p.active, p.temporary, p.projection_spans);
    launch_transform_density_to_direct_left_kernel(
        blocks(cartesian), 128, 0, p.stream, b.batch_size, 1, b.nbf, b.direct_nbf,
        b.ao_to_direct_transform, p.temporary, p.active, p.density, p.projection_spans);
  }
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;

  // Generated J contracts the total Cartesian density. Reuse the Direct-HF
  // shell-pair reduction so screening is density-conditioned without adding a
  // second threshold or a J-specific notion of density magnitude.
  constexpr unsigned density_threads = 128U;
  launch_reduce_shell_pair_density_bounds_kernel(false, static_cast<unsigned>(b.total_shell_pairs),
                                                 density_threads,
                                                 3U * density_threads * sizeof(double), p.stream, b,
                                                 p.density, p.active, p.shell_pair_density_bounds);
  launch_reduce_bounded_system_density_bounds_kernel(
      static_cast<unsigned>(b.batch_size), density_threads,
      detail::kDirectShellPairClassCount * density_threads * sizeof(double), p.stream, b,
      p.shell_pair_density_bounds, p.system_density_bounds, p.system_pair_density_bounds);
  error = cudaGetLastError();
  if (error != cudaSuccess) return error;

  error = cudaMemsetAsync(p.coulomb, 0, product(cartesian, 2U * sizeof(double)), p.stream);
  if (error != cudaSuccess) return error;
  error = cudaMemsetAsync(p.heads, 0, detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                          p.stream);
  if (error != cudaSuccess) return error;
  std::size_t count = 0;
  const auto* kernels = generated::selected_fock_shell_kernels(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto cls = kernels[i].shell_class;
    if (!(p.value_class_mask & kGeneratedStreamingFockShellClassMask & (std::uint64_t{1} << cls)))
      continue;
    error = direct_fock_streaming_launcher(p.rys_fock_mask, cls)(
        cls, p.stream, false, p.worker_blocks, p.topology, b.shell_pair_primitive_offsets,
        b.shell_primitive_pairs, b.direct_ao_coefficients, b.positions, p.screening, false, 0,
        p.schwarz, p.density, output, p.heads + cls,
        p.admitted_shell_counts ? p.admitted_shell_counts + cls : nullptr, nullptr);
    if (error != cudaSuccess) return error;
  }
  if (p.value_class_mask & kNativeStreamingFockShellClassMask) {
    launch_bounded_direct_dddd_streaming_kernel(
        false, DirectScreeningPurpose::Fock, false, p.worker_blocks, 32, 0, p.stream, b, p.topology,
        p.screening, p.schwarz, p.density, p.active, p.coulomb, p.heads + kDdddShellClass, nullptr,
        p.admitted_shell_counts ? p.admitted_shell_counts + kDdddShellClass : nullptr);
  }
  return cudaGetLastError();
}

cudaError_t project_generated_coulomb(GeneratedCoulombPlan& p, double* coulomb,
                                      const MatrixLibraryResources* matrices) {
  if (coulomb == nullptr) return cudaErrorInvalidValue;
  const auto b = p.batch;
  const auto matrix = std::size_t(b.batch_size) * b.nbf * b.nbf;
  const auto rectangle = std::size_t(b.batch_size) * b.nbf * b.direct_nbf;
  const auto cartesian = product(
      product(static_cast<std::size_t>(b.batch_size), static_cast<std::size_t>(b.direct_nbf)),
      static_cast<std::size_t>(b.direct_nbf));
  // Fold once after all generated/native/bounded J writers, before projection
  // can discard their recovered low words. The next build resets both planes.
  launch_jk_compensation_fold(p.stream, p.coulomb, generated_coulomb_output(p).correction,
                              cartesian);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;
  if (matrices) {
    // The transformed density and its screening reductions are dead after J.
    // Every value/derivative invocation reconstructs them before reuse.
    const auto capacity = std::size_t(b.batch_size) * b.direct_nbf * b.direct_nbf;
    auto status =
        launch_structured_basis(*matrices, tensor::StructuredOperation::FockLeft, b.batch_size, 1,
                                b.nbf, b.direct_nbf, b.ao_to_direct_transform, p.coulomb, nullptr,
                                p.active, p.temporary, p.density, capacity, p.projection_spans);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      status = launch_structured_basis(*matrices, tensor::StructuredOperation::FockRight,
                                       b.batch_size, 1, b.nbf, b.direct_nbf,
                                       b.ao_to_direct_transform, p.temporary, p.zero, p.active,
                                       coulomb, p.density, capacity, p.projection_spans);
    return status == GENERATIVEQC_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
  }
  launch_transform_direct_fock_left_kernel(blocks(rectangle), 128, 0, p.stream, b.batch_size, 1,
                                           b.nbf, b.direct_nbf, b.ao_to_direct_transform, p.coulomb,
                                           p.active, p.temporary, p.projection_spans);
  launch_transform_direct_fock_right_kernel(
      blocks(matrix), 128, 0, p.stream, b.batch_size, 1, b.nbf, b.direct_nbf,
      b.ao_to_direct_transform, p.temporary, p.zero, p.active, coulomb, p.projection_spans);
  return cudaGetLastError();
}

}  // namespace

cudaError_t enqueue_generated_coulomb(GeneratedCoulombPlan& p, const double* density,
                                      const double* beta, double* coulomb,
                                      const MatrixLibraryResources* matrices) {
  if (!p.value_capability) return cudaErrorNotSupported;
  runtime::cuda_trace::TraceOperation trace("direct_j", p.stream,
                                            {static_cast<std::size_t>(p.batch.batch_size),
                                             static_cast<std::size_t>(p.batch.nbf), 0, true, true});
  runtime::cuda_trace::trace_counter("prepared_rys_class_mask", p.rys_fock_mask);
  runtime::cuda_trace::trace_counter("transform_public_dimension", p.batch.nbf);
  runtime::cuda_trace::trace_counter("transform_direct_dimension", p.batch.direct_nbf);
  runtime::cuda_trace::trace_counter("transform_span_elements", p.projection_span_elements);
  runtime::cuda_trace::trace_counter("transform_dense_elements", p.projection_dense_elements);
  auto error = enqueue_generated_coulomb_direct(p, density, beta, matrices);
  return error == cudaSuccess ? project_generated_coulomb(p, coulomb, matrices) : error;
}

cudaError_t enqueue_generated_coulomb(GeneratedExchangePlan& p, bool unrestricted,
                                      const double* alpha, const double* beta, double* coulomb,
                                      const MatrixLibraryResources* matrices) {
  if (p.shared == nullptr || (!p.shared->value_capability && !p.bounded_value_capability) ||
      coulomb == nullptr)
    return cudaErrorNotSupported;
  runtime::cuda_trace::TraceOperation trace(
      "direct_j", p.shared->stream,
      {static_cast<std::size_t>(p.shared->batch.batch_size),
       static_cast<std::size_t>(p.shared->batch.nbf), 0, true, true});
  runtime::cuda_trace::trace_counter("prepared_rys_class_mask", p.shared->rys_fock_mask);
  runtime::cuda_trace::trace_counter("transform_public_dimension", p.shared->batch.nbf);
  runtime::cuda_trace::trace_counter("transform_direct_dimension", p.shared->batch.direct_nbf);
  runtime::cuda_trace::trace_counter("transform_span_elements", p.shared->projection_span_elements);
  runtime::cuda_trace::trace_counter("transform_dense_elements",
                                     p.shared->projection_dense_elements);
  auto error = prepare_generated_exchange_density(p, unrestricted, alpha, beta, matrices);
  return error == cudaSuccess
             ? enqueue_generated_coulomb_prepared(p, unrestricted, alpha, beta, coulomb, matrices)
             : error;
}

cudaError_t enqueue_generated_rsh_values(GeneratedExchangePlan& p, bool unrestricted,
                                         const double* alpha, const double* beta, double* coulomb,
                                         double* full_alpha_exchange, double* full_beta_exchange,
                                         double* range_alpha_exchange, double* range_beta_exchange,
                                         DirectCoulombRange range, double omega) {
  if (p.shared == nullptr || !p.bounded_value_capability || coulomb == nullptr ||
      full_alpha_exchange == nullptr || range_alpha_exchange == nullptr ||
      (unrestricted ? (full_beta_exchange == nullptr || range_beta_exchange == nullptr)
                    : (full_beta_exchange != nullptr || range_beta_exchange != nullptr)) ||
      range == DirectCoulombRange::Full || !std::isfinite(omega) || omega <= 0.0)
    return cudaErrorNotSupported;
  auto& shared = *p.shared;
  const auto b = shared.batch;
  auto error = prepare_generated_exchange_density(p, unrestricted, alpha, beta);
  if (error != cudaSuccess) return error;

  if (direct_rys_values_enabled() && b.direct_maximum_shell_angular <= 3U) {
    const std::size_t batch = static_cast<std::size_t>(b.batch_size);
    const std::size_t direct_matrix = product(static_cast<std::size_t>(b.direct_nbf), b.direct_nbf);
    const std::size_t cartesian = product(batch, direct_matrix);
    // Clear Coulomb (2 planes for compensation fold) and both Cartesian K planes.
    // For RHF (spin_count==1), p.direct_exchange holds 2*cartesian doubles:
    // [0..cartesian) = Full K, [cartesian..2*cartesian) = Range K (zero extra VRAM).
    error =
        cudaMemsetAsync(shared.coulomb, 0, product(cartesian, 2U * sizeof(double)), shared.stream);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(p.direct_exchange, 0, product(cartesian, 2U * sizeof(double)),
                            shared.stream);
    if (error != cudaSuccess) return error;

    if (!unrestricted) {
      // Single-pass fused Full J + Full K + Range K over all present s/p/d/f classes
      // using 8-thread subwarps (16 < N <= 81), 32-thread warps (81 < N <= 360),
      // ket-chunked small kernels (N <= 16), and half-scatter + post-symmetrization.
      DirectRysValueLaunch req{};
      req.stream = shared.stream;
      req.worker_blocks = shared.worker_blocks;
      req.batch = b;
      req.topology = p.topology;
      req.screening_tolerance = shared.screening;
      req.schwarz_bounds = shared.schwarz;
      req.unrestricted = false;
      req.total_density = p.direct_spin;
      req.spin_density = p.direct_spin;
      req.active = shared.active;
      req.coulomb_out = shared.coulomb;
      req.full_k_out = p.direct_exchange;
      req.range_k_out = p.direct_exchange + cartesian;
      req.range_op = range;
      req.omega = omega;
      req.skip_class_mask = 0ULL;
      req.present_class_mask = shared.class_mask;
      req.class_heads = p.heads;
      error = launch_direct_rys_values(req);
      if (error != cudaSuccess) return error;
      error = project_generated_coulomb(shared, coulomb);
      if (error != cudaSuccess) return error;
      error = project_generated_exchange_plane(p, false, p.direct_exchange, full_alpha_exchange,
                                               nullptr);
      if (error != cudaSuccess) return error;
      return project_generated_exchange_plane(p, false, p.direct_exchange + cartesian,
                                              range_alpha_exchange, nullptr);
    }

    // UHF: sum Cartesian alpha+beta into shared.density, run fused Full J + Full K,
    // project both, then run specialized Range-Only Rys into p.direct_exchange.
    for (std::size_t s = 0; s < batch; ++s) {
      const double* da = p.direct_spin + (2U * s) * direct_matrix;
      const double* db = p.direct_spin + (2U * s + 1U) * direct_matrix;
      cuda_df::launch_sum_spin_density_kernel(blocks(direct_matrix), 128, 0, shared.stream,
                                              direct_matrix, da, db,
                                              shared.density + s * direct_matrix);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    DirectRysValueLaunch full_req{};
    full_req.stream = shared.stream;
    full_req.worker_blocks = shared.worker_blocks;
    full_req.batch = b;
    full_req.topology = p.topology;
    full_req.screening_tolerance = shared.screening;
    full_req.schwarz_bounds = shared.schwarz;
    full_req.unrestricted = true;
    full_req.total_density = shared.density;
    full_req.spin_density = p.direct_spin;
    full_req.active = shared.active;
    full_req.coulomb_out = shared.coulomb;
    full_req.full_k_out = p.direct_exchange;
    full_req.range_op = DirectCoulombRange::Full;
    full_req.skip_class_mask = 0ULL;
    full_req.present_class_mask = shared.class_mask;
    full_req.class_heads = p.heads;
    error = launch_direct_rys_values(full_req);
    if (error != cudaSuccess) return error;
    error = project_generated_coulomb(shared, coulomb);
    if (error != cudaSuccess) return error;
    error = project_generated_exchange_plane(p, true, p.direct_exchange, full_alpha_exchange,
                                             full_beta_exchange);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(p.direct_exchange, 0, product(cartesian, 2U * sizeof(double)),
                            shared.stream);
    if (error != cudaSuccess) return error;
    DirectRysValueLaunch range_req{};
    range_req.stream = shared.stream;
    range_req.worker_blocks = shared.worker_blocks;
    range_req.batch = b;
    range_req.topology = p.topology;
    range_req.screening_tolerance = shared.screening;
    range_req.schwarz_bounds = shared.schwarz;
    range_req.unrestricted = true;
    range_req.spin_density = p.direct_spin;
    range_req.active = shared.active;
    range_req.range_k_out = p.direct_exchange;
    range_req.range_op = range;
    range_req.omega = omega;
    range_req.skip_class_mask = 0ULL;
    range_req.present_class_mask = shared.class_mask;
    range_req.class_heads = p.heads;
    error = launch_direct_rys_values(range_req);
    if (error != cudaSuccess) return error;
    return project_generated_exchange_plane(p, true, p.direct_exchange, range_alpha_exchange,
                                            range_beta_exchange);
  }

  error = enqueue_generated_coulomb_prepared(p, unrestricted, alpha, beta, coulomb);
  if (error != cudaSuccess) return error;
  error = enqueue_generated_exchange_prepared(p, unrestricted, full_alpha_exchange,
                                              full_beta_exchange, DirectCoulombRange::Full, 0.0);
  if (error != cudaSuccess) return error;
  return enqueue_generated_exchange_prepared(p, unrestricted, range_alpha_exchange,
                                             range_beta_exchange, range, omega);
}

bool direct_shared_rsh_values_requested() noexcept {
  return cuda_policy::canonical_rsh_values_requested();
}

}  // namespace generativeqc::scf::cuda_execution
