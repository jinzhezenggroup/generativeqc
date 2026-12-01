#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <vector>

#include "generated_direct_resident_psss_schedule.cuh"
#include "integrals/ecp_cuda.hpp"
#include "molecule/basis.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_tile_validation.hpp"
#include "scf/cuda/eigensolver_types.hpp"
#include "scf/cuda/hf_initial_guess.hpp"
#include "scf/cuda/reference_eri_policy.hpp"
#include "scf/cuda/rhf_bucket_internal.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda/runtime_support.hpp"
#include "scf/cuda/topology.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf {

namespace {

using namespace cuda_execution;
using cuda_policy::bounded_direct_fock_only_diagnostic_requested;
using cuda_policy::bounded_direct_primary_streaming_fock_mask_requested;
using cuda_policy::bounded_direct_streaming_override_requested;
using cuda_policy::bounded_fock_class_timing_requested;
using cuda_policy::graph_native_eigensolver_override_requested;
using cuda_policy::resolve_mixed_precision_fock_policy;
using cuda_policy::reuse_converged_fock_requested;

void fill_global_failure(std::vector<RhfBucketItem>& outputs, generativeqc_status status) {
  for (RhfBucketItem& output : outputs) output.status = status;
}

bool checked_size_add(std::size_t first, std::size_t second, std::size_t& result) noexcept {
  if (second > std::numeric_limits<std::size_t>::max() - first) return false;
  result = first + second;
  return true;
}

bool checked_size_multiply(std::size_t first, std::size_t second, std::size_t& result) noexcept {
  if (first != 0 && second > std::numeric_limits<std::size_t>::max() / first) return false;
  result = first * second;
  return true;
}

}  // namespace

bool small_hf_cuda_resource_layout(std::size_t nbf, std::size_t direct_nbf, std::size_t atoms,
                                   std::size_t shells, std::size_t primitives,
                                   std::size_t diis_history, std::size_t spins,
                                   std::size_t& arena_bytes, std::size_t& plan_object_bytes) {
  if (cuda_policy::hf_matrix_profile_requested()) return false;
  // This contract intentionally covers the provider with no cuBLAS/cuSOLVER
  // workspace or exact-quartet descriptor table. Other routes need their own
  // compact provider-workspace query before they can advertise a global bound.
  const cuda_policy::SmallHfWorkload small_hf_workload{nbf, spins, 1U, spins};
  const auto small_hf_profitability =
      cuda_policy::resolve_small_hf_profitability(runtime::CudaTargetInfo{}, small_hf_workload);
  if (nbf == 0 || !small_hf_profitability.persistent_eri || nbf > kSmallEigensolverLimit ||
      small_hf_profitability.matrix.requires_provider_context() || direct_nbf < nbf ||
      direct_nbf > 2 * nbf || atoms == 0 || shells == 0 || shells > nbf || primitives == 0 ||
      diis_history > 64 || (spins != 1 && spins != 2))
    return false;
  const std::size_t pairs = shells * (shells + 1) / 2;
  const std::size_t blocks =
      detail::bounded_direct_queue_refill_count(pairs, detail::kBoundedDirectShellPairBlockSize);
  // The public resource ABI predates #990 and carries no incremental-policy bit.
  // Reserve the retained ΔD anchors unconditionally so this remains a safe upper bound.
  bool incremental_diis_gram = false;
  try {
    incremental_diis_gram = hf_incremental_diis_gram_requested(nbf, diis_history, spins);
  } catch (const std::invalid_argument&) {
    return false;
  }
  ArenaLayout layout{};
  if (!make_layout(1, nbf, direct_nbf, atoms, shells, pairs, blocks, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                   primitives, std::max<std::size_t>(1, diis_history), 0, spins, true, false, false,
                   false, false, false, false, true, layout, incremental_diis_gram))
    return false;
  arena_bytes = layout.bytes;
  plan_object_bytes =
      sizeof(CudaRhfBucketPlan) + (diis_work_requested() ? sizeof(DiisWorkReadback) : 0);
  return true;
}

bool small_hf_cuda_resource_layout_v2(std::size_t nbf, std::size_t direct_nbf, std::size_t atoms,
                                      const std::uint8_t* shell_angular_values,
                                      const std::size_t* shell_primitive_counts, std::size_t shells,
                                      std::size_t diis_history, std::size_t spins,
                                      int precision_mode, double energy_tolerance,
                                      double screening_tolerance, std::size_t& arena_bytes,
                                      std::size_t& plan_object_bytes) {
  if (cuda_policy::hf_matrix_profile_requested()) return false;
  using namespace cuda_execution;
  if (shell_angular_values == nullptr || shell_primitive_counts == nullptr || nbf == 0 ||
      nbf > kSmallEigensolverLimit || direct_nbf < nbf || direct_nbf > 2 * nbf || atoms == 0 ||
      shells == 0 || shells > nbf || diis_history > 64 || (spins != 1 && spins != 2) ||
      (precision_mode != GENERATIVEQC_PRECISION_FP64 &&
       precision_mode != GENERATIVEQC_PRECISION_AUTO) ||
      !std::isfinite(energy_tolerance) || energy_tolerance <= 0.0 ||
      !std::isfinite(screening_tolerance) || screening_tolerance <= 0.0) {
    return false;
  }

  // The current dry-run contract is for ordinary production execution. These
  // diagnostics either select a different topology schedule or own additional
  // allocations outside the normal arena, so fail closed instead of guessing.
  if (cuda_policy::bounded_direct_streaming_override_requested() ||
      cuda_policy::bounded_fock_class_timing_requested() ||
      cuda_policy::resolve_direct_tile_validation_policy().requested ||
      cuda_policy::graph_native_eigensolver_override_requested()) {
    return false;
  }

  const cuda_policy::SmallHfWorkload small_hf_workload{nbf, spins, 1U, spins};
  const auto small_hf_profitability =
      cuda_policy::resolve_small_hf_profitability(runtime::CudaTargetInfo{}, small_hf_workload);
  if (!small_hf_profitability.persistent_eri ||
      small_hf_profitability.matrix.requires_provider_context())
    return false;

  bool incremental_diis_gram = false;
  try {
    incremental_diis_gram = hf_incremental_diis_gram_requested(nbf, diis_history, spins);
  } catch (const std::invalid_argument&) {
    return false;
  }

  std::vector<std::uint8_t> shell_angular(shell_angular_values, shell_angular_values + shells);
  std::vector<std::int64_t> shell_direct_ao_offsets(shells + 1, 0);
  std::vector<std::int32_t> shell_pair_first;
  std::vector<std::int32_t> shell_pair_second;
  std::vector<std::int64_t> system_shell_pair_offsets{0};
  shell_pair_first.reserve(shells * (shells + 1) / 2);
  shell_pair_second.reserve(shell_pair_first.capacity());

  std::size_t primitive_count = 0;
  std::size_t direct_ao_count = 0;
  for (std::size_t shell = 0; shell < shells; ++shell) {
    if (shell_angular[shell] > kMaximumAngularMomentum || shell_primitive_counts[shell] == 0)
      return false;
    const std::size_t shell_direct_aos = molecule::cartesian_count(shell_angular[shell]);
    if (!checked_size_add(direct_ao_count, shell_direct_aos, direct_ao_count) ||
        direct_ao_count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) ||
        !checked_size_add(primitive_count, shell_primitive_counts[shell], primitive_count)) {
      return false;
    }
    shell_direct_ao_offsets[shell + 1] = static_cast<std::int64_t>(direct_ao_count);
  }
  if (direct_ao_count != direct_nbf || primitive_count == 0) return false;

  std::size_t shell_pair_primitive_count = 0;
  std::size_t psss_bra_pair_count = 0;
  std::size_t psss_resident_ket_pair_count = 0;
  for (std::size_t first = 0; first < shells; ++first) {
    for (std::size_t second = 0; second <= first; ++second) {
      if (first > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
          second > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return false;
      }
      shell_pair_first.push_back(static_cast<std::int32_t>(first));
      shell_pair_second.push_back(static_cast<std::int32_t>(second));
      std::size_t pair_primitives = 0;
      if (!checked_size_multiply(shell_primitive_counts[first], shell_primitive_counts[second],
                                 pair_primitives) ||
          !checked_size_add(shell_pair_primitive_count, pair_primitives,
                            shell_pair_primitive_count)) {
        return false;
      }
      const unsigned pair_order = static_cast<unsigned>(shell_angular[first]) +
                                  static_cast<unsigned>(shell_angular[second]);
      if (pair_order == 1U) ++psss_bra_pair_count;
      if (shell_angular[first] == 0U && shell_angular[second] == 0U) ++psss_resident_ket_pair_count;
    }
  }
  const std::size_t shell_pair_count = shell_pair_first.size();
  if (shell_pair_count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
    return false;
  system_shell_pair_offsets.push_back(static_cast<std::int64_t>(shell_pair_count));
  const std::size_t shell_pair_block_count = detail::bounded_direct_queue_refill_count(
      shell_pair_count, detail::kBoundedDirectShellPairBlockSize);

  std::size_t psss_chunks_per_bra = 0;
  if (psss_resident_ket_pair_count != 0) {
    psss_chunks_per_bra =
        (psss_resident_ket_pair_count + kResidentPsssThreads - 1) / kResidentPsssThreads;
  }
  std::size_t psss_resident_task_count = 0;
  if (!checked_size_multiply(psss_bra_pair_count, psss_chunks_per_bra, psss_resident_task_count)) {
    return false;
  }

  detail::DirectQuartetTaskLayout direct_task_layout{};
  if (!detail::make_direct_quartet_task_layout(
          shell_direct_ao_offsets, shell_angular, system_shell_pair_offsets, shell_pair_first,
          shell_pair_second, kMixedFockMinimumAngularOrder, direct_task_layout)) {
    return false;
  }

  // <=16-AO production shapes are fixed-topology. If that invariant ever
  // changes, refuse this v2 contract until the bounded schedule has its own
  // device-free capacity query rather than silently undercounting it.
  if (detail::direct_topology_requires_bounded_streaming(direct_task_layout.shell_quartet_count) ||
      direct_task_layout.exact_tile_count > detail::kDirectFixedTopologyTileLimit) {
    return false;
  }

  ArenaLayout energy_layout{};
  if (!make_layout(1, nbf, direct_nbf, atoms, shells, shell_pair_count, shell_pair_block_count, 0,
                   shell_pair_primitive_count, 0, 0, 0, 0, 0, 0, 0, primitive_count,
                   std::max<std::size_t>(1, diis_history), 0, spins, true, false, false, false,
                   false, false, false, true, energy_layout, incremental_diis_gram)) {
    return false;
  }

  const auto mixed_policy = cuda_policy::resolve_mixed_precision_fock_policy(
      static_cast<generativeqc_precision_mode>(precision_mode), energy_tolerance,
      screening_tolerance,
      direct_task_layout.system_mixed_capable_tile_counts.empty()
          ? 0.0
          : static_cast<double>(direct_task_layout.system_mixed_capable_tile_counts.front()));
  const bool mixed_precision_fock = mixed_policy.threshold.has_value();
  std::size_t fp32_shell_quartet_tile_count = 0;
  if (mixed_precision_fock) {
    for (std::size_t order = kMixedFockMinimumAngularOrder;
         order < detail::kDirectQuartetAngularOrderCount; ++order) {
      if (!checked_size_add(fp32_shell_quartet_tile_count,
                            direct_task_layout.angular_order_tile_counts[order],
                            fp32_shell_quartet_tile_count)) {
        return false;
      }
    }
  }

  // The runtime-selected AOT profile consumes a subset of these exact tiles.
  // Charging every compiler-valid tile is the profile-independent structural
  // upper bound, so the dry-run can stay device-free without undercounting a
  // future compatible profile.
  const std::size_t generated_shell_task_capacity = direct_task_layout.exact_tile_count;
  const std::size_t ppps_resident_ket_task_capacity =
      direct_task_layout.shell_class_tile_counts[kPppsShellClass];
  constexpr std::size_t kGenericOrderFive = 5;
  const std::size_t generic_order5_tile_capacity =
      direct_task_layout.angular_order_tile_counts[kGenericOrderFive];

  ArenaLayout force_layout{};
  if (!make_layout(1, nbf, direct_nbf, atoms, shells, shell_pair_count, shell_pair_block_count, 0,
                   shell_pair_primitive_count, psss_resident_task_count,
                   psss_resident_ket_pair_count, direct_task_layout.exact_tile_count,
                   fp32_shell_quartet_tile_count, generated_shell_task_capacity,
                   ppps_resident_ket_task_capacity, generic_order5_tile_capacity, primitive_count,
                   std::max<std::size_t>(1, diis_history), 0, spins, false, direct_nbf != nbf,
                   false, false, false, false, mixed_precision_fock, true, force_layout,
                   incremental_diis_gram)) {
    return false;
  }

  arena_bytes = std::max(energy_layout.bytes, force_layout.bytes);
  plan_object_bytes =
      sizeof(CudaRhfBucketPlan) + (diis_work_requested() ? sizeof(DiisWorkReadback) : 0);
  return true;
}

/** Retained numeric buffers, including cleared vectors and nested ECP payloads.
 * Object/container headers and allocator rounding are outside this contract. */
std::size_t cuda_execution::host_batch_numeric_bytes(const HostBatch& h) noexcept {
  auto bytes = runtime::vector_capacities(
      h.atom_offsets, h.atom_systems, h.atomic_numbers, h.positions, h.system_shell_offsets,
      h.shell_atoms, h.shell_angular, h.shell_ao_offsets, h.shell_direct_ao_offsets,
      h.shell_primitive_offsets, h.system_shell_pair_offsets, h.system_shell_quartet_offsets,
      h.system_shell_pair_block_offsets, h.system_shell_pair_block_quartet_offsets,
      h.shell_pair_systems, h.shell_pair_first, h.shell_pair_second, h.shell_pair_primitive_offsets,
      h.psss_resident_tasks, h.psss_resident_ket_pairs, h.ao_shells, h.ao_term_counts,
      h.ao_term_angular, h.ao_term_coefficients, h.direct_ao_shells, h.direct_ao_angular,
      h.direct_ao_coefficients, h.ao_to_direct_transform, h.primitive_exponents,
      h.primitive_coefficients, h.occupied, h.warm_mask, h.warm_density);
  for (const auto& system : h.ecp_systems) {
    bytes =
        runtime::add_capacity(bytes, runtime::vector_capacities(system.atoms, system.ecp_terms));
    for (const auto& shell : system.shells)
      bytes = runtime::add_capacity(bytes, runtime::vector_bytes(shell.primitives));
  }
  return bytes;
}

std::size_t hf_cuda_owned_device_bytes(const CudaRhfBucketPlan* plan) noexcept {
  if (plan == nullptr) return 0;
  const auto& resources = plan->resources;
  auto bytes = resources.arena_ == nullptr ? 0 : plan->layout.bytes;
  if (resources.solver_workspace_ != nullptr)
    bytes = runtime::add_capacity(bytes, resources.solver_workspace_bytes_);
  if (resources.direct_tile_validation_ != nullptr)
    bytes = runtime::add_capacity(bytes, sizeof(DirectTileValidationRecord));
  if (resources.reference_eri_ != nullptr)
    bytes = runtime::add_capacity(bytes, resources.reference_eri_bytes_);
  if (resources.reference_fock_correction_ != nullptr)
    bytes = runtime::add_capacity(bytes, resources.reference_fock_correction_bytes_);
  return bytes;
}

std::size_t hf_cuda_retained_host_numeric_bytes(const CudaRhfBucketPlan& plan) noexcept {
  auto bytes = runtime::add_capacity(
      cuda_execution::host_batch_numeric_bytes(plan.topology),
      runtime::vector_capacities(
          plan.cached_positions, plan.resident_warm_positions, plan.resident_warm_density,
          plan.resident_previous_energy, plan.frozen_warm_positions, plan.frozen_warm_density,
          plan.frozen_previous_energy, plan.bounded_direct_shell_pair_order,
          plan.bounded_stream_shell_pair_order, plan.bounded_stream_pair_class_offsets,
          plan.mixed_precision_system_census, plan.diis_work_readback));
  if (plan.last_ppps_queue_profile)
    bytes = runtime::add_capacity(
        bytes, runtime::vector_bytes(plan.last_ppps_queue_profile->ket_count_histogram));
  if (plan.last_inactive_eigensolver_profile)
    bytes = runtime::add_capacity(bytes,
                                  runtime::vector_bytes(*plan.last_inactive_eigensolver_profile));
  return plan.resources.matrix_binding_
             ? runtime::add_capacity(
                   bytes, tensor::CudaMatrixProductBinding::kPreparationHostBytes +
                              tensor::CudaStructuredProductBinding::kPreparationHostBytes)
             : bytes;
}

std::size_t hf_cuda_retained_numeric_bytes(const CudaRhfBucketPlan* plan) noexcept {
  if (plan == nullptr) return 0;
  const auto& resources = plan->resources;
  auto bytes = runtime::add_capacity(hf_cuda_owned_device_bytes(plan),
                                     hf_cuda_retained_host_numeric_bytes(*plan));
  if (resources.solver_host_workspace_ != nullptr)
    bytes = runtime::add_capacity(bytes, resources.solver_host_workspace_bytes_);
  return runtime::add_capacity(bytes, resources.provider_initialization_.retained_capacity(
                                          resources.provider_retained_bytes_));
}

std::size_t hf_cuda_reference_reuse_capacity(const CudaRhfBucketPlan& plan,
                                             const cuda_execution::HostBatch& candidate) noexcept {
  if (!plan.initialized || plan.resources.reference_peak_bytes_ == 0)
    return std::numeric_limits<std::size_t>::max();
  // The complete cold admission already includes candidate/topology copies,
  // construction schedules, and publication matrices. Charge only capacities
  // acquired since that successful admission; clear() does not free them.
  auto peak = plan.resources.reference_peak_bytes_;
  const auto host_bytes = hf_cuda_retained_host_numeric_bytes(plan);
  if (host_bytes > plan.reference_admitted_plan_host_bytes)
    peak = runtime::add_capacity(peak, host_bytes - plan.reference_admitted_plan_host_bytes);
  const auto candidate_bytes = cuda_execution::host_batch_numeric_bytes(candidate);
  if (candidate_bytes > plan.reference_admitted_candidate_host_bytes) {
    const auto growth = candidate_bytes - plan.reference_admitted_candidate_host_bytes;
    // Match reference_detail::base_capacity's four simultaneous host copies.
    for (unsigned copy = 0; copy != 4; ++copy) peak = runtime::add_capacity(peak, growth);
  }
  return std::max(peak, hf_cuda_retained_numeric_bytes(&plan));
}

CudaRhfBasisLayoutStats inspect_rhf_cuda_basis_layout(const std::vector<core::System>& systems) {
  std::vector<const std::vector<double>*> initial_densities(systems.size(), nullptr);
  HostBatch host;
  if (!pack_host_batch(systems, initial_densities, host)) {
    throw std::invalid_argument("systems cannot be represented by one CUDA RHF bucket");
  }

  const auto expanded_primitive_references = checked_expanded_primitive_references(systems);

  const std::size_t device_basis_bytes =
      host.system_shell_offsets.size() * sizeof(std::int64_t) +
      host.shell_atoms.size() * sizeof(std::int32_t) +
      host.shell_angular.size() * sizeof(std::uint8_t) +
      host.shell_ao_offsets.size() * sizeof(std::int64_t) +
      host.shell_direct_ao_offsets.size() * sizeof(std::int64_t) +
      host.shell_primitive_offsets.size() * sizeof(std::int64_t) +
      host.system_shell_pair_offsets.size() * sizeof(std::int64_t) +
      host.system_shell_quartet_offsets.size() * sizeof(std::int64_t) +
      host.shell_pair_systems.size() * sizeof(std::int32_t) +
      host.shell_pair_first.size() * sizeof(std::int32_t) +
      host.shell_pair_second.size() * sizeof(std::int32_t) +
      host.ao_shells.size() * sizeof(std::int32_t) +
      host.ao_term_counts.size() * sizeof(std::uint8_t) +
      host.ao_term_angular.size() * sizeof(std::uint8_t) +
      host.ao_term_coefficients.size() * sizeof(double) +
      host.direct_ao_shells.size() * sizeof(std::int32_t) +
      host.direct_ao_angular.size() * sizeof(std::uint8_t) +
      host.direct_ao_coefficients.size() * sizeof(double) +
      host.ao_to_direct_transform.size() * sizeof(double) +
      host.primitive_exponents.size() * sizeof(double) +
      host.primitive_coefficients.size() * sizeof(double);
  return {
      systems.size(),
      host.shell_atoms.size(),
      host.shell_pair_first.size(),
      static_cast<std::size_t>(host.system_shell_quartet_offsets.back()),
      host.ao_shells.size(),
      host.primitive_exponents.size(),
      expanded_primitive_references,
      device_basis_bytes,
      detail::direct_topology_requires_bounded_streaming(
          static_cast<std::size_t>(host.system_shell_quartet_offsets.back())),
      detail::direct_topology_requires_bounded_streaming(
          static_cast<std::size_t>(host.system_shell_quartet_offsets.back()))
          ? detail::kBoundedDirectQueueCapacity
          : 0,
  };
}

namespace {

std::vector<RhfBucketItem> run_hf_cuda_bucket_cached(
    CudaRhfBucketPlan** plan, const std::vector<core::System>& systems,
    const ScfOptions& requested_options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    bool unrestricted, bool shell_class_profiling, bool inactive_eigensolver_profiling,
    DirectHfArenaQuote* arena_quote = nullptr) {
  std::unique_lock<std::recursive_mutex> provider_guard;
  if (auto owner = requested_options.reference_provider_initialization_owner) {
    provider_guard = owner->acquire_borrow_lock();
    owner->require_current();
    if (!requested_options.reference_provider_initialization_intent ||
        owner->allowance_bytes() !=
            requested_options.reference_provider_initialization_intent->allowance_bytes() ||
        requested_options.reference_provider_initialization || unrestricted || systems.size() != 1)
      throw std::invalid_argument("pending reference owner/domain mismatch");
  } else if (requested_options.reference_provider_initialization_intent)
    throw std::invalid_argument("pending reference intent has no native lifetime owner");
  if (requested_options.hooks || requested_options.strict_initial_density) {
    // Host callbacks are an explicit CPU capability, never a device fallback.
    std::vector<RhfBucketItem> outputs(systems.size());
    fill_global_failure(outputs, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
    return outputs;
  }
  if (requested_options.preliminary_guess &&
      (unrestricted || requested_options.export_physical_reference ||
       requested_options.preliminary_guess->kind != initial_guess::PreliminaryKind::Huckel)) {
    std::vector<RhfBucketItem> outputs(systems.size());
    fill_global_failure(outputs, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
    return outputs;
  }

  // Resolve legacy internal callers once per prepared execution, before any
  // device setup. Fock kernels and final exact force assembly share this guard.
  ScfOptions execution_options = requested_options;
  bool incremental_diis_gram = false, ordered_diis_gram = false;
  try {
    const FockSpin spin = unrestricted ? FockSpin::Unrestricted : FockSpin::Restricted;
    if (!execution_options.resolved_fock_build.has_value()) {
      execution_options.resolved_fock_build = resolve_fock_build(
          make_hf_fock_spec(spin), FockBackend::Cuda, execution_options.screening_tolerance);
    }
    require_exact_direct_strategy(*execution_options.resolved_fock_build, spin, FockBackend::Cuda);
    if (execution_options.resolved_fock_build->screening_tolerance !=
        execution_options.screening_tolerance) {
      throw std::invalid_argument("CUDA screening differs from its resolved Fock strategy");
    }
    incremental_diis_gram = hf_incremental_diis_gram_requested(
        systems.empty() ? 0 : molecule::ao_count(systems.front()), execution_options.diis_history,
        unrestricted ? 2 : 1);
    ordered_diis_gram = incremental_diis_gram && hf_ordered_diis_gram_requested();
  } catch (const std::invalid_argument&) {
    std::vector<RhfBucketItem> outputs(systems.size());
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const ScfOptions& options = execution_options;

  if (plan == nullptr) {
    std::vector<RhfBucketItem> outputs(systems.size());
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  HostBatch candidate;
  preflight_reference_provider_initialization(options.reference_provider_initialization,
                                              options.export_physical_reference);
  runtime::CudaTargetInfo topology_target{};
  cuda_policy::HfMatrixProfileAdmission topology_profile;
  const auto topology_target_status = query_hf_cuda_target(
      device_id, topology_target, options.export_physical_reference ? nullptr : &topology_profile);
  if (topology_target_status != GENERATIVEQC_STATUS_SUCCESS) {
    std::vector<RhfBucketItem> outputs(systems.size());
    fill_global_failure(outputs, topology_target_status);
    return outputs;
  }
  unsigned reference_max_angular = 0;
  if (!systems.empty())
    for (const auto& shell : systems.front().shells)
      reference_max_angular = std::max(reference_max_angular, shell.angular_momentum);
  const bool reference_quartets =
      options.export_physical_reference && !systems.empty() &&
      reference_quartet_direct(molecule::ao_count(systems.front()), reference_max_angular);
  // The same decision must select both the Cartesian density/Fock transforms
  // here and the quartet device arena in execute_hf_cuda_bucket. A reference
  // export is a physical-state contract, not a matrix-direct packing request.
  const std::size_t spin_count = unrestricted ? 2 : 1;
  const auto* requested_profile =
      systems.empty() || systems.size() > std::numeric_limits<std::size_t>::max() / spin_count
          ? nullptr
          : topology_profile.for_workload(topology_target, molecule::ao_count(systems.front()),
                                          systems.size(), systems.size() * spin_count);
  const bool same_profile =
      *plan && (requested_profile ? (*plan)->topology.matrix_profile &&
                                        *(*plan)->topology.matrix_profile == *requested_profile
                                  : !(*plan)->topology.matrix_profile);
  bool allow_persistent_eri = !*plan || (*plan)->persistent_eri_enabled || !same_profile;
  const auto pack_candidate = [&] {
    candidate = HostBatch{};
    return pack_host_batch(systems, initial_densities, candidate, unrestricted,
                           options.export_physical_reference && !reference_quartets,
                           options.compute_forces || reference_quartets, ResidentPsssPolicy::Build,
                           HostBasisPacking::Scf, topology_target, {}, topology_profile,
                           allow_persistent_eri);
  };
  if (!pack_candidate()) {
    std::vector<RhfBucketItem> outputs(systems.size());
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  if (arena_quote) {
    CudaRhfBucketPlan cold_plan{};
    cold_plan.persistent_eri_enabled = allow_persistent_eri;
    return execute_hf_cuda_bucket_driver(cold_plan, candidate, systems, options, device_id,
                                         unrestricted, false, false, topology_target, nullptr,
                                         arena_quote);
  }
  double mixed_precision_fock_threshold = 0.0;
  bool mixed_precision_fock = false;
  if (*plan != nullptr && (*plan)->quartet_direct) {
    const auto mixed_precision_policy = resolve_mixed_precision_fock_policy(
        options.precision_mode, options.energy_tolerance, options.screening_tolerance,
        static_cast<double>((*plan)->mixed_precision_eligible_tile_count));
    if (mixed_precision_policy.threshold.has_value()) {
      mixed_precision_fock = true;
      mixed_precision_fock_threshold = *mixed_precision_policy.threshold;
    }
  }
  const bool reuse_converged_fock = reuse_converged_fock_requested();
  const bool graph_native_eigensolver_override = graph_native_eigensolver_override_requested();
  if (*plan != nullptr && (*plan)->initialized &&
      ((*plan)->resources.device_id_ != device_id || !same_topology((*plan)->topology, candidate) ||
       !compatible_hf_bucket_options(**plan, candidate, options) ||
       (*plan)->unrestricted != unrestricted ||
       (*plan)->shell_class_profiling != shell_class_profiling ||
       (*plan)->inactive_eigensolver_profiling != inactive_eigensolver_profiling ||
       (*plan)->bounded_fock_class_timing != bounded_fock_class_timing_requested() ||
       (*plan)->bounded_streaming_override != bounded_direct_streaming_override_requested() ||
       (*plan)->fock_only_diagnostic != bounded_direct_fock_only_diagnostic_requested() ||
       (*plan)->primary_streaming_fock_mask !=
           bounded_direct_primary_streaming_fock_mask_requested().value_or(0U) ||
       (*plan)->graph_native_eigensolver_override != graph_native_eigensolver_override ||
       (*plan)->reuse_converged_fock != reuse_converged_fock ||
       (*plan)->incremental_diis_gram != incremental_diis_gram ||
       (*plan)->ordered_diis_gram != ordered_diis_gram ||
       (*plan)->diis_work_enabled != diis_work_requested() ||
       (*plan)->one_electron_value_mapping != cuda_policy::one_electron_value_mapping_requested() ||
       (*plan)->mixed_precision_fock != mixed_precision_fock ||
       (*plan)->mixed_precision_fock_threshold != mixed_precision_fock_threshold)) {
    if (*plan && !try_retire_rhf_cuda_bucket_plan(plan))
      throw ProviderInitializationUnavailable("original CUDA reference owner could not retire");
  }
  bool execution_plan_reused = *plan != nullptr && (*plan)->initialized;
  if (execution_plan_reused) {
    // Admission proved the complete retained reference fits. Keep the driver's
    // exact option invariant aligned with the budget that this execution owns.
    (*plan)->options.reference_memory_budget_bytes = options.reference_memory_budget_bytes;
  }
  if (*plan == nullptr) {
    if (auto owner = options.reference_provider_initialization_owner) {
      if (owner->bucket())
        throw ProviderInitializationUnavailable(
            "reference source still borrows the original bucket");
      auto candidate_plan =
          std::unique_ptr<CudaRhfBucketPlan>(new (std::nothrow) CudaRhfBucketPlan{});
      if (!candidate_plan) {
        std::vector<RhfBucketItem> outputs(systems.size());
        fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        return outputs;
      }
      candidate_plan->options = options;
      auto* raw = candidate_plan.release();
      try {
        owner->attach_bucket(raw);
      } catch (...) {
        if (owner->bucket() != raw)
          delete raw;  // still inert and not adopted
        else {
          try {
            (void)owner->close_current();
          } catch (...) {
          }
        }
        throw;
      }
      *plan = raw;
    } else {
      *plan = new (std::nothrow) CudaRhfBucketPlan{};
      if (*plan == nullptr) {
        std::vector<RhfBucketItem> outputs(systems.size());
        fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        return outputs;
      }
    }
  }
  std::vector<initial_guess::PreliminaryDiagnostic> seed_diagnostics;
  (*plan)->persistent_eri_enabled = allow_persistent_eri;
  if (options.preliminary_guess) {
    seed_diagnostics.resize(systems.size());
    for (std::size_t index = 0; index < seed_diagnostics.size(); ++index) {
      auto& diagnostic = seed_diagnostics[index];
      diagnostic.requested_kind = static_cast<std::uint32_t>(options.preliminary_guess->kind);
      diagnostic.target_attempts = 1;
      if (initial_densities[index])
        diagnostic.outcome = initial_guess::PreliminaryOutcome::ExplicitDensity;
    }
  }
  const auto execute_driver = [&] {
    try {
      return execute_hf_cuda_bucket_driver(**plan, candidate, systems, options, device_id,
                                           unrestricted, shell_class_profiling,
                                           inactive_eigensolver_profiling, topology_target,
                                           options.preliminary_guess ? &seed_diagnostics : nullptr);
    } catch (...) {
      // Publication/allocation failures can leave a partially written arena.
      // Release it before propagating; never certify or reuse that generation.
      // Preserve the original driver/factory exception on unavailable close.
      // The context-owned calculation still retains the complete native owner.
      (void)try_retire_rhf_cuda_bucket_plan(plan);
      throw;
    }
  };
  std::vector<RhfBucketItem> outputs = execute_driver();
  for (unsigned attempt = 0;
       attempt < 2 && !(*plan)->initialized && !options.reference_provider_initialization_owner;
       ++attempt) {
    const bool retry_matrix =
        (*plan)->matrix_context_enabled && (*plan)->retry_without_matrix_context;
    const bool retry_eri = (*plan)->persistent_eri_enabled && (*plan)->retry_without_persistent_eri;
    if (!retry_matrix && !retry_eri) break;
    const bool matrix_context_enabled = (*plan)->matrix_context_enabled && !retry_matrix;
    allow_persistent_eri = (*plan)->persistent_eri_enabled && !retry_eri;
    if (!try_retire_rhf_cuda_bucket_plan(plan))
      throw ProviderInitializationUnavailable("original CUDA reference owner could not retire");
    execution_plan_reused = false;
    // Retire every old pointer before repacking transforms or rebuilding the
    // arena. Each optional feature can be disabled only once; neither retry
    // changes screening, precision, equations or the CUDA backend.
    if (retry_eri && !pack_candidate()) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      return outputs;
    }
    *plan = new (std::nothrow) CudaRhfBucketPlan{};
    if (*plan == nullptr) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      return outputs;
    }
    (*plan)->matrix_context_enabled = matrix_context_enabled;
    (*plan)->persistent_eri_enabled = allow_persistent_eri;
    outputs = execute_driver();
    for (auto& output : outputs) output.scf.precision.execution_retries += attempt + 1;
  }
  if (!(*plan)->initialized && !try_retire_rhf_cuda_bucket_plan(plan))
    throw ProviderInitializationUnavailable("original CUDA reference owner could not retire");
  for (std::size_t index = 0; index < seed_diagnostics.size(); ++index) {
    auto& diagnostic = seed_diagnostics[index];
    auto& result = outputs[index].scf;
    // Resident HF already counts operator work in its precision ledger. The
    // preparation/retry contract must use that census, not a default-zero
    // scalar counter. Leave the legacy no-policy public reporting unchanged.
    if (result.precision.operator_work_counters_valid) {
      result.fock_builds = result.precision.mixed_stage_fock_builds +
                           result.precision.strict_stage_fock_builds +
                           result.precision.post_scf_fock_builds;
    } else {
      diagnostic.work_counters_complete = false;
    }
    if (diagnostic.outcome == initial_guess::PreliminaryOutcome::Disabled) {
      diagnostic.outcome = initial_guess::PreliminaryOutcome::PreparationFailed;
      diagnostic.work_counters_complete = false;
    }
    outputs[index].scf.preliminary_guess = diagnostic;
    outputs[index].scf.initial_density_used =
        outputs[index].scf.initial_density_used ||
        diagnostic.outcome == initial_guess::PreliminaryOutcome::Used;
    const bool numerical_failure = outputs[index].status == GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    const bool exhausted =
        outputs[index].status == GENERATIVEQC_STATUS_SCF_NOT_CONVERGED ||
        (outputs[index].status == GENERATIVEQC_STATUS_SUCCESS && !outputs[index].scf.converged);
    if (diagnostic.outcome != initial_guess::PreliminaryOutcome::Used ||
        (!numerical_failure && !exhausted))
      continue;
    diagnostic.discarded_target_iterations = outputs[index].scf.iterations;
    diagnostic.discarded_target_fock_builds = outputs[index].scf.fock_builds;
    diagnostic.work_counters_complete = diagnostic.work_counters_complete && !numerical_failure;
    diagnostic.outcome = initial_guess::PreliminaryOutcome::TargetRetried;
    diagnostic.target_attempts = 2;
    // Release the original bucket before a single-item core retry. Never keep
    // two GPU arenas live or rerun already successful peers to repair one seed.
    candidate = cuda_execution::HostBatch{};
    if (*plan && !try_retire_rhf_cuda_bucket_plan(plan))
      throw ProviderInitializationUnavailable("original CUDA reference owner could not retire");
    execution_plan_reused = false;
    auto target_options = options;
    target_options.preliminary_guess.reset();
    auto retry =
        run_hf_cuda_bucket_cached(plan, {systems[index]}, target_options, {nullptr}, device_id,
                                  false, shell_class_profiling, inactive_eigensolver_profiling);
    outputs[index] = std::move(retry.front());
    auto& retried = outputs[index].scf;
    if (retried.precision.operator_work_counters_valid) {
      retried.fock_builds = retried.precision.mixed_stage_fock_builds +
                            retried.precision.strict_stage_fock_builds +
                            retried.precision.post_scf_fock_builds;
    } else {
      diagnostic.work_counters_complete = false;
    }
    outputs[index].scf.preliminary_guess = diagnostic;
  }
  for (auto& output : outputs) output.execution_plan_reused = execution_plan_reused;
  return outputs;
}

}  // namespace

generativeqc_status quote_hf_cuda_bucket_arena(const std::vector<core::System>& systems,
                                               const ScfOptions& options, int device_id,
                                               bool unrestricted, DirectHfArenaQuote& result) {
  if (systems.empty()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (options.export_physical_reference || options.reference_provider_initialization_owner ||
      options.reference_provider_initialization_intent || options.reference_provider_initialization)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  runtime::CudaDeviceScope device(device_id, std::nothrow);
  if (device.status() != cudaSuccess) return cuda_execution::cuda_status(device.status());
  CudaRhfBucketPlan* uncached = nullptr;
  DirectHfArenaQuote staged{};
  const auto items = run_hf_cuda_bucket_cached(
      &uncached, systems, options, std::vector<const std::vector<double>*>(systems.size(), nullptr),
      device_id, unrestricted, false, false, &staged);
  const auto restore = device.restore();
  if (restore != cudaSuccess) return cuda_execution::cuda_status(restore);
  if (items.front().status == GENERATIVEQC_STATUS_SUCCESS) result = staged;
  return items.front().status;
}

generativeqc_status append_hf_cuda_bucket_resources(
    const std::vector<core::System>& systems, const ScfOptions& options, int device_id,
    bool unrestricted, std::optional<std::uint64_t> retained_provider_allowance,
    std::optional<std::uint64_t> probe_provider_allowance, CudaDirectHfFleetResources& fleet,
    CudaDirectHfFleetResources::Lifetime lifetime) {
  if (systems.empty()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    using cuda_hf_capacity::product;
    using cuda_hf_capacity::sum;
    const auto aos = molecule::ao_count(systems.front());
    const auto spins = product(systems.size(), unrestricted ? 2u : 1u);
    DirectHfArenaQuote arena;
    const auto arena_status =
        quote_hf_cuda_bucket_arena(systems, options, device_id, unrestricted, arena);
    if (arena_status != GENERATIVEQC_STATUS_SUCCESS) return arena_status;
    DirectHfEigenWorkspaceQuote eigen;
    const auto eigen_status =
        quote_hf_cuda_eigen_workspace(aos, systems.size(), unrestricted, device_id, eigen);
    if (eigen_status != GENERATIVEQC_STATUS_SUCCESS) return eigen_status;
    std::uint64_t force_publication_host = 0;
    if (options.compute_forces) {
      // The device force scratch is part of the arena. Bound the simultaneous
      // host transfer and detached result vectors separately.
      for (const auto& system : systems) {
        force_publication_host =
            sum({force_publication_host, product(system.atoms.size(), 2 * 3 * sizeof(double))});
      }
    }
    std::uint64_t transient_device = 0, transient_host = 0;
    // A cold seed borrows the target arena/solver and releases its host
    // working matrices per item. ECP value/force staging is also serialized.
    for (const auto& system : systems) {
      const auto ecp = integrals::quote_ecp_cuda_add(system, options.compute_forces);
      transient_device = std::max<std::uint64_t>(transient_device, ecp.device_bytes);
      transient_host = std::max<std::uint64_t>(transient_host, ecp.host_staging_bytes);
      if (options.preliminary_guess) {
        transient_host = std::max<std::uint64_t>(
            transient_host, hf_cuda_cold_seed_host_bytes(system, *options.preliminary_guess));
      }
    }
    const ReferenceProviders retained{arena.matrix_provider, eigen.solver_provider_possible};
    const auto retained_allowance =
        retained.mask()
            ? retained_provider_allowance.value_or(provider_initialization_allowance({}, retained))
            : 0;
    const auto probe_allowance = eigen.probe_device_bytes
                                     ? probe_provider_allowance.value_or(
                                           provider_initialization_allowance({}, {false, true}))
                                     : 0;
    fleet.append({aos, spins, arena.packed_host_bytes, arena.explicit_device_bytes,
                  eigen.retained_host_bytes, eigen.retained_device_bytes, eigen.probe_host_bytes,
                  eigen.probe_device_bytes, retained_allowance, probe_allowance,
                  force_publication_host, transient_host, transient_device},
                 lifetime);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::bad_alloc&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::invalid_argument&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

std::vector<RhfBucketItem> run_rhf_cuda_bucket_cached(
    CudaRhfBucketPlan** plan, const std::vector<core::System>& systems, const ScfOptions& options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    bool shell_class_profiling, bool inactive_eigensolver_profiling) {
  return run_hf_cuda_bucket_cached(plan, systems, options, initial_densities, device_id, false,
                                   shell_class_profiling, inactive_eigensolver_profiling);
}

std::vector<RhfBucketItem> run_uhf_cuda_bucket_cached(
    CudaRhfBucketPlan** plan, const std::vector<core::System>& systems, const ScfOptions& options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    bool shell_class_profiling, bool inactive_eigensolver_profiling) {
  return run_hf_cuda_bucket_cached(plan, systems, options, initial_densities, device_id, true,
                                   shell_class_profiling, inactive_eigensolver_profiling);
}

void set_rhf_cuda_bucket_warm_start_updates(CudaRhfBucketPlan* plan, bool enabled) noexcept {
  if (plan == nullptr || plan->warm_start_updates_enabled == enabled) return;
  if (!enabled) {
    // Freeze only on the policy transition. Repeating the setter while fixed
    // must not replace the original post-cold dm0/seed with a later replay's
    // advanced resident state.
    plan->frozen_warm_positions = plan->resident_warm_positions;
    plan->frozen_warm_density = plan->resident_warm_density;
    plan->frozen_previous_energy = plan->resident_previous_energy;
  } else {
    plan->frozen_warm_positions.clear();
    plan->frozen_warm_density.clear();
    plan->frozen_previous_energy.clear();
  }
  plan->warm_start_updates_enabled = enabled;
}

void clear_rhf_cuda_bucket_warm_starts(CudaRhfBucketPlan* plan) noexcept {
  if (plan == nullptr) return;
  plan->resident_warm_positions.clear();
  plan->resident_warm_density.clear();
  plan->resident_previous_energy.clear();
  plan->frozen_warm_positions.clear();
  plan->frozen_warm_density.clear();
  plan->frozen_previous_energy.clear();
}

bool get_rhf_cuda_shell_class_profile(const CudaRhfBucketPlan* plan,
                                      CudaRhfShellClassProfile& profile) noexcept {
  if (plan == nullptr || !plan->last_shell_class_profile.has_value()) {
    return false;
  }
  profile = *plan->last_shell_class_profile;
  return true;
}

bool get_rhf_cuda_ppps_queue_profile(const CudaRhfBucketPlan* plan,
                                     CudaPppsQueueProfile& profile) noexcept {
  if (plan == nullptr || !plan->last_ppps_queue_profile.has_value()) {
    return false;
  }
  profile = *plan->last_ppps_queue_profile;
  return true;
}

bool get_rhf_cuda_eigensolver_diagnostic(const CudaRhfBucketPlan* plan,
                                         CudaEigensolverDiagnostic& diagnostic) noexcept {
  if (plan == nullptr || !plan->initialized) return false;
  diagnostic = plan->eigensolver_diagnostic;
  return true;
}

bool get_rhf_cuda_inactive_eigensolver_profile(const CudaRhfBucketPlan* plan,
                                               CudaInactiveEigensolverProfile& profile) noexcept {
  if (plan == nullptr || !plan->last_inactive_eigensolver_profile.has_value()) {
    return false;
  }
  profile = *plan->last_inactive_eigensolver_profile;
  return true;
}

bool get_rhf_cuda_final_state_audit(const CudaRhfBucketPlan* plan,
                                    CudaDirectFinalStateAudit& audit) noexcept {
  if (plan == nullptr || !plan->initialized ||
      plan->last_direct_final_state.route == CudaDirectFinalStateRoute::none) {
    return false;
  }
  audit = plan->last_direct_final_state;
  return true;
}

std::vector<RhfBucketItem> run_rhf_cuda_bucket(
    const std::vector<core::System>& systems, const ScfOptions& options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    bool shell_class_profiling, bool inactive_eigensolver_profiling) {
  CudaRhfBucketPlan* plan = nullptr;
  try {
    auto outputs =
        run_rhf_cuda_bucket_cached(&plan, systems, options, initial_densities, device_id,
                                   shell_class_profiling, inactive_eigensolver_profiling);
    destroy_rhf_cuda_bucket_plan(plan);
    return outputs;
  } catch (...) {
    destroy_rhf_cuda_bucket_plan(plan);
    throw;
  }
}

std::vector<RhfBucketItem> run_uhf_cuda_bucket(
    const std::vector<core::System>& systems, const ScfOptions& options,
    const std::vector<const std::vector<double>*>& initial_densities, int device_id,
    bool shell_class_profiling, bool inactive_eigensolver_profiling) {
  CudaRhfBucketPlan* plan = nullptr;
  try {
    auto outputs =
        run_uhf_cuda_bucket_cached(&plan, systems, options, initial_densities, device_id,
                                   shell_class_profiling, inactive_eigensolver_profiling);
    destroy_rhf_cuda_bucket_plan(plan);
    return outputs;
  } catch (...) {
    destroy_rhf_cuda_bucket_plan(plan);
    throw;
  }
}

bool try_retire_rhf_cuda_bucket_plan(CudaRhfBucketPlan** slot) noexcept {
  if (!slot || !*slot) return false;
  auto* plan = *slot;
  if (auto owner = plan->options.reference_provider_initialization_owner) {
    try {
      if (!owner->close_current().confirmed()) return false;
      *slot = nullptr;
      return true;
    } catch (...) {
      return false;
    }
  }
  delete std::exchange(*slot, nullptr);
  return true;
}

void destroy_rhf_cuda_bucket_plan(CudaRhfBucketPlan* plan) noexcept {
  if (!plan) return;
  if (auto owner = plan->options.reference_provider_initialization_owner) {
    try {
      (void)owner->close_current();
    } catch (...) {
    }
    return;
  }
  delete plan;
}

}  // namespace generativeqc::scf
