#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "generated_derivative_cuda_shell_aot.cuh"
#include "runtime/cuda_component_trace.hpp"
#include "scf/cuda/direct_angular_force.hpp"
#include "scf/cuda/direct_bounded_contraction.cuh"
#include "scf/cuda/direct_bounded_fallback.hpp"
#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_fock_order2.cuh"
#include "scf/cuda/direct_fock_quartet.cuh"
#include "scf/cuda/direct_force_class_domains.hpp"
#include "scf/cuda/direct_force_diagnostic.hpp"
#include "scf/cuda/direct_force_execution.cuh"
#include "scf/cuda/direct_force_order4_sources.cuh"
#include "scf/cuda/direct_force_order5_sources.cuh"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/cuda/direct_order_seven_force.hpp"
#include "scf/cuda/direct_queue_index.cuh"
#include "scf/cuda/direct_queue_profile.cuh"
#include "scf/cuda/direct_screening.cuh"
#include "scf/cuda/direct_task_encoding.cuh"
#include "scf/cuda/packed_basis.hpp"

// Allow NVCC separable-compilation builds to partition the force, range-force,
// per-operator angular-force, and Fock bounded-fallback kernel families into
// separate TUs while preserving single-TU compilation for Apple/CuMetal and
// non-device-linked builds.
#if !defined(GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE) &&                      \
    !defined(GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE) &&                \
    !defined(GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES) && \
    !defined(GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL) &&         \
    !defined(GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG) &&         \
    !defined(GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK)
#define GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE 1
#define GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE 1
#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES 1
#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL 1
#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG 1
#define GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK 1
#endif
#ifndef GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE
#define GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE 0
#endif
#ifndef GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE
#define GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE 0
#endif
#ifndef GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES
#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES 0
#endif
#ifndef GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL
#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL 0
#endif
#ifndef GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG
#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG 0
#endif
#ifndef GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK
#define GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK 0
#endif

namespace generativeqc::scf::cuda_execution {

namespace {
#if GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE ||                      \
    GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES || \
    GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL ||         \
    GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG
/** Qualification needs a resident cache and the retained derivative algebra.
 * Optional reachable/convolution schedules keep their existing force owner. */
__host__ __device__ bool materialized_pair_derivative_available(const DeviceBatch& batch) {
  return batch.direct_pair_materialized_derivatives && batch.shell_primitive_pairs &&
         batch.shell_pair_primitive_offsets && (batch.direct_coulomb_reachable & 2U) == 0U &&
         (batch.direct_hermite_convolution & 2U) == 0U;
}

/** The dedicated cooperative specialization has no generic recurrence frame.
 * Only a proved s/p/d basis makes every order-6/7 task one of its four classes;
 * mixed f bases, missing caches and optional recurrence modes retain fallback. */
__host__ __device__ bool cooperative_pair_derivative_available(const DeviceBatch& batch) {
  return batch.direct_pair_cooperative_derivatives && batch.direct_maximum_shell_angular <= 2U &&
         batch.shell_primitive_pairs && batch.shell_pair_primitive_offsets &&
         (batch.direct_coulomb_reachable & 2U) == 0U &&
         (batch.direct_hermite_convolution & 2U) == 0U;
}
#endif

__device__
    [[maybe_unused]] bool materialized_pair_derivative_task(const DeviceBatch& batch,
                                                            const ActiveShellQuartetTile& task) {
  return batch.shell_angular[batch.shell_pair_first[task.first_pair]] == 2U &&
         batch.shell_angular[batch.shell_pair_second[task.first_pair]] == 2U &&
         batch.shell_angular[batch.shell_pair_first[task.second_pair]] == 2U &&
         batch.shell_angular[batch.shell_pair_second[task.second_pair]] == 2U;
}

/** Reject another angular pass before its expensive density/Schwarz predicate.
 * The unpartitioned queue needs no angular metadata and keeps its original gate.
 * The -2 partition excludes dddd only under the caller's proved s/p/d bound.
 * This is ownership, not screening: the owning pass still runs every gate. */
template <int AngularOrder>
__host__ __device__ bool bounded_direct_angular_owner(const DeviceBatch& batch,
                                                      std::size_t first_pair,
                                                      std::size_t second_pair) {
  if constexpr (AngularOrder == -1) {
    return true;
  } else if constexpr (AngularOrder == -4) {
    // A class-major consumer owns every s/p/d quartet, not every order <= 8.
    // f-containing quartets of any total order retain this exact fallback.
    return batch.shell_angular[batch.shell_pair_first[first_pair]] > 2U ||
           batch.shell_angular[batch.shell_pair_second[first_pair]] > 2U ||
           batch.shell_angular[batch.shell_pair_first[second_pair]] > 2U ||
           batch.shell_angular[batch.shell_pair_second[second_pair]] > 2U;
  } else {
    const unsigned order = batch.shell_angular[batch.shell_pair_first[first_pair]] +
                           batch.shell_angular[batch.shell_pair_second[first_pair]] +
                           batch.shell_angular[batch.shell_pair_first[second_pair]] +
                           batch.shell_angular[batch.shell_pair_second[second_pair]];
    if constexpr (AngularOrder == -2)
      return order != 8U;
    else if constexpr (AngularOrder == -3)
      return order != 7U && order != 8U;
    else
      return order == AngularOrder;
  }
}
}  // namespace

/**
 * Enumerate, screen, queue, and drain shell pair-of-pairs hierarchically.
 *
 * A persistent CTA first claims one pair-block product. Conservative Schwarz
 * and density maxima reject the complete block without visiting its members;
 * surviving blocks are expanded in fixed 256-candidate chunks and retain the
 * exact shell-quartet predicate. This keeps storage bounded while replacing
 * the former unconditional O(N_shell^4) scan with a small O(N_shell^4/B^2)
 * outer domain plus exact work only in surviving blocks.
 */
template <bool Unrestricted, DirectScreeningPurpose Purpose, bool Force, int FixedAngularOrder = -1,
          int FixedRadialOperator = -1, bool PairDerivatives = false,
          bool CooperativeDerivatives = false, bool PureMaterializedDerivatives = false,
          unsigned MaximumAngularOrder = 12>
__global__ __launch_bounds__(kBoundedDirectThreads, 1) void bounded_direct_shell_quartet_kernel(
    DeviceBatch batch, double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* shell_pair_order,
    const double* shell_pair_block_bounds, const double* system_density_bounds,
    const std::uint64_t* enabled_mask_pointer, std::uint64_t enabled_mask,
    const std::uint32_t* bounded_generated_overflow, const double* schwarz_bounds,
    const double* density, const std::uint8_t* active, double* output,
    unsigned long long* global_cursor, DeviceShellClassProfileEntry* profile,
    double coulomb_coefficient, double exchange_coefficient,
    DirectRangeOperator runtime_radial_operator, double omega,
    double secondary_exchange_coefficient, bool coulomb_only, bool exchange_only,
    detail::BoundedDirectBlockDomain block_domain = {}) {
  static_assert(FixedAngularOrder < 0 || (Force && FixedAngularOrder <= 12));
  // A reduced call graph is admitted only by a proved host basis bound and a
  // fixed LR operator. It changes neither the queue nor its angular ownership.
  static_assert(MaximumAngularOrder == 12 ||
                (MaximumAngularOrder == 8 && Force &&
                 FixedRadialOperator == static_cast<int>(DirectRangeOperator::Long)));
  static_assert(!PairDerivatives || (Force && (FixedAngularOrder < 0 || FixedAngularOrder == 8)));
  static_assert(!CooperativeDerivatives ||
                (Force && !PairDerivatives && (FixedAngularOrder == 6 || FixedAngularOrder == 7)));
  static_assert(!PureMaterializedDerivatives ||
                (Force && PairDerivatives && FixedAngularOrder == 8));
  extern __shared__ __align__(16) unsigned char materialized_pair_workspace[];
  const auto radial_operator = FixedRadialOperator < 0
                                   ? runtime_radial_operator
                                   : static_cast<DirectRangeOperator>(FixedRadialOperator);
  // Prune unreachable radial operators at compile time when FixedRadialOperator
  // is known, preventing fixed-operator force kernels from instantiating
  // unrelated Full/LR/SR/RSH/AOT contraction trees.
  constexpr bool allow_full =
      FixedRadialOperator < 0 || FixedRadialOperator == static_cast<int>(DirectRangeOperator::Full);
  constexpr bool allow_full_sources =
      FixedRadialOperator < 0 ||
      FixedRadialOperator == static_cast<int>(DirectRangeOperator::FullSources);
  constexpr bool allow_long =
      FixedRadialOperator < 0 || FixedRadialOperator == static_cast<int>(DirectRangeOperator::Long);
  constexpr bool allow_short = FixedRadialOperator < 0 ||
                               FixedRadialOperator == static_cast<int>(DirectRangeOperator::Short);
  constexpr bool allow_rsh_sources =
      FixedRadialOperator < 0 ||
      FixedRadialOperator == static_cast<int>(DirectRangeOperator::RshSources);
  __shared__ ActiveShellQuartetTile queue[detail::kBoundedDirectQueueCapacity];
  __shared__ std::uint32_t queue_count;
  __shared__ unsigned long long block_quartet;
  const unsigned lane = threadIdx.x % detail::kDirectQuartetThreads;
  const unsigned warp = threadIdx.x / detail::kDirectQuartetThreads;
  constexpr auto full_block_candidates =
      detail::kBoundedDirectShellPairBlockSize * detail::kBoundedDirectShellPairBlockSize;
  constexpr auto indexed_page_candidates =
      full_block_candidates / detail::kBoundedDirectIndexedCandidatePages;
  static_assert(full_block_candidates % detail::kBoundedDirectIndexedCandidatePages == 0);
  static_assert(indexed_page_candidates <= detail::kBoundedDirectQueueCapacity);
  const std::size_t pages = block_domain.prefix ? detail::kBoundedDirectIndexedCandidatePages : 1U;
  const std::size_t products =
      block_domain.prefix ? block_domain.quartet_count
                          : static_cast<std::size_t>(batch.total_shell_pair_block_quartets);
  const std::size_t total = products * pages;

  while (true) {
    // Empty pages and screened/inactive claims bypass the candidate-loop barrier.
    // All warps must finish reading this claim before the leader overwrites it.
    __syncthreads();
    if (threadIdx.x == 0) {
      block_quartet = atomicAdd(global_cursor, 1ULL);
    }
    __syncthreads();
    if (block_quartet >= total) return;
    auto* traversal = Force && batch.direct_force_work
                          ? &batch.direct_force_work->traversal[FixedAngularOrder == 8 ? 2 : 0]
                          : nullptr;
    if (traversal && threadIdx.x == 0U) atomicAdd(&traversal->pages, 1ULL);

    const std::size_t packed_block_quartet = static_cast<std::size_t>(block_quartet) / pages;
    std::int32_t system = 0;
    std::size_t first_block = 0, second_block = 0;
    if (block_domain.prefix) {
      first_block = bounded_direct_block_row(block_domain.prefix, block_domain.row_count,
                                             packed_block_quartet);
      system = static_cast<std::int32_t>(bounded_direct_block_row(
          batch.system_shell_pair_block_offsets, batch.batch_size, first_block));
      second_block = static_cast<std::size_t>(batch.system_shell_pair_block_offsets[system]) +
                     packed_block_quartet - block_domain.prefix[first_block];
    } else {
      system = shell_pair_block_quartet_system(batch, packed_block_quartet);
      const auto local =
          packed_block_quartet -
          static_cast<std::size_t>(batch.system_shell_pair_block_quartet_offsets[system]);
      decode_lower_triangle(local, first_block, second_block);
      const auto begin = static_cast<std::size_t>(batch.system_shell_pair_block_offsets[system]);
      first_block += begin;
      second_block += begin;
    }
    if (active != nullptr && active[system] == 0) {
      if (traversal && threadIdx.x == 0U) atomicAdd(&traversal->inactive_pages, 1ULL);
      continue;
    }
    const std::size_t system_block_begin =
        static_cast<std::size_t>(batch.system_shell_pair_block_offsets[system]);
    const auto first_block_local = first_block - system_block_begin;
    const auto second_block_local = second_block - system_block_begin;
    if (!bounded_direct_block_pair_survives_screening<Purpose>(
            first_block, second_block, system, screening_tolerance, shell_pair_block_bounds,
            system_density_bounds, batch.direct_fp32_block_bounds,
            batch.direct_fp32_density_bounds)) {
      if (traversal && threadIdx.x == 0U) atomicAdd(&traversal->block_rejected_pages, 1ULL);
      continue;
    }

    const std::size_t system_pair_begin =
        static_cast<std::size_t>(batch.system_shell_pair_offsets[system]);
    const std::size_t system_pair_end =
        static_cast<std::size_t>(batch.system_shell_pair_offsets[system + 1]);
    const std::size_t first_ordered_begin =
        system_pair_begin + first_block_local * detail::kBoundedDirectShellPairBlockSize;
    const std::size_t second_ordered_begin =
        system_pair_begin + second_block_local * detail::kBoundedDirectShellPairBlockSize;
    const std::size_t first_count =
        min(detail::kBoundedDirectShellPairBlockSize, system_pair_end - first_ordered_begin);
    const std::size_t second_count =
        min(detail::kBoundedDirectShellPairBlockSize, system_pair_end - second_ordered_begin);
    const bool same_block = first_block == second_block;
    const std::size_t candidate_count =
        same_block ? first_count * (first_count + 1) / 2 : first_count * second_count;

    const std::size_t page_begin =
        block_domain.prefix ? (block_quartet % pages) * indexed_page_candidates : 0U;
    const std::size_t page_end = block_domain.prefix
                                     ? min(candidate_count, page_begin + indexed_page_candidates)
                                     : candidate_count;
    // #1978 qualified a 128-thread full-range force CTA. Admission must
    // follow the actual force launch width so a smaller CTA does not skip the
    // second half of a 256-candidate queue page.
    const unsigned candidate_packet = Force ? blockDim.x : detail::kBoundedDirectQueueCapacity;
    for (std::size_t candidate_begin = page_begin; candidate_begin < page_end;
         candidate_begin += candidate_packet) {
      if (threadIdx.x == 0) queue_count = 0;
      __syncthreads();
      const std::size_t candidate = candidate_begin + threadIdx.x;
      if (candidate < page_end) {
        std::size_t first_local = 0;
        std::size_t second_local = 0;
        if (same_block) {
          decode_lower_triangle(candidate, first_local, second_local);
        } else {
          first_local = candidate / second_count;
          second_local = candidate % second_count;
        }
        const auto first_candidate = shell_pair_order[first_ordered_begin + first_local];
        const auto second_candidate = shell_pair_order[second_ordered_begin + second_local];
        // Sorting changes scheduling, never the canonical scientific task orientation.
        const std::size_t first_pair = max(first_candidate, second_candidate);
        const std::size_t second_pair = min(first_candidate, second_candidate);
        if (traversal) atomicAdd(&traversal->candidates, 1ULL);
        const bool owned =
            bounded_direct_angular_owner<FixedAngularOrder>(batch, first_pair, second_pair);
        auto* census = Force && owned ? direct_force_task_work(
                                            batch, {static_cast<std::uint32_t>(first_pair),
                                                    static_cast<std::uint32_t>(second_pair), 0U})
                                      : nullptr;
        if (census) atomicAdd(&census->enumerated, 1ULL);
        if (!owned && traversal) atomicAdd(&traversal->angular_rejected, 1ULL);
        const bool survives =
            owned && direct_shell_quartet_survives_screening<Unrestricted, Purpose>(
                         batch, first_pair, second_pair, screening_tolerance, shell_pair_bounds,
                         shell_pair_density_bounds, nullptr, exchange_only, coulomb_only);
        if (census && !survives) atomicAdd(&census->shell_screened, 1ULL);
        if (survives) {
          const std::int32_t first_shell = batch.shell_pair_first[first_pair];
          const std::int32_t second_shell = batch.shell_pair_second[first_pair];
          const std::int32_t third_shell = batch.shell_pair_first[second_pair];
          const std::int32_t fourth_shell = batch.shell_pair_second[second_pair];
          const unsigned shell_class = direct_quartet_shell_class_device(
              batch.shell_angular[first_shell], batch.shell_angular[second_shell],
              batch.shell_angular[third_shell], batch.shell_angular[fourth_shell]);
          const bool generated_class =
              bounded_generated_overflow[shell_class] == 0U &&
              bounded_generated_class_enabled(shell_class, enabled_mask_pointer, enabled_mask);
          // An angular pass owns an exact disjoint subset of the original
          // queue. Keep all scientific predicates and physical orientations.
          if (census)
            atomicAdd(generated_class ? &census->generated_owned : &census->admitted, 1ULL);
          if (!generated_class) {
            const std::uint32_t slot = atomicAdd(&queue_count, 1U);
            queue[slot] = {static_cast<std::uint32_t>(first_pair),
                           static_cast<std::uint32_t>(second_pair), 0U};
            if constexpr (Force) {
              profile_bounded_direct_shell_quartet(batch, queue[slot], profile);
            }
          }
        }
      }
      __syncthreads();

      // Retained low-order specialized tasks fit in one scalar lane. Drain
      // ssss/order2 Fock and order-zero-through-three force tasks concurrently before
      // assigning generic fallback classes one warp each. psss Fock is
      // compiler-owned; if that generated class is unavailable, order one
      // deliberately falls through to the generic full-warp oracle/fallback.
      if constexpr (CooperativeDerivatives) {
        // This pure consumer shares the existing bounded queue and predicates,
        // but never instantiates the generic private Coulomb/AD workspace.
        auto& workspace = *reinterpret_cast<CooperativeDirectPairDerivativeRecurrence*>(
            materialized_pair_workspace);
        for (std::uint32_t slot = 0; slot < queue_count; ++slot) {
          constexpr auto mode =
              FixedRadialOperator == static_cast<int>(DirectRangeOperator::FullSources)
                  ? DirectForceOutputMode::Separate
                  : DirectForceOutputMode::Combined;
          contract_cooperative_direct_pair_force<Unrestricted, mode>(
              batch, queue[slot], screening_tolerance, schwarz_bounds, density, active, output,
              coulomb_coefficient, exchange_coefficient, workspace);
          __syncthreads();
        }
      }
      if constexpr (PairDerivatives && (allow_full_sources || allow_full)) {
        // A complete CTA shares recurrence publication for the admitted shell.
        // The warp fallback skips precisely these dddd tasks. Retire readers
        // before queue mutation, including empty and screened component domains.
        if (radial_operator == DirectRangeOperator::FullSources ||
            radial_operator == DirectRangeOperator::Full) {
          auto& workspace = *reinterpret_cast<MaterializedDirectPairDerivativeRecurrence*>(
              materialized_pair_workspace);
          for (std::uint32_t slot = 0; slot < queue_count; ++slot) {
            if (materialized_pair_derivative_task(batch, queue[slot])) {
              if constexpr (allow_full_sources) {
                if (radial_operator == DirectRangeOperator::FullSources) {
                  contract_materialized_direct_pair_force<Unrestricted,
                                                          DirectForceOutputMode::Separate>(
                      batch, queue[slot], screening_tolerance, schwarz_bounds, density, active,
                      output, coulomb_coefficient, exchange_coefficient, workspace);
                  __syncthreads();
                  continue;
                }
              }
              if constexpr (allow_full) {
                contract_materialized_direct_pair_force<Unrestricted,
                                                        DirectForceOutputMode::Combined>(
                    batch, queue[slot], screening_tolerance, schwarz_bounds, density, active,
                    output, coulomb_coefficient, exchange_coefficient, workspace);
              }
            }
            __syncthreads();
          }
        }
      }
      if constexpr (FixedAngularOrder < 0 || FixedAngularOrder <= 5) {
        for (std::uint32_t slot = threadIdx.x; slot < queue_count; slot += blockDim.x) {
          const ActiveShellQuartetTile task = queue[slot];
          const std::int32_t first_shell = batch.shell_pair_first[task.first_pair];
          const std::int32_t second_shell = batch.shell_pair_second[task.first_pair];
          const std::int32_t third_shell = batch.shell_pair_first[task.second_pair];
          const std::int32_t fourth_shell = batch.shell_pair_second[task.second_pair];
          const unsigned angular_order =
              FixedAngularOrder >= 0
                  ? FixedAngularOrder
                  : batch.shell_angular[first_shell] + batch.shell_angular[second_shell] +
                        batch.shell_angular[third_shell] + batch.shell_angular[fourth_shell];
          if constexpr (Force) {
            if constexpr (FixedAngularOrder != -4 && (allow_full_sources || allow_full)) {
              if constexpr (FixedAngularOrder < 0 || FixedAngularOrder == 5) {
                if ((radial_operator == DirectRangeOperator::FullSources ||
                     radial_operator == DirectRangeOperator::Full) &&
                    angular_order == 5U) {
                  const unsigned shell_class = direct_quartet_shell_class_device(
                      batch.shell_angular[first_shell], batch.shell_angular[second_shell],
                      batch.shell_angular[third_shell], batch.shell_angular[fourth_shell]);
                  if (weighted_order5_source_class(shell_class)) {
                    if constexpr (allow_full_sources) {
                      if (radial_operator == DirectRangeOperator::FullSources) {
                        contract_two_electron_force_order5_sources<Unrestricted>(
                            shell_class, batch, task, screening_tolerance, schwarz_bounds, density,
                            active, output, coulomb_coefficient, exchange_coefficient);
                        continue;
                      }
                    }
                    if constexpr (allow_full) {
                      contract_two_electron_force_order5_sources<Unrestricted,
                                                                 DirectForceOutputMode::Combined>(
                          shell_class, batch, task, screening_tolerance, schwarz_bounds, density,
                          active, output, coulomb_coefficient, exchange_coefficient);
                    }
                  }
                  // f-containing order-five classes still belong to the warp fallback.
                  continue;
                }
              }
              if constexpr (FixedAngularOrder < 0 || FixedAngularOrder == 4) {
                if ((radial_operator == DirectRangeOperator::FullSources ||
                     radial_operator == DirectRangeOperator::Full) &&
                    angular_order == 4U) {
                  const unsigned shell_class = direct_quartet_shell_class_device(
                      batch.shell_angular[first_shell], batch.shell_angular[second_shell],
                      batch.shell_angular[third_shell], batch.shell_angular[fourth_shell]);
                  if (weighted_order4_source_class(shell_class)) {
                    if constexpr (allow_full_sources) {
                      if (radial_operator == DirectRangeOperator::FullSources) {
                        contract_two_electron_force_order4_sources<Unrestricted>(
                            shell_class, batch, task, screening_tolerance, schwarz_bounds, density,
                            active, output, coulomb_coefficient, exchange_coefficient);
                        continue;
                      }
                    }
                    if constexpr (allow_full) {
                      contract_two_electron_force_order4_sources<Unrestricted,
                                                                 DirectForceOutputMode::Combined>(
                          shell_class, batch, task, screening_tolerance, schwarz_bounds, density,
                          active, output, coulomb_coefficient, exchange_coefficient);
                    }
                  }
                  // Uncovered order-four classes are consumed by the warp fallback.
                  continue;
                }
              }
            }
            if constexpr (allow_long && (FixedAngularOrder < 0 || FixedAngularOrder == 4 ||
                                         FixedAngularOrder == 5)) {
              if (radial_operator == DirectRangeOperator::Long && batch.direct_force_lr_weighted &&
                  (angular_order == 4U || angular_order == 5U)) {
                const unsigned shell_class = direct_quartet_shell_class_device(
                    batch.shell_angular[first_shell], batch.shell_angular[second_shell],
                    batch.shell_angular[third_shell], batch.shell_angular[fourth_shell]);
                if constexpr (FixedAngularOrder < 0 || FixedAngularOrder == 4) {
                  if (weighted_order4_source_class(shell_class)) {
                    contract_two_electron_force_order4_sources<
                        Unrestricted, DirectForceOutputMode::Separate, true>(
                        shell_class, batch, task, screening_tolerance, schwarz_bounds, density,
                        active, output, 0.0, exchange_coefficient, omega);
                    continue;
                  }
                }
                if constexpr (FixedAngularOrder < 0 || FixedAngularOrder == 5) {
                  if (weighted_order5_source_class(shell_class)) {
                    contract_two_electron_force_order5_sources<
                        Unrestricted, DirectForceOutputMode::Separate, true>(
                        shell_class, batch, task, screening_tolerance, schwarz_bounds, density,
                        active, output, 0.0, exchange_coefficient, omega);
                  }
                }
                continue;
              }
            }
            if constexpr (allow_long && (FixedAngularOrder < 0 || FixedAngularOrder <= 3)) {
              if (radial_operator == DirectRangeOperator::Long && angular_order <= 3U) {
                const unsigned shell_class = direct_quartet_shell_class_device(
                    batch.shell_angular[first_shell], batch.shell_angular[second_shell],
                    batch.shell_angular[third_shell], batch.shell_angular[fourth_shell]);
                contract_two_electron_force_low_order_sources<Unrestricted, true>(
                    shell_class, batch, task, screening_tolerance, schwarz_bounds, density, active,
                    output, 0.0, exchange_coefficient, omega);
                continue;
              }
            }
            if constexpr ((allow_full || allow_full_sources) &&
                          (FixedAngularOrder < 0 || FixedAngularOrder <= 3)) {
              if (radial_operator != DirectRangeOperator::Full &&
                  radial_operator != DirectRangeOperator::FullSources) {
                continue;
              }
              if (angular_order <= 3U) {
                if constexpr (allow_full_sources) {
                  if (radial_operator == DirectRangeOperator::FullSources) {
                    contract_direct_force_precontracted_task<Unrestricted,
                                                             DirectForceOutputMode::Separate>(
                        batch, task, screening_tolerance, schwarz_bounds, density, active, output,
                        0U, coulomb_coefficient, exchange_coefficient);
                    continue;
                  }
                }
                if constexpr (allow_full) {
                  contract_direct_force_precontracted_task<Unrestricted,
                                                           DirectForceOutputMode::Combined>(
                      batch, task, screening_tolerance, schwarz_bounds, density, active, output, 0U,
                      coulomb_coefficient, exchange_coefficient);
                }
              }
            }
          } else {
            // The scalar low-order Fock shortcuts are full-range identities.
            // SR/LR exchange falls through to the compiler-owned Cartesian
            // range recurrence in the warp contraction below.
            if (radial_operator == DirectRangeOperator::Full && angular_order == 0U) {
              contract_fock_direct_quartet_subtile<Unrestricted, 0U>(
                  batch, &queue_count, queue + slot, screening_tolerance, schwarz_bounds, density,
                  active, output, nullptr, 0U, 0U, coulomb_only, exchange_only);
            } else if (radial_operator == DirectRangeOperator::Full && angular_order == 2U) {
              contract_fock_direct_order2_task<Unrestricted>(
                  batch, task, screening_tolerance, schwarz_bounds, density, active, output,
                  nullptr, coulomb_only, exchange_only);
            }
          }
        }
      }
      __syncthreads();

      // The split caller proves that every order-eight task is dddd. Its pure
      // consumer must not instantiate the unreachable generic AD frame. Mixed
      // f-containing angular passes still retain that complete warp fallback.
      if constexpr (!CooperativeDerivatives && !PureMaterializedDerivatives &&
                    (FixedAngularOrder < 0 || FixedAngularOrder >= 4)) {
        for (std::uint32_t slot = warp; slot < queue_count;
             slot += blockDim.x / detail::kDirectQuartetThreads) {
          const ActiveShellQuartetTile base = queue[slot];
          const std::int32_t first_shell = batch.shell_pair_first[base.first_pair];
          const std::int32_t second_shell = batch.shell_pair_second[base.first_pair];
          const std::int32_t third_shell = batch.shell_pair_first[base.second_pair];
          const std::int32_t fourth_shell = batch.shell_pair_second[base.second_pair];
          const unsigned angular_order =
              FixedAngularOrder >= 0
                  ? FixedAngularOrder
                  : batch.shell_angular[first_shell] + batch.shell_angular[second_shell] +
                        batch.shell_angular[third_shell] + batch.shell_angular[fourth_shell];
          const unsigned shell_class = direct_quartet_shell_class_device(
              batch.shell_angular[first_shell], batch.shell_angular[second_shell],
              batch.shell_angular[third_shell], batch.shell_angular[fourth_shell]);
          if constexpr (Force) {
            if constexpr (PairDerivatives) {
              if ((radial_operator == DirectRangeOperator::FullSources ||
                   radial_operator == DirectRangeOperator::Full) &&
                  materialized_pair_derivative_task(batch, base))
                continue;
            }
            if ((radial_operator == DirectRangeOperator::FullSources ||
                 radial_operator == DirectRangeOperator::Full) &&
                (weighted_order4_source_class(shell_class) ||
                 weighted_order5_source_class(shell_class)))
              continue;
            // One shell consumer replaces the same queue entry's AO subtiles;
            // no new candidate enumeration or screening predicate is introduced.
            if (radial_operator == DirectRangeOperator::Long && batch.direct_force_lr_weighted &&
                (weighted_order4_source_class(shell_class) ||
                 weighted_order5_source_class(shell_class)))
              continue;
            // Full/LR order 0--3 was consumed once by the scalar shell workers.
            // Short range, fused RSH and higher orders retain their qualified
            // Cartesian/AOT recurrence and bounded queue traversal.
            if ((radial_operator == DirectRangeOperator::Full ||
                 radial_operator == DirectRangeOperator::FullSources ||
                 radial_operator == DirectRangeOperator::Long) &&
                angular_order <= 3U)
              continue;
          } else {
            // Fock order one has no psss-specific handwritten fallback anymore.
            // Full-range order zero/two were consumed above. Range exchange must
            // traverse every angular class because full-range value kernels
            // cannot substitute SR/LR mathematics.
            if (radial_operator == DirectRangeOperator::Full &&
                (angular_order == 0U || angular_order == 2U))
              continue;
          }
          const std::size_t first_ao_count = shell_ao_pair_count(batch, base.first_pair);
          const std::size_t second_ao_count = shell_ao_pair_count(batch, base.second_pair);
          const std::size_t ao_quartets = base.first_pair == base.second_pair
                                              ? first_ao_count * (first_ao_count + 1) / 2
                                              : first_ao_count * second_ao_count;
          const std::uint32_t tile_count = static_cast<std::uint32_t>(
              (ao_quartets + detail::kDirectQuartetTileSize - 1) / detail::kDirectQuartetTileSize);
          const std::size_t subtile_count = detail::direct_quartet_subtiles_per_tile(angular_order);
          for (std::uint32_t tile = 0; tile < tile_count; ++tile) {
            if (lane == 0) queue[slot].tile = tile;
            __syncwarp();
            for (std::size_t subtile = 0; subtile < subtile_count; ++subtile) {
              if constexpr (Force) {
                if constexpr (FixedAngularOrder >= 4 &&
                              FixedRadialOperator ==
                                  static_cast<int>(DirectRangeOperator::FullSources)) {
                  contract_two_electron_force_quartet_subtile_scaled<Unrestricted,
                                                                     FixedAngularOrder, true>(
                      batch, &queue_count, queue + slot, screening_tolerance, schwarz_bounds,
                      density, active, output, 0U, coulomb_coefficient, exchange_coefficient,
                      subtile, lane);
                } else if constexpr (FixedAngularOrder >= 4 &&
                                     FixedRadialOperator ==
                                         static_cast<int>(DirectRangeOperator::Full)) {
                  // Match FullSources/Long fixed-order specialization so Full angular
                  // force passes do not instantiate the 13-order multi-operator fallback.
                  contract_two_electron_force_quartet_subtile_scaled<Unrestricted,
                                                                     FixedAngularOrder, false>(
                      batch, &queue_count, queue + slot, screening_tolerance, schwarz_bounds,
                      density, active, output, 0U, coulomb_coefficient, exchange_coefficient,
                      subtile, lane);
                } else if constexpr (FixedAngularOrder >= 4 &&
                                     FixedRadialOperator ==
                                         static_cast<int>(DirectRangeOperator::Long)) {
                  contract_two_electron_force_quartet_subtile_range_scaled<Unrestricted,
                                                                           FixedAngularOrder>(
                      batch, &queue_count, queue + slot, screening_tolerance, schwarz_bounds,
                      density, active, output, exchange_coefficient,
                      generativeqc::integrals::CoulombRange::Long, omega, subtile, lane);
                } else {
                  if (radial_operator == DirectRangeOperator::Full) {
                    if constexpr (allow_full) {
                      contract_bounded_direct_force_subtile_scaled<Unrestricted>(
                          batch, angular_order, &queue_count, queue + slot, screening_tolerance,
                          schwarz_bounds, density, active, output, coulomb_coefficient,
                          exchange_coefficient, subtile, lane);
                    }
                  } else if (radial_operator == DirectRangeOperator::FullSources) {
                    if constexpr (allow_full_sources) {
                      contract_bounded_direct_force_subtile_scaled<Unrestricted, true>(
                          batch, angular_order, &queue_count, queue + slot, screening_tolerance,
                          schwarz_bounds, density, active, output, coulomb_coefficient,
                          exchange_coefficient, subtile, lane);
                    }
                  } else if (radial_operator == DirectRangeOperator::RshSources) {
                    if constexpr (allow_rsh_sources) {
                      contract_bounded_direct_rsh_force_subtile<Unrestricted>(
                          batch, angular_order, &queue_count, queue + slot, screening_tolerance,
                          schwarz_bounds, density, active, output, coulomb_coefficient,
                          exchange_coefficient, secondary_exchange_coefficient, omega, subtile,
                          lane);
                    }
                  } else if constexpr (allow_long || allow_short) {
                    if (contract_packaged_derivative_shell_aot<Unrestricted>(
                            shell_class, radial_operator, omega, batch, &queue_count, queue + slot,
                            screening_tolerance, schwarz_bounds, density, active, output,
                            exchange_coefficient, subtile, lane)) {
                      // Exact shell-class package consumed this SR/LR subtile.
                    } else if (allow_long && omega == 0.3 &&
                               radial_operator == DirectRangeOperator::Long) {
                      if constexpr (allow_long) {
                        contract_bounded_direct_force_subtile_range_aot_scaled<
                            Unrestricted, generativeqc::integrals::CoulombRange::Long, 300,
                            MaximumAngularOrder>(batch, angular_order, &queue_count, queue + slot,
                                                 screening_tolerance, schwarz_bounds, density,
                                                 active, output, exchange_coefficient, subtile,
                                                 lane);
                      }
                    } else if (allow_short && omega == 0.3 &&
                               radial_operator == DirectRangeOperator::Short) {
                      if constexpr (allow_short) {
                        contract_bounded_direct_force_subtile_range_aot_scaled<
                            Unrestricted, generativeqc::integrals::CoulombRange::Short, 300,
                            MaximumAngularOrder>(batch, angular_order, &queue_count, queue + slot,
                                                 screening_tolerance, schwarz_bounds, density,
                                                 active, output, exchange_coefficient, subtile,
                                                 lane);
                      }
                    } else {
                      const auto range = !allow_short ? generativeqc::integrals::CoulombRange::Long
                                         : !allow_long
                                             ? generativeqc::integrals::CoulombRange::Short
                                             : (radial_operator == DirectRangeOperator::Long
                                                    ? generativeqc::integrals::CoulombRange::Long
                                                    : generativeqc::integrals::CoulombRange::Short);
                      contract_bounded_direct_force_subtile_range_scaled<Unrestricted,
                                                                         MaximumAngularOrder>(
                          batch, angular_order, &queue_count, queue + slot, screening_tolerance,
                          schwarz_bounds, density, active, output, exchange_coefficient, range,
                          omega, subtile, lane);
                    }
                  }
                }
              } else if (radial_operator == DirectRangeOperator::Full) {
                contract_bounded_direct_fock_subtile<Unrestricted>(
                    batch, angular_order, &queue_count, queue + slot, screening_tolerance,
                    schwarz_bounds, density, active, output, subtile, lane, coulomb_only,
                    exchange_only);
              } else {
                const auto range = radial_operator == DirectRangeOperator::Long
                                       ? generativeqc::integrals::CoulombRange::Long
                                       : generativeqc::integrals::CoulombRange::Short;
                contract_bounded_direct_fock_subtile<Unrestricted>(
                    batch, angular_order, &queue_count, queue + slot, screening_tolerance,
                    schwarz_bounds, density, active, output, subtile, lane, false, true, range,
                    omega);
              }
            }
            __syncwarp();
          }
        }
      }
      __syncthreads();
    }
  }
}

#if GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES || \
    GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL ||         \
    GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG
/**
 * Diagnostic angular partition of the retained molecular force consumer.
 *
 * Only orders reachable under the prepared basis bound are launched. Candidate
 * enumeration is repeated per pass, but ownership precedes scientific screening
 * and admitted source evaluation is disjoint. A missing bound retains all
 * thirteen passes; no register cap or different recurrence is introduced.
 * The cursor is reused sequentially on the caller's stream, so no new storage
 * or lifetime contract is needed.
 */
template <bool Unrestricted, DirectRangeOperator Range, unsigned Order = 0U>
cudaError_t launch_angular_force_passes(
    dim3 grid, dim3 block, cudaStream_t stream, DeviceBatch batch, double screening_tolerance,
    const double* shell_pair_bounds, const ShellPairDensityBounds* shell_pair_density_bounds,
    const std::uint32_t* pair_order, const double* block_bounds, const double* system_bounds,
    const std::uint32_t* class_state, const double* schwarz, const double* density,
    const std::uint8_t* active, double* output, unsigned long long* cursor,
    double coulomb_coefficient, double exchange_coefficient, double omega,
    detail::BoundedDirectBlockDomain domain, DirectForceResidentBraSchedule resident) {
  // The host packing proves this maximum; 255 is the unproved sentinel and
  // cannot prune any supported pass. An empty order needs no cursor reset.
  if constexpr (Order > 0U) {
    if (Order > 4U * batch.direct_maximum_shell_angular) return cudaSuccess;
  }
  auto launch_bounded = [&]() {
    auto error = cudaMemsetAsync(cursor, 0, sizeof(*cursor), stream);
    if (error != cudaSuccess) return error;
    auto launch = [&]<bool PairDerivatives, bool CooperativeDerivatives = false>() {
      constexpr std::size_t shared_bytes =
          CooperativeDerivatives ? sizeof(CooperativeDirectPairDerivativeRecurrence)
          : PairDerivatives      ? sizeof(MaterializedDirectPairDerivativeRecurrence)
                                 : 0U;
      bounded_direct_shell_quartet_kernel<Unrestricted, DirectScreeningPurpose::Force, true, Order,
                                          static_cast<int>(Range), PairDerivatives,
                                          CooperativeDerivatives>
          <<<grid, block, shared_bytes, stream>>>(
              batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds, pair_order,
              block_bounds, system_bounds, nullptr, 0U, class_state, schwarz, density, active,
              output, cursor, nullptr, coulomb_coefficient, exchange_coefficient, Range, omega, 0.0,
              false, Range == DirectRangeOperator::Long, domain);
    };
    // The 96-atom qualification wins at order seven but regresses order six.
    // Keep order six on the retained consumer until its cooperative schedule
    // earns selection independently; native qualification still covers it.
    if constexpr (Order == 7 && (Range == DirectRangeOperator::FullSources ||
                                 Range == DirectRangeOperator::Full)) {
      if (cooperative_pair_derivative_available(batch))
        launch.template operator()<false, true>();
      else
        launch.template operator()<false>();
    } else if constexpr (Order == 8 && (Range == DirectRangeOperator::FullSources ||
                                        Range == DirectRangeOperator::Full)) {
      if (materialized_pair_derivative_available(batch))
        launch.template operator()<true>();
      else
        launch.template operator()<false>();
    } else {
      launch.template operator()<false>();
    }
    return cudaGetLastError();
  };
  cudaError_t error = cudaSuccess;
  if constexpr (Order == 1U &&
                (Range == DirectRangeOperator::FullSources || Range == DirectRangeOperator::Full)) {
    // The resident lease owns the complete psss class. Replace this pass,
    // rather than adding a second traversal or masking individual channels.
    error = direct_force_resident_bra_schedule_available(resident)
                ? launch_direct_force_resident_bra(
                      Range == DirectRangeOperator::FullSources ? DirectForceOutputMode::Separate
                                                                : DirectForceOutputMode::Combined,
                      Unrestricted, stream, batch, resident, screening_tolerance, shell_pair_bounds,
                      shell_pair_density_bounds, true, schwarz, density, active, output, 0U,
                      coulomb_coefficient, exchange_coefficient)
                : launch_bounded();
  } else {
    error = launch_bounded();
  }
  if (error != cudaSuccess) return error;
  if constexpr (Order < 12U)
    return launch_angular_force_passes<Unrestricted, Range, Order + 1U>(
        grid, block, stream, batch, screening_tolerance, shell_pair_bounds,
        shell_pair_density_bounds, pair_order, block_bounds, system_bounds, class_state, schwarz,
        density, active, output, cursor, coulomb_coefficient, exchange_coefficient, omega, domain,
        resident);
  return cudaSuccess;
}

cudaError_t launch_bounded_direct_angular_force_full_sources(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident);

cudaError_t launch_bounded_direct_angular_force_full(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident);

cudaError_t launch_bounded_direct_angular_force_long(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident);

#define GENERATIVEQC_ANGULAR_FORCE(U, R)                                                           \
  launch_angular_force_passes<U, R>(                                                               \
      worker_blocks, kBoundedDirectThreads, stream, batch, screening_tolerance, shell_pair_bounds, \
      shell_pair_density_bounds, pair_order, block_bounds, system_bounds, class_state, schwarz,    \
      density, active, output, cursor, coulomb_coefficient, exchange_coefficient, omega, domain,   \
      resident)

#if GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES
cudaError_t launch_bounded_direct_angular_force_full_sources(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident) {
  return unrestricted ? GENERATIVEQC_ANGULAR_FORCE(true, DirectRangeOperator::FullSources)
                      : GENERATIVEQC_ANGULAR_FORCE(false, DirectRangeOperator::FullSources);
}

cudaError_t launch_bounded_direct_angular_force_kernel(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, DirectRangeOperator range, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident) {
  if (range != DirectRangeOperator::FullSources && range != DirectRangeOperator::Full &&
      range != DirectRangeOperator::Long)
    return cudaErrorInvalidValue;
#if defined(GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES) && \
    !GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL
  if (range == DirectRangeOperator::Long)
    return launch_bounded_direct_angular_force_long(
        unrestricted, worker_blocks, stream, batch, screening_tolerance, shell_pair_bounds,
        shell_pair_density_bounds, pair_order, block_bounds, system_bounds, class_state, schwarz,
        density, active, output, cursor, omega, coulomb_coefficient, exchange_coefficient, domain,
        resident);
  if (range == DirectRangeOperator::Full)
    return launch_bounded_direct_angular_force_full(
        unrestricted, worker_blocks, stream, batch, screening_tolerance, shell_pair_bounds,
        shell_pair_density_bounds, pair_order, block_bounds, system_bounds, class_state, schwarz,
        density, active, output, cursor, omega, coulomb_coefficient, exchange_coefficient, domain,
        resident);
  return launch_bounded_direct_angular_force_full_sources(
      unrestricted, worker_blocks, stream, batch, screening_tolerance, shell_pair_bounds,
      shell_pair_density_bounds, pair_order, block_bounds, system_bounds, class_state, schwarz,
      density, active, output, cursor, omega, coulomb_coefficient, exchange_coefficient, domain,
      resident);
#else
#define GENERATIVEQC_ANGULAR_FORCE_DIRECT(U, R)                                                    \
  launch_angular_force_passes<U, R>(                                                               \
      worker_blocks, kBoundedDirectThreads, stream, batch, screening_tolerance, shell_pair_bounds, \
      shell_pair_density_bounds, pair_order, block_bounds, system_bounds, class_state, schwarz,    \
      density, active, output, cursor, coulomb_coefficient, exchange_coefficient, omega, domain,   \
      resident)
  if (range == DirectRangeOperator::Long)
    return unrestricted ? GENERATIVEQC_ANGULAR_FORCE_DIRECT(true, DirectRangeOperator::Long)
                        : GENERATIVEQC_ANGULAR_FORCE_DIRECT(false, DirectRangeOperator::Long);
  if (range == DirectRangeOperator::Full)
    return unrestricted ? GENERATIVEQC_ANGULAR_FORCE_DIRECT(true, DirectRangeOperator::Full)
                        : GENERATIVEQC_ANGULAR_FORCE_DIRECT(false, DirectRangeOperator::Full);
  return unrestricted ? GENERATIVEQC_ANGULAR_FORCE_DIRECT(true, DirectRangeOperator::FullSources)
                      : GENERATIVEQC_ANGULAR_FORCE_DIRECT(false, DirectRangeOperator::FullSources);
#undef GENERATIVEQC_ANGULAR_FORCE_DIRECT
#endif
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL
cudaError_t launch_bounded_direct_angular_force_full(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident) {
  return unrestricted ? GENERATIVEQC_ANGULAR_FORCE(true, DirectRangeOperator::Full)
                      : GENERATIVEQC_ANGULAR_FORCE(false, DirectRangeOperator::Full);
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG
cudaError_t launch_bounded_direct_angular_force_long(
    bool unrestricted, unsigned worker_blocks, cudaStream_t stream, DeviceBatch batch,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* pair_order,
    const double* block_bounds, const double* system_bounds, const std::uint32_t* class_state,
    const double* schwarz, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* cursor, double omega, double coulomb_coefficient,
    double exchange_coefficient, detail::BoundedDirectBlockDomain domain,
    DirectForceResidentBraSchedule resident) {
  return unrestricted ? GENERATIVEQC_ANGULAR_FORCE(true, DirectRangeOperator::Long)
                      : GENERATIVEQC_ANGULAR_FORCE(false, DirectRangeOperator::Long);
}
#endif

#undef GENERATIVEQC_ANGULAR_FORCE
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE
cudaError_t launch_bounded_direct_shell_quartet_kernel_scaled(
    bool unrestricted, DirectScreeningPurpose purpose, dim3 grid, dim3 block,
    std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch, double screening_tolerance,
    const double* shell_pair_bounds, const ShellPairDensityBounds* shell_pair_density_bounds,
    const std::uint32_t* shell_pair_order, const double* shell_pair_block_bounds,
    const double* system_density_bounds, const std::uint64_t* enabled_mask_pointer,
    std::uint64_t enabled_mask, const std::uint32_t* bounded_generated_overflow,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* global_cursor, DeviceShellClassProfileEntry* profile,
    double coulomb_coefficient, double exchange_coefficient, bool separate_sources,
    detail::BoundedDirectBlockDomain block_domain, const GeneratedShellPairStream* force_topology,
    DirectSpdForceSchedule spd_schedule) {
  DirectForceDiagnostic diagnostic(stream);
  diagnostic.set_schedules(batch.direct_order_seven_page_size, batch.direct_dddd_force_class_major,
                           batch.direct_force_split_low);
  diagnostic.set_complete_domain(
      // The census is qualified for strict work. Mixed source attempts can
      // retry in FP64 and need their separate precision-owner accounting.
      purpose == DirectScreeningPurpose::Force && !batch.direct_force_fp32 &&
      batch.direct_maximum_shell_angular == 2U && materialized_pair_derivative_available(batch) &&
      cooperative_pair_derivative_available(batch) && force_topology &&
      block.x == kBoundedDirectThreads && block.y == 1U && block.z == 1U && block_domain.prefix &&
      (spd_schedule == DirectSpdForceSchedule::SpatialReuse ||
       spd_schedule == DirectSpdForceSchedule::RelativeReuse ||
       spd_schedule == DirectSpdForceSchedule::DensityReuse));
  if (purpose == DirectScreeningPurpose::Force && !batch.direct_force_work) {
    const auto status = diagnostic.prepare();
    if (status != cudaSuccess) return status;
    batch.direct_force_work = diagnostic.device();
  }
  runtime::cuda_trace::TraceOperation operation(
      purpose == DirectScreeningPurpose::Force ? "direct_force_classes" : "direct_bounded_fock",
      stream,
      {static_cast<std::size_t>(batch.batch_size), static_cast<std::size_t>(batch.direct_nbf)});
  const auto radial_operator =
      separate_sources ? DirectRangeOperator::FullSources : DirectRangeOperator::Full;
  // Pure-J derivatives must not retain shell tasks solely for unused K
  // density products. Reuse the existing source-specific predicate and its
  // unchanged force threshold; Fock-purpose compatibility callers keep theirs.
  const bool coulomb_only = purpose == DirectScreeningPurpose::Force && exchange_coefficient == 0.0;
  auto split = [&]<bool Unrestricted>() {
    // The admitted resident s/p/d cache supports the existing order-seven
    // cooperative algebra without another retained allocation. Its producer
    // needs the same plan's coherent class-major topology; without that view,
    // keep the qualified two-pass route rather than a third full-domain scan.
    const bool cooperative_available =
        force_topology != nullptr && cooperative_pair_derivative_available(batch);
    auto generic = [&]<int AngularOrder>() {
      bounded_direct_shell_quartet_kernel<Unrestricted, DirectScreeningPurpose::Force, true,
                                          AngularOrder>
          <<<grid, kBoundedDirectForceThreads, shared_bytes, stream>>>(
              batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
              shell_pair_order, shell_pair_block_bounds, system_density_bounds,
              enabled_mask_pointer, enabled_mask, bounded_generated_overflow, schwarz_bounds,
              density, active, output, global_cursor, profile, coulomb_coefficient,
              exchange_coefficient, radial_operator, 0.0, 0.0, coulomb_only, false, block_domain);
    };
    cudaError_t error;
    runtime::cuda_trace::TraceRegion low("direct_force_low_and_order6", stream);
    if (cooperative_available && block_domain.prefix &&
        (spd_schedule == DirectSpdForceSchedule::SpatialReuse ||
         spd_schedule == DirectSpdForceSchedule::RelativeReuse ||
         spd_schedule == DirectSpdForceSchedule::DensityReuse)) {
      error = launch_direct_force_spatial_spd_low(
          Unrestricted, grid, shared_bytes, stream, batch, screening_tolerance, shell_pair_bounds,
          shell_pair_density_bounds, shell_pair_order, shell_pair_block_bounds,
          system_density_bounds, enabled_mask_pointer, enabled_mask, bounded_generated_overflow,
          schwarz_bounds, density, active, output, global_cursor, profile, coulomb_coefficient,
          exchange_coefficient, separate_sources, block_domain,
          spd_schedule != DirectSpdForceSchedule::SpatialReuse, force_topology,
          spd_schedule == DirectSpdForceSchedule::DensityReuse);
    } else {
      if (cooperative_available)
        generic.template operator()<-3>();
      else
        generic.template operator()<-2>();
      error = cudaPeekAtLastError();
    }
    low.finish();
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(global_cursor, 0, sizeof(*global_cursor), stream);
    if (error != cudaSuccess) return error;
    // The existing explicit cooperative disable retains the qualified
    // two-pass control, including the generic order-seven fallback.
    if (cooperative_available) {
      runtime::cuda_trace::TraceRegion order7("direct_force_order7_cooperative", stream);
      error = launch_direct_order_seven_force(
          Unrestricted, grid, shared_bytes, stream, batch, force_topology, screening_tolerance,
          shell_pair_bounds, shell_pair_density_bounds, enabled_mask_pointer, enabled_mask,
          bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
          profile, coulomb_coefficient, exchange_coefficient, separate_sources,
          spd_schedule == DirectSpdForceSchedule::DensityReuse && block_domain.prefix);
      order7.finish();
      if (error != cudaSuccess) return error;
      error = cudaMemsetAsync(global_cursor, 0, sizeof(*global_cursor), stream);
      if (error != cudaSuccess) return error;
    }
    const auto workspace_bytes =
        std::max(shared_bytes, sizeof(MaterializedDirectPairDerivativeRecurrence));
    if (batch.direct_dddd_force_class_major && force_topology) {
      runtime::cuda_trace::TraceRegion order8("direct_force_order8_class_major", stream);
      return launch_direct_force_materialized_class(
          Unrestricted, grid, shared_bytes, stream, batch, force_topology, screening_tolerance,
          shell_pair_bounds, shell_pair_density_bounds, enabled_mask_pointer, enabled_mask,
          bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
          profile, coulomb_coefficient, exchange_coefficient, separate_sources);
    }
    auto materialized = [&]<DirectRangeOperator Range>() {
      runtime::cuda_trace::TraceRegion order8("direct_force_order8_materialized", stream);
      bounded_direct_shell_quartet_kernel<Unrestricted, DirectScreeningPurpose::Force, true, 8,
                                          static_cast<int>(Range), true, false, true>
          <<<grid, block, workspace_bytes, stream>>>(
              batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
              shell_pair_order, shell_pair_block_bounds, system_density_bounds,
              enabled_mask_pointer, enabled_mask, bounded_generated_overflow, schwarz_bounds,
              density, active, output, global_cursor, profile, coulomb_coefficient,
              exchange_coefficient, Range, 0.0, 0.0, coulomb_only, false, block_domain);
      return cudaPeekAtLastError();
    };
    return separate_sources ? materialized.template operator()<DirectRangeOperator::FullSources>()
                            : materialized.template operator()<DirectRangeOperator::Full>();
  };
  auto launch = [&]<bool Unrestricted, DirectScreeningPurpose Purpose, bool PairDerivatives>() {
    // Promote #1978's generic full-range force schedule. The materialized
    // derivative consumer owns six fixed 256-component slots and still needs
    // all 256 lanes; reducing it would silently omit half of each AO packet.
    if constexpr (!PairDerivatives) {
      if (block.x == kBoundedDirectThreads && block.y == 1U && block.z == 1U)
        block.x = kBoundedDirectForceThreads;
    }
    const auto workspace_bytes =
        PairDerivatives ? std::max(shared_bytes, sizeof(MaterializedDirectPairDerivativeRecurrence))
                        : shared_bytes;
    bounded_direct_shell_quartet_kernel<Unrestricted, Purpose, true, -1, -1, PairDerivatives>
        <<<grid, block, workspace_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, enabled_mask_pointer,
            enabled_mask, bounded_generated_overflow, schwarz_bounds, density, active, output,
            global_cursor, profile, coulomb_coefficient, exchange_coefficient, radial_operator, 0.0,
            0.0, coulomb_only, false, block_domain);
    return cudaPeekAtLastError();
  };
  auto select = [&]<bool Unrestricted, DirectScreeningPurpose Purpose>() {
    if constexpr (Purpose == DirectScreeningPurpose::Force) {
      // A mixed f basis is eligible only with this plan's coherent topology
      // and both unchanged resident derivative algebras. Per-class ownership
      // proves the s/p/d domain; the old whole-basis guard remains untouched.
      if (batch.direct_maximum_shell_angular == 3U && force_topology != nullptr &&
          batch.direct_pair_cooperative_derivatives &&
          materialized_pair_derivative_available(batch) && block.x == kBoundedDirectThreads &&
          block.y == 1U && block.z == 1U) {
        bounded_direct_shell_quartet_kernel<Unrestricted, Purpose, true, -4>
            <<<grid, kBoundedDirectForceThreads, shared_bytes, stream>>>(
                batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
                shell_pair_order, shell_pair_block_bounds, system_density_bounds,
                enabled_mask_pointer, enabled_mask, bounded_generated_overflow, schwarz_bounds,
                density, active, output, global_cursor, profile, coulomb_coefficient,
                exchange_coefficient, radial_operator, 0.0, 0.0, coulomb_only, false, block_domain);
        const auto error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
        return launch_direct_force_class_domains(
            Unrestricted, grid, shared_bytes, stream, batch, force_topology, screening_tolerance,
            shell_pair_bounds, shell_pair_density_bounds, enabled_mask_pointer, enabled_mask,
            bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
            profile, coulomb_coefficient, exchange_coefficient, separate_sources);
      }
      if (batch.direct_maximum_shell_angular == 2U &&
          materialized_pair_derivative_available(batch) && block.x == kBoundedDirectThreads &&
          block.y == 1U && block.z == 1U)
        return split.template operator()<Unrestricted>();
    }
    // Unproved/f bases, custom launch dimensions and missing optional caches
    // retain the complete mixed consumer and its original workspace contract.
    if (materialized_pair_derivative_available(batch))
      return launch.template operator()<Unrestricted, Purpose, true>();
    else
      return launch.template operator()<Unrestricted, Purpose, false>();
  };
  if (unrestricted) {
    if (purpose == DirectScreeningPurpose::Fock)
      return diagnostic.finish(select.template operator()<true, DirectScreeningPurpose::Fock>());
    else
      return diagnostic.finish(select.template operator()<true, DirectScreeningPurpose::Force>());
  } else {
    if (purpose == DirectScreeningPurpose::Fock)
      return diagnostic.finish(select.template operator()<false, DirectScreeningPurpose::Fock>());
    else
      return diagnostic.finish(select.template operator()<false, DirectScreeningPurpose::Force>());
  }
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE
void launch_bounded_direct_range_exchange_force_kernel(
    bool unrestricted, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* shell_pair_order,
    const double* shell_pair_block_bounds, const double* system_density_bounds,
    const std::uint32_t* bounded_generated_overflow, const double* schwarz_bounds,
    const double* density, const std::uint8_t* active, double* output,
    unsigned long long* global_cursor, DirectRangeOperator radial_operator, double omega,
    double exchange_coefficient, detail::BoundedDirectBlockDomain block_domain) {
  if (radial_operator == DirectRangeOperator::Full) return;
  // Admission follows blockDim.x, preserving every candidate in a queue page.
  // Unmeasured short-range and custom launch shapes retain their original width.
  if (radial_operator == DirectRangeOperator::Long && block.x == kBoundedDirectThreads &&
      block.y == 1U && block.z == 1U)
    block.x = kBoundedDirectForceThreads;
  // This consumer publishes only range-separated K derivatives. Select its
  // raw-K linear bound and same-spin force-product bounds; the mixed J/K
  // defaults would retain distant Coulomb-only shell quartets unnecessarily.
  if (radial_operator == DirectRangeOperator::Long && batch.direct_maximum_shell_angular <= 2U) {
    // CUDA backs the largest reachable device-call frame, even when high-order
    // branches never run. A through-d basis proves total order <= 8, allowing
    // this one-pass queue to omit unreachable f-order callees. Retain exact
    // omega, generated-shell selection, screening, and every admitted subtile.
    // Unknown/f bases keep the complete dispatcher below; no context-wide
    // stack limit is lowered while another owner may still require it.
    const auto launch = [&]<bool Unrestricted>() {
      bounded_direct_shell_quartet_kernel<Unrestricted, DirectScreeningPurpose::Force, true, -1,
                                          static_cast<int>(DirectRangeOperator::Long), false, false,
                                          false, 8><<<grid, block, shared_bytes, stream>>>(
          batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
          shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
          bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
          nullptr, 0.0, exchange_coefficient, radial_operator, omega, 0.0, false, true,
          block_domain);
    };
    if (unrestricted)
      launch.template operator()<true>();
    else
      launch.template operator()<false>();
    return;
  }
  if (unrestricted) {
    bounded_direct_shell_quartet_kernel<true, DirectScreeningPurpose::Force, true>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
            bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
            nullptr, 0.0, exchange_coefficient, radial_operator, omega, 0.0, false, true,
            block_domain);
  } else {
    bounded_direct_shell_quartet_kernel<false, DirectScreeningPurpose::Force, true>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
            bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
            nullptr, 0.0, exchange_coefficient, radial_operator, omega, 0.0, false, true,
            block_domain);
  }
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK
void launch_bounded_direct_range_exchange_fock_kernel(
    bool unrestricted, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* shell_pair_order,
    const double* shell_pair_block_bounds, const double* system_density_bounds,
    const std::uint32_t* bounded_generated_overflow, const double* schwarz_bounds,
    const double* density, const std::uint8_t* active, double* output,
    unsigned long long* global_cursor, DirectRangeOperator radial_operator, double omega) {
  if (radial_operator == DirectRangeOperator::Full) return;
  if (unrestricted) {
    bounded_direct_shell_quartet_kernel<true, DirectScreeningPurpose::Fock, false>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
            bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
            nullptr, 0.0, -1.0, radial_operator, omega, 0.0, false, true);
  } else {
    bounded_direct_shell_quartet_kernel<false, DirectScreeningPurpose::Fock, false>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
            bounded_generated_overflow, schwarz_bounds, density, active, output, global_cursor,
            nullptr, 0.0, -0.5, radial_operator, omega, 0.0, false, true);
  }
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE
void launch_bounded_direct_rsh_force_kernel(
    bool unrestricted, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* shell_pair_order,
    const double* shell_pair_block_bounds, const double* system_density_bounds,
    const std::uint32_t* bounded_generated_overflow, const double* schwarz_bounds,
    const double* density, const std::uint8_t* active, double* source_forces,
    unsigned long long* global_cursor, double omega, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient) {
  if (unrestricted) {
    bounded_direct_shell_quartet_kernel<true, DirectScreeningPurpose::Force, true, -1,
                                        static_cast<int>(DirectRangeOperator::RshSources)>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
            bounded_generated_overflow, schwarz_bounds, density, active, source_forces,
            global_cursor, nullptr, coulomb_coefficient, short_exchange_coefficient,
            DirectRangeOperator::RshSources, omega, long_exchange_coefficient, false, false);
  } else {
    bounded_direct_shell_quartet_kernel<false, DirectScreeningPurpose::Force, true, -1,
                                        static_cast<int>(DirectRangeOperator::RshSources)>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr, 0U,
            bounded_generated_overflow, schwarz_bounds, density, active, source_forces,
            global_cursor, nullptr, coulomb_coefficient, short_exchange_coefficient,
            DirectRangeOperator::RshSources, omega, long_exchange_coefficient, false, false);
  }
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE
void launch_bounded_direct_shell_quartet_kernel(
    bool unrestricted, DirectScreeningPurpose purpose, dim3 grid, dim3 block,
    std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch, double screening_tolerance,
    const double* shell_pair_bounds, const ShellPairDensityBounds* shell_pair_density_bounds,
    const std::uint32_t* shell_pair_order, const double* shell_pair_block_bounds,
    const double* system_density_bounds, const std::uint64_t* enabled_mask_pointer,
    std::uint64_t enabled_mask, const std::uint32_t* bounded_generated_overflow,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* global_cursor, DeviceShellClassProfileEntry* profile) {
  launch_bounded_direct_shell_quartet_kernel_scaled(
      unrestricted, purpose, grid, block, shared_bytes, stream, batch, screening_tolerance,
      shell_pair_bounds, shell_pair_density_bounds, shell_pair_order, shell_pair_block_bounds,
      system_density_bounds, enabled_mask_pointer, enabled_mask, bounded_generated_overflow,
      schwarz_bounds, density, active, output, global_cursor, profile, 1.0,
      unrestricted ? -1.0 : -0.5);
}
#endif

#if GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK
void launch_bounded_direct_fock_shell_quartet_kernel(
    bool unrestricted, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* shell_pair_order,
    const double* shell_pair_block_bounds, const double* system_density_bounds,
    const std::uint64_t* enabled_mask_pointer, std::uint64_t enabled_mask,
    const std::uint32_t* bounded_generated_overflow, const double* schwarz_bounds,
    const double* density, const std::uint8_t* active, double* fock,
    unsigned long long* global_cursor) {
  if (unrestricted) {
    bounded_direct_shell_quartet_kernel<true, DirectScreeningPurpose::Fock, false>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, enabled_mask_pointer,
            enabled_mask, bounded_generated_overflow, schwarz_bounds, density, active, fock,
            global_cursor, nullptr, 1.0, unrestricted ? -1.0 : -0.5, DirectRangeOperator::Full, 0.0,
            0.0, false, false);
  } else {
    bounded_direct_shell_quartet_kernel<false, DirectScreeningPurpose::Fock, false>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, enabled_mask_pointer,
            enabled_mask, bounded_generated_overflow, schwarz_bounds, density, active, fock,
            global_cursor, nullptr, 1.0, unrestricted ? -1.0 : -0.5, DirectRangeOperator::Full, 0.0,
            0.0, false, false);
  }
}

void launch_bounded_direct_fock_source_shell_quartet_kernel(
    bool unrestricted, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, const std::uint32_t* shell_pair_order,
    const double* shell_pair_block_bounds, const double* system_density_bounds,
    std::uint64_t covered_shell_class_mask, const std::uint32_t* bounded_generated_overflow,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* output,
    unsigned long long* global_cursor, bool coulomb_only, bool exchange_only) {
  if (unrestricted) {
    bounded_direct_shell_quartet_kernel<true, DirectScreeningPurpose::Fock, false>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr,
            covered_shell_class_mask, bounded_generated_overflow, schwarz_bounds, density, active,
            output, global_cursor, nullptr, 1.0, -1.0, DirectRangeOperator::Full, 0.0, 0.0,
            coulomb_only, exchange_only);
  } else {
    bounded_direct_shell_quartet_kernel<false, DirectScreeningPurpose::Fock, false>
        <<<grid, block, shared_bytes, stream>>>(
            batch, screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
            shell_pair_order, shell_pair_block_bounds, system_density_bounds, nullptr,
            covered_shell_class_mask, bounded_generated_overflow, schwarz_bounds, density, active,
            output, global_cursor, nullptr, 1.0, -0.5, DirectRangeOperator::Full, 0.0, 0.0,
            coulomb_only, exchange_only);
  }
}
#endif

}  // namespace generativeqc::scf::cuda_execution
