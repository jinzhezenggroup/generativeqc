"""Emit bounded primitive-pair preparation shared by Cartesian Direct consumers.

This schedule reuses the existing Gaussian cache, Hermite recurrence, Coulomb
simplex and J/K scatter owners. It changes their lifetime, never their formulas.
"""

from __future__ import annotations


def emit_direct_pair_materialized_support() -> str:
    """Prepare once per primitive-pair product for admitted adjacent packets.

    Each packet is the exact 256-AO-quartet domain with independent component
    screening. Explicit register slots can coalesce a complete shell quartet
    only when its caller proves common shell admission and precision/source
    routing. A single-slot caller preserves the original packet contract.
    """
    return r"""
#if defined(__CUDACC__)
#include "generated_direct_shell_pair_hermite.cuh"
#include "runtime/compensated_atomic.cuh"
#include "scf/cuda/direct_fock_accumulation.cuh"
#include "scf/cuda/direct_force_work.hpp"
#include "scf/cuda/direct_screening.cuh"
#include "scf/cuda/direct_source_layout.hpp"

namespace generativeqc::scf::cuda_execution {

/** Canonical whole-shell owners use fewer idle lanes in small domains.
 * These compile-time bounds cover every s/p/d/f composition, not just the
 * most frequent shell class. Legacy packet consumers retain 256 lanes. */
__host__ __device__ inline constexpr unsigned canonical_materialized_component_lanes(
    unsigned order) {
  return order <= 5 ? 32 : 256;
}
__host__ __device__ inline constexpr unsigned canonical_materialized_component_slots(
    unsigned order) {
  unsigned maximum = 1;
  for (unsigned shell = 0; shell < 4; ++shell) {
    const unsigned angular = order / 4 + (shell < order % 4);
    maximum *= (angular + 1) * (angular + 2) / 2;
  }
  const unsigned lanes = canonical_materialized_component_lanes(order);
  return (maximum + lanes - 1) / lanes;
}

/** One CTA-owned recurrence, bounded independently of primitive contraction
 * length. No primitive/AO quartet tensor or geometry-dependent global cache. */
template <unsigned AngularOrder, typename Scalar = double>
struct MaterializedDirectPairRecurrence {
  static_assert(AngularOrder <= kMaximumCoulombOrder);
  static constexpr unsigned pair_angular =
      AngularOrder < kMaximumAngularMomentum ? AngularOrder : kMaximumAngularMomentum;
  using Pair = ShellPairHermiteCoefficients<Scalar, pair_angular, pair_angular>;
  Pair bra[3], ket[3];
  CoulombAuxiliary<Scalar, AngularOrder> coulomb;
  PrimitivePairData first, second;
  double coefficients[4];
};
static_assert(sizeof(MaterializedDirectPairRecurrence<12>) <= (48U << 10));

/** Borrow cached p/mu/P and retain the incumbent axis-Gaussian arithmetic.
 * The cache's combined weighted_coefficient is deliberately not divided to
 * recover raw coefficients: zero/underflow would lose the scientific inputs.
 * Individual coefficient factors retain their original multiplication order.
 * A disjoint axis interval lends the same complete Hermite initialization to
 * independent lanes; the default interval preserves serial packet consumers. */
template <class Pair>
__device__ inline void prepare_materialized_direct_pair(
    const PrimitivePairData& cached, unsigned first_angular, unsigned second_angular,
    const Vec3<double>& first, const Vec3<double>& second, Pair (&coefficients)[3],
    unsigned axis_begin = 0U, unsigned axis_end = 3U) {
  for (unsigned axis = axis_begin; axis < axis_end; ++axis) {
    const double a = vec_axis(first, axis), b = vec_axis(second, axis), ab = a - b;
    using Scalar = std::remove_reference_t<decltype(coefficients[axis].at(0, 0, 0))>;
    fill_shell_pair_hermite_geometry<Pair::kIDimension - 1, Pair::kJDimension - 1, Scalar>(
        first_angular, second_angular, vec_axis(cached.product_center, axis), a, b,
        cached.exponent_sum, qexp(-cached.reduced_exponent * ab * ab), coefficients[axis]);
  }
}

/** Fixture-only, one-shell component map. No molecular plan or allocation owner.
 * The map has exactly ComponentSlots*32 entries, including rejected/tail sentinels.
 * Destination slots may retain screened holes; each live slot must be unique.
 * Optional visit/refusal counters belong to qualification, never production. */
struct MaterializedDirectPairValueSink {
  static constexpr std::uint16_t rejected = 0xffffU;
  const std::uint16_t* component_slots{};
  std::size_t map_count{}, component_count{}, value_count{};
  double* values{};
  unsigned* visits{};
  unsigned* refusal{};  // 1: unsupported envelope, 2: malformed component map
};

enum class MaterializedDirectPairSink { Fock, CanonicalValues, ResidentValues };

/** Uniform CTA entry: admission precedes every barrier. Inactive/tail lanes
 * still participate in publication/retirement but never read an invalid AO.
 * All selected components consume one Coulomb recurrence per pair product.
 * J and K reuse each contracted ERI through the existing symmetry scatter. */
template <bool Unrestricted, unsigned AngularOrder, unsigned ComponentSlots = 1,
          unsigned ComponentLanes = detail::kDirectQuartetTileSize, typename Scalar = double,
          MaterializedDirectPairSink Sink = MaterializedDirectPairSink::Fock>
__device__ inline void consume_materialized_direct_pair(
    DeviceBatch batch, const ActiveShellQuartetTile& task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active,
    double* fock, const std::uint64_t* generated_mask,
    MaterializedDirectPairRecurrence<AngularOrder, Scalar>& shared,
    MaterializedDirectPairWork* work = nullptr, bool coulomb_only = false,
    bool exchange_only = false, double* checked_components = nullptr,
    bool hf_exchange = false,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0, double* separate_coulomb = nullptr, double* separate_exchange = nullptr,
    std::uint64_t* canonical_work = nullptr, std::uint64_t* mixed_work = nullptr,
    double* coulomb_correction = nullptr, double* exchange_correction = nullptr,
    MaterializedDirectPairValueSink source = {}, CanonicalDirectSourceSink resident = {}) {
  constexpr bool value_only = Sink == MaterializedDirectPairSink::CanonicalValues;
  constexpr bool resident_only = Sink == MaterializedDirectPairSink::ResidentValues;
  // Single-warp materialized consumers (ComponentLanes == 32) use warp-scoped
  // primitives so sm_120 device-tail graph replay avoids unnecessary CTA barriers.
  const auto sync_lanes = []() {
    if constexpr (ComponentLanes == 32U)
      __syncwarp();
    else
      __syncthreads();
  };
  const auto any_lane = [](bool predicate) -> bool {
    if constexpr (ComponentLanes == 32U)
      return __any_sync(0xffffffffU, predicate) != 0;
    else
      return __syncthreads_or(predicate) != 0;
  };
  static_assert(!value_only || (std::is_same_v<Scalar, double> &&
      AngularOrder >= 3 && AngularOrder <= 5 && ComponentLanes == 32 &&
      ComponentSlots == canonical_materialized_component_slots(AngularOrder)));
  static_assert(!resident_only || (std::is_same_v<Scalar, double> &&
      AngularOrder >= 3 && AngularOrder <= 9));
  constexpr bool mixed = std::is_same_v<Scalar, MixedPrecisionFloat>;
  // Mixed owners already publish one complete recurrence per shell quartet.
  // Disjoint axis writers borrow immutable geometry and retire at the existing
  // barriers; strict and legacy packet scheduling remain unchanged.
  constexpr bool parallel_pair_axes = mixed || (AngularOrder == 3 && ComponentLanes == 32);
  if (task.first_pair >= batch.total_shell_pairs || task.second_pair >= batch.total_shell_pairs)
    return;
  const auto first_pair = task.first_pair, second_pair = task.second_pair;
  const auto system = batch.shell_pair_systems[first_pair];
  if (system < 0 || system >= batch.batch_size || batch.shell_pair_systems[second_pair] != system ||
      (active && !active[system])) return;
  const auto si = batch.shell_pair_first[first_pair], sj = batch.shell_pair_second[first_pair];
  const auto sk = batch.shell_pair_first[second_pair], sl = batch.shell_pair_second[second_pair];
  const auto li = batch.shell_angular[si], lj = batch.shell_angular[sj];
  const auto lk = batch.shell_angular[sk], ll = batch.shell_angular[sl];
  const auto shell_class = direct_quartet_shell_class_device(li, lj, lk, ll);
  if (generated_mask && (*generated_mask & (std::uint64_t{1} << shell_class))) return;
  const std::size_t n = batch.direct_nbf, physical = std::size_t(system) * n * n;
  const std::size_t spin = 2 * physical, ao_begin = std::size_t(system) * n;
  if constexpr (mixed) {
    if ((range != generativeqc::integrals::CoulombRange::Full && separate_coulomb) ||
        (!separate_coulomb && !separate_exchange) ||
        (separate_exchange && Unrestricted) || exchange_only || hf_exchange) {
      if (threadIdx.x == 0 && separate_coulomb)
        atomicAdd(separate_coulomb + physical, static_cast<double>(NAN));
      return;
    }
  }
  const auto first_count = shell_ao_pair_count(batch, first_pair);
  const auto second_count = shell_ao_pair_count(batch, second_pair);
  const auto count = first_pair == second_pair ? first_count * (first_count + 1) / 2
                                               : first_count * second_count;
  if constexpr (value_only) {
    // Refuse uniformly before any component address is read or value published.
    // This is a strict, whole-shell, LR-only fixture envelope, not dispatch policy.
    const bool invalid = blockDim.x != ComponentLanes || task.tile != 0 ||
        li > 2 || lj > 2 || lk > 2 || ll > 2 || li + lj + lk + ll != AngularOrder ||
        range != generativeqc::integrals::CoulombRange::Long || !isfinite(omega) || omega < 0 ||
        !source.component_slots || !source.values || source.component_count != count ||
        source.map_count != ComponentSlots * ComponentLanes || count > source.map_count ||
        source.value_count > 192;
    if (any_lane(invalid)) {
      if (threadIdx.x == 0 && source.refusal) atomicOr(source.refusal, 1U);
      return;
    }
  }
  // Each register slot owns one independently screened packet lane. Callers
  // may coalesce adjacent packets only after admitting the complete shell
  // quartet on the same precision/source route. The dddd stream supplies all
  // six possible packets; the incumbent packet queue supplies one.
  static_assert(ComponentSlots > 0);
  static_assert(ComponentLanes >= 32 && ComponentLanes <= detail::kDirectQuartetTileSize &&
                (ComponentLanes & (ComponentLanes - 1)) == 0);
  std::size_t i[ComponentSlots]{}, j[ComponentSlots]{}, k[ComponentSlots]{}, l[ComponentSlots]{};
  bool admitted[ComponentSlots]{};
  double value[ComponentSlots]{};
  bool any_admitted = false;
  for (unsigned slot = 0; slot < ComponentSlots; ++slot) {
    const std::size_t ordinal = std::size_t(task.tile) * detail::kDirectQuartetTileSize +
                                slot * ComponentLanes + threadIdx.x;
    admitted[slot] = ordinal < count &&
        decode_direct_tile_ao_ordinal(batch, task, ordinal, first_count, second_count,
                                      ao_begin, n, i[slot], j[slot], k[slot], l[slot]) &&
        direct_ao_quartet_survives_schwarz(schwarz_bounds, physical, n,
                                          i[slot], j[slot], k[slot], l[slot],
                                          screening_tolerance);
    if constexpr (mixed) {
      // Coulomb-only zero-density pruning cannot reject exchange-active orbits.
      if (admitted[slot] && !separate_exchange && (!fock || coulomb_only))
        admitted[slot] = direct_coulomb_density_active<Unrestricted>(
            n, physical, spin, density, i[slot], j[slot], k[slot], l[slot]);
    }
    any_admitted |= admitted[slot];
  }
  if constexpr (value_only) {
    bool invalid = false;
    for (unsigned slot = 0; slot < ComponentSlots; ++slot) {
      const auto component = slot * ComponentLanes + threadIdx.x;
      const auto target = source.component_slots[component];
      if (!admitted[slot]) {
        invalid |= target != MaterializedDirectPairValueSink::rejected;
      } else {
        invalid |= target >= source.value_count;
        // Bounded fixture metadata (<=192 entries), validated before publication.
        // Comparing earlier component ordinals detects aliases across lanes/slots.
        for (unsigned previous = 0; previous < component; ++previous)
          invalid |= source.component_slots[previous] == target;
      }
    }
    if (any_lane(invalid)) {
      if (threadIdx.x == 0 && source.refusal) atomicOr(source.refusal, 2U);
      return;
    }
  }
  if (!any_lane(any_admitted)) return;
  const auto first = atom_position<double>(batch, batch.shell_atoms[si], -1);
  const auto second = atom_position<double>(batch, batch.shell_atoms[sj], -1);
  const auto third = atom_position<double>(batch, batch.shell_atoms[sk], -1);
  const auto fourth = atom_position<double>(batch, batch.shell_atoms[sl], -1);
  const auto bra_begin = batch.shell_pair_primitive_offsets[first_pair];
  const auto ket_begin = batch.shell_pair_primitive_offsets[second_pair];
  const auto nb = batch.shell_primitive_offsets[sj + 1] - batch.shell_primitive_offsets[sj];
  const auto nd = batch.shell_primitive_offsets[sl + 1] - batch.shell_primitive_offsets[sl];
  for (auto bra = bra_begin; bra < batch.shell_pair_primitive_offsets[first_pair + 1]; ++bra) {
    // Read immutable cached geometry directly: shared.first is not published
    // until the existing barrier, so other axis owners must not borrow it yet.
    if constexpr (parallel_pair_axes) {
      if (threadIdx.x < 3U)
        prepare_materialized_direct_pair(batch.shell_primitive_pairs[bra], li, lj, first, second,
                                         shared.bra, threadIdx.x, threadIdx.x + 1U);
    }
    if (threadIdx.x == 0) {
      shared.first = batch.shell_primitive_pairs[bra];
      if constexpr (!parallel_pair_axes)
        prepare_materialized_direct_pair(shared.first, li, lj, first, second, shared.bra);
      const auto a = batch.shell_primitive_offsets[si] + (bra - bra_begin) / nb;
      const auto b = batch.shell_primitive_offsets[sj] + (bra - bra_begin) % nb;
      shared.coefficients[0] = batch.primitive_coefficients[a];
      shared.coefficients[1] = batch.primitive_coefficients[b];
      if (work) atomicAdd(&work->bra_preparations, 1ULL);
    }
    sync_lanes();
    for (auto ket = ket_begin; ket < batch.shell_pair_primitive_offsets[second_pair + 1]; ++ket) {
      // All three axes retire with the unchanged Coulomb publication barrier.
      if constexpr (parallel_pair_axes) {
        if (threadIdx.x < 3U)
          prepare_materialized_direct_pair(batch.shell_primitive_pairs[ket], lk, ll, third, fourth,
                                           shared.ket, threadIdx.x, threadIdx.x + 1U);
      }
      if (threadIdx.x == 0) {
        shared.second = batch.shell_primitive_pairs[ket];
        if constexpr (!parallel_pair_axes)
          prepare_materialized_direct_pair(shared.second, lk, ll, third, fourth, shared.ket);
        const auto c = batch.shell_primitive_offsets[sk] + (ket - ket_begin) / nd;
        const auto d = batch.shell_primitive_offsets[sl] + (ket - ket_begin) % nd;
        shared.coefficients[2] = batch.primitive_coefficients[c];
        shared.coefficients[3] = batch.primitive_coefficients[d];
        const auto p = shared.first.exponent_sum, q = shared.second.exponent_sum;
        if constexpr (mixed) {
          // Cached geometry and Gaussian bases remain FP64. Only the shared
          // Hermite/Coulomb recurrence and its component contraction narrow.
          const Vec3<Scalar> bra_center{shared.first.product_center.x,
                                       shared.first.product_center.y,
                                       shared.first.product_center.z};
          const Vec3<Scalar> ket_center{shared.second.product_center.x,
                                       shared.second.product_center.y,
                                       shared.second.product_center.z};
          if (range == generativeqc::integrals::CoulombRange::Full)
            fill_coulomb<AngularOrder>(EvaluationReal<Scalar>{p * q / (p + q)}, bra_center,
                                      ket_center, shared.coulomb);
          else if (!fill_range_coulomb<AngularOrder>(p * q / (p + q), bra_center,
                        ket_center, range, omega, shared.coulomb))
            shared.coulomb.at(0, 0, 0, 0) = scalar<Scalar>(NAN);
        } else {
          if (range == generativeqc::integrals::CoulombRange::Full)
            fill_coulomb<AngularOrder>(p * q / (p + q), shared.first.product_center,
                                      shared.second.product_center, shared.coulomb);
          else if (!fill_range_coulomb<AngularOrder>(p * q / (p + q), shared.first.product_center,
                      shared.second.product_center, range, omega, shared.coulomb, {},
                      resident_only ? resident.full_range_scale : 0.0))
            shared.coulomb.at(0, 0, 0, 0) = NAN;
        }
        if (work) {
          atomicAdd(&work->ket_preparations, 1ULL);
          atomicAdd(&work->coulomb_preparations, 1ULL);
        }
      }
      sync_lanes();
      for (unsigned slot = 0; slot < ComponentSlots; ++slot) {
        if (!admitted[slot]) continue;
        const double coefficient = batch.direct_ao_coefficients[ao_begin + i[slot]] *
            batch.direct_ao_coefficients[ao_begin + j[slot]] *
            batch.direct_ao_coefficients[ao_begin + k[slot]] *
            batch.direct_ao_coefficients[ao_begin + l[slot]];
        const double weight = coefficient * shared.coefficients[0] * shared.coefficients[1] *
                             shared.coefficients[2] * shared.coefficients[3];
        value[slot] += weight * scalar_value(consume_cartesian_coulomb<AngularOrder, Scalar>(
            shared.first.exponent_sum, shared.second.exponent_sum,
            direct_ao_angular(batch, ao_begin + i[slot]), direct_ao_angular(batch, ao_begin + j[slot]),
            direct_ao_angular(batch, ao_begin + k[slot]), direct_ao_angular(batch, ao_begin + l[slot]),
            shared.bra, shared.ket, shared.coulomb));
        if (work) atomicAdd(&work->component_contractions, 1ULL);
      }
      // Retire all readers before the next ket replaces the shared recurrence.
      sync_lanes();
    }
  }
  for (unsigned slot = 0; slot < ComponentSlots; ++slot) {
    if (!admitted[slot]) continue;
    const std::size_t ordinal = std::size_t(task.tile) * detail::kDirectQuartetTileSize +
                                slot * ComponentLanes + threadIdx.x;
    if constexpr (value_only) {
      const auto target = source.component_slots[slot * ComponentLanes + threadIdx.x];
      source.values[target] = value[slot];  // Publish exact zero, too; no density/scatter.
      if (source.visits) atomicAdd(source.visits + target, 1U);
    } else if constexpr (resident_only) {
      resident.store(i[slot], j[slot], k[slot], l[slot], value[slot]);
    } else {
      // Qualification may inspect each final component without affecting the
      // production storage contract, where this borrowed address is null.
      if (checked_components) checked_components[ordinal] = value[slot];
      if (value[slot] != 0.0) {
        // A canonical consumer publishes independent positive J/K sources, not
        // HF's weighted Fock matrix. Both retain the authoritative orbit scatter.
        if (separate_coulomb || separate_exchange) {
          if (separate_coulomb)
            accumulate_direct_fock_integral<Unrestricted>(n, physical, spin, density,
                runtime::CompensatedOutput{separate_coulomb, coulomb_correction},
                i[slot], j[slot], k[slot], l[slot], value[slot], true, false);
          if (separate_exchange)
            accumulate_direct_fock_integral<Unrestricted>(n, physical, spin, density,
                runtime::CompensatedOutput{separate_exchange, exchange_correction},
                i[slot], j[slot], k[slot], l[slot], value[slot], false, true);
        } else {
          // Exported-reference HF owns a correction plane; ordinary and
          // independent J/K callers retain their existing accumulation sinks.
          accumulate_direct_fock_integral<Unrestricted>(n, physical, spin, density,
              runtime::CompensatedOutput{fock, batch.reference_fock_correction},
              i[slot], j[slot], k[slot], l[slot], value[slot], coulomb_only, exchange_only, hf_exchange);
        }
      }
      if (canonical_work) {
        atomicAdd(reinterpret_cast<unsigned long long*>(canonical_work), 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(canonical_work + 1), 1ULL);
      }
      if constexpr (mixed) {
        if (mixed_work) atomicAdd(reinterpret_cast<unsigned long long*>(mixed_work), 1ULL);
      }
    }
    if (work) atomicAdd(&work->published_components, 1ULL);
  }
}
/** Existing Fock consumer: signature, admission, arithmetic and scatter retained. */
template <bool Unrestricted, unsigned AngularOrder, unsigned ComponentSlots = 1,
          unsigned ComponentLanes = detail::kDirectQuartetTileSize, typename Scalar = double>
__device__ inline void contract_materialized_direct_pair_fock(
    DeviceBatch batch, const ActiveShellQuartetTile& task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active,
    double* fock, const std::uint64_t* generated_mask,
    MaterializedDirectPairRecurrence<AngularOrder, Scalar>& shared,
    MaterializedDirectPairWork* work = nullptr, bool coulomb_only = false,
    bool exchange_only = false, double* checked_components = nullptr,
    bool hf_exchange = false,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0, double* separate_coulomb = nullptr, double* separate_exchange = nullptr,
    std::uint64_t* canonical_work = nullptr, std::uint64_t* mixed_work = nullptr,
    double* coulomb_correction = nullptr, double* exchange_correction = nullptr) {
  consume_materialized_direct_pair<Unrestricted, AngularOrder, ComponentSlots, ComponentLanes,
                                  Scalar, MaterializedDirectPairSink::Fock>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, fock, generated_mask,
      shared, work, coulomb_only, exchange_only, checked_components, hf_exchange, range, omega,
      separate_coulomb, separate_exchange, canonical_work, mixed_work,
      coulomb_correction, exchange_correction);
}

/** Candidate LR source publication. No density/Fock argument or runtime sink branch.
 * A later native integration must resolve primitive-cache and inverse-rank ownership.
 * This wrapper admits only the bounded fixture's strict FP64 SPD whole shells. */
template <unsigned AngularOrder>
__device__ inline void produce_materialized_direct_pair_values(
    DeviceBatch batch, const ActiveShellQuartetTile& task, double screening_tolerance,
    const double* schwarz_bounds, const std::uint8_t* active,
    MaterializedDirectPairRecurrence<AngularOrder, double>& shared,
    MaterializedDirectPairValueSink source, double omega,
    MaterializedDirectPairWork* work = nullptr,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Long) {
  static_assert(AngularOrder >= 3 && AngularOrder <= 5);
  static_assert(sizeof(MaterializedDirectPairRecurrence<AngularOrder, double>) <= (16U << 10));
  consume_materialized_direct_pair<false, AngularOrder,
      canonical_materialized_component_slots(AngularOrder), 32, double,
      MaterializedDirectPairSink::CanonicalValues>(
          batch, task, screening_tolerance, schwarz_bounds, nullptr, active, nullptr, nullptr,
          shared, work, false, false, nullptr, false, range, omega,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, source);
}
}  // namespace generativeqc::scf::cuda_execution
#endif
"""
