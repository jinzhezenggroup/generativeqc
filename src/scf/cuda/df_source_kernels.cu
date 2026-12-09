#include <cuda_runtime.h>

#include <type_traits>

// Partition value and derivative DF source kernels into disjoint whole-program
// TUs on NVIDIA builds while keeping single-TU compilation as the default when
// neither macro is defined (e.g. Apple/CuMetal or standalone probes).
#if !defined(GENERATIVEQC_DF_SOURCE_PART_VALUE) && !defined(GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE)
#define GENERATIVEQC_DF_SOURCE_PART_VALUE 1
#define GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE 1
#endif
#ifndef GENERATIVEQC_DF_SOURCE_PART_VALUE
#define GENERATIVEQC_DF_SOURCE_PART_VALUE 0
#endif
#ifndef GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE
#define GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE 0
#endif

#include "generated_df_derivative_policy.cuh"
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
#include "generated_df_policy.cuh"
#endif
#include "molecule/basis.hpp"
#include "runtime/cuda_gaussian_products.cuh"
#include "scf/cuda/df_source_kernels.hpp"
#include "scf/cuda/rhf_policy.hpp"

namespace generativeqc::scf::cuda_execution {

#if GENERATIVEQC_DF_SOURCE_PART_VALUE
unsigned resolve_cuda_df_source_value_mapping(unsigned requested, bool transformed) noexcept {
  return generated_df_policy::ValueSourceSchedule::resolve(requested, transformed);
}
#endif

namespace df_source_kernels_partition {

void launch_build_cuda_df_integrals_derivative(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch,
    std::size_t orbital_count, std::size_t auxiliary_count, std::size_t dummy_index,
    std::size_t metric_elements, std::size_t three_center_elements, std::size_t system_base,
    std::size_t launch_batch_size, std::int64_t derivative_coordinate, double* metric,
    double* three_center);

void launch_build_cuda_df_metric_source_derivative(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch,
    std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t auxiliary_row_begin, std::size_t auxiliary_row_count,
    std::int64_t derivative_coordinate, const DfPublicAoExpansion* auxiliary_to_cartesian,
    double* output, unsigned mapping);

void launch_build_cuda_df_transformed_tile_derivative(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch,
    std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_nbf, std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t pair_begin, std::size_t pair_count, std::size_t auxiliary_begin,
    std::size_t auxiliary_count, std::int64_t derivative_coordinate,
    const DfPublicAoExpansion* orbital_to_cartesian,
    const DfPublicAoExpansion* auxiliary_to_cartesian, const double* inverse_square_root,
    bool apply_metric_transform, double* output, unsigned mapping);

}  // namespace df_source_kernels_partition

/** Generated-policy basis traversal and bounded public-layout contractions, extracted from direct
 * HF without introducing a second scientific implementation. */
namespace {
constexpr std::size_t kMaximumAoExpansionTerms = molecule::kMaximumAoExpansionTerms;

/** Borrow the packed integral metadata through the common normalized-basis ABI. */
__device__ runtime::cuda_gaussian_products::BasisView df_basis_view(const DeviceBatch& batch) {
  return {
      static_cast<std::size_t>(batch.nbf), batch.shell_atoms,         batch.ao_shells,
      batch.shell_primitive_offsets,       batch.ao_term_counts,      batch.ao_term_angular,
      batch.ao_term_coefficients,          batch.primitive_exponents, batch.primitive_coefficients};
}

/** Values and coordinate responses instantiate the same generic basis traversal.
 * Metric uses two real factors; three-center uses three. Mathematical center
 * channels are projected onto physical atoms only after primitive contraction.
 * The packed dummy remains an ABI detail and never enters a scientific policy.
 * Let the compiler inline this metadata adapter. Forcing a device call spills
 * the surrounding transformed-tile state across each Cartesian component;
 * scalar mathematical evaluators retain their own independent call boundaries.
 */
template <bool Derivative, bool Metric, unsigned Math = 0, bool Compensated = false>
__device__ auto contracted_df(const DeviceBatch& batch, std::int32_t system, std::int32_t first,
                              std::int32_t second, std::int32_t auxiliary, std::int32_t dummy,
                              std::int64_t coordinate, unsigned lane = 0U, unsigned lanes = 1U) {
  (void)dummy;
  namespace products = runtime::cuda_gaussian_products;
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
  using ValuePolicy = std::conditional_t<Compensated, generated_df_policy::CompensatedValue<Math>,
                                         generated_df_policy::ValueMath<Math>>;
#endif
  constexpr unsigned rank = Metric ? 2 : 3;
  const auto basis = df_basis_view(batch);
  const std::int64_t base = static_cast<std::int64_t>(system) * batch.nbf;
  products::Factor factors[rank]{{basis, base + first}, {basis, base + auxiliary}};
  if constexpr (!Metric) {
    factors[1] = {basis, base + second};
    factors[2] = {basis, base + auxiliary};
    // Bounded negligible-overlap shell-pair bra screening: account for orbital
    // and auxiliary primitive coefficients, exponents, and angular/derivative
    // prefactors so only pairs whose complete bounded contribution is
    // < exp(-58) (~6.5e-26) are skipped. Same-atom pairs always survive.
    const auto s0 = basis.ao_shells[base + first];
    const auto s1 = basis.ao_shells[base + second];
    const auto s2 = basis.ao_shells[base + auxiliary];
    const auto a0 = basis.shell_atoms[s0];
    const auto a1 = basis.shell_atoms[s1];
    const auto p0_begin = basis.primitive_offsets[s0], p0_end = basis.primitive_offsets[s0 + 1];
    const auto p1_begin = basis.primitive_offsets[s1], p1_end = basis.primitive_offsets[s1 + 1];
    const auto p2_begin = basis.primitive_offsets[s2], p2_end = basis.primitive_offsets[s2 + 1];
    if (a0 != a1 && p0_begin < p0_end && p1_begin < p1_end && p2_begin < p2_end) {
      const double dx = batch.positions[3 * a0 + 0] - batch.positions[3 * a1 + 0];
      const double dy = batch.positions[3 * a0 + 1] - batch.positions[3 * a1 + 1];
      const double dz = batch.positions[3 * a0 + 2] - batch.positions[3 * a1 + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      double e0_min = basis.exponents[p0_begin], e0_max = e0_min,
             c0_max = fabs(basis.coefficients[p0_begin]);
      for (auto idx = p0_begin + 1; idx < p0_end; ++idx) {
        e0_min = fmin(e0_min, basis.exponents[idx]);
        e0_max = fmax(e0_max, basis.exponents[idx]);
        c0_max = fmax(c0_max, fabs(basis.coefficients[idx]));
      }
      double e1_min = basis.exponents[p1_begin], e1_max = e1_min,
             c1_max = fabs(basis.coefficients[p1_begin]);
      for (auto idx = p1_begin + 1; idx < p1_end; ++idx) {
        e1_min = fmin(e1_min, basis.exponents[idx]);
        e1_max = fmax(e1_max, basis.exponents[idx]);
        c1_max = fmax(c1_max, fabs(basis.coefficients[idx]));
      }
      double aux_log = 0.0;
      bool aux_ok = true;
      for (auto idx = p2_begin; idx < p2_end; ++idx) {
        const double ea = basis.exponents[idx];
        const double ca = fabs(basis.coefficients[idx]);
        if (!(ea > 0.0)) {
          aux_ok = false;
          break;
        }
        if (ca > 0.0) {
          double ls = log(ca) - log(ea);
          if (2.0 * ea < 1.0) ls -= 2.0 * log(2.0 * ea);
          if (ls > aux_log) aux_log = ls;
        }
      }
      const double sum_min = e0_min + e1_min;
      if (aux_ok && e0_min > 0.0 && e1_min > 0.0 && c0_max > 0.0 && c1_max > 0.0) {
        const double r = sqrt(r2);
        const double deriv_scale =
            Derivative ? fmax(1.0, 2.0 * fmax(e0_max, e1_max) * (1.0 + r)) : 1.0;
        const double log_bound = log(35.0) + log(c0_max) + log(c1_max) - 1.5 * log(sum_min) +
                                 6.0 * log(1.0 + r) + log(deriv_scale) + aux_log;
        if (isfinite(log_bound) && (e0_min * e1_min / sum_min) * r2 - fmax(0.0, log_bound) > 58.0) {
          if constexpr (Derivative) {
            return 0.0;
          } else {
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
            return typename ValuePolicy::Accumulator(0.0);
#else
            return 0.0;
#endif
          }
        }
      }
    }
  }
  if (batch.df_range_omega > 0.0) {
    if constexpr (Derivative) {
#if GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE
      const auto result =
          products::contract<generated_df_policy::LongRangeDerivative, kMaximumAoExpansionTerms>(
              factors, batch.positions, lane, lanes, {batch.df_range_omega});
      return products::coordinate(factors, result, coordinate);
#else
      return 0.0;
#endif
    } else {
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
      const auto value =
          products::contract<generated_df_policy::LongRangeValue, kMaximumAoExpansionTerms>(
              factors, batch.positions, lane, lanes, {batch.df_range_omega});
      return typename ValuePolicy::Accumulator(value);
#else
      return 0.0;
#endif
    }
  }
  if constexpr (Derivative) {
#if GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE
    bool affected = false;
    for (unsigned slot = 0; slot < rank; ++slot)
      affected = affected || basis.shell_atoms[basis.ao_shells[factors[slot].ao]] == coordinate / 3;
    if (!affected) return 0.0;
    const auto result =
        products::contract<generated_df_policy::AuxiliaryHighDerivative, kMaximumAoExpansionTerms>(
            factors, batch.positions, lane, lanes);
    return products::coordinate(factors, result, coordinate);
#else
    return 0.0;
#endif
  } else {
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
    return products::contract<ValuePolicy, kMaximumAoExpansionTerms>(factors, batch.positions, lane,
                                                                     lanes);
#else
    return 0.0;
#endif
  }
}

/** Evaluate raw Cartesian M[P,Q] and A[mu,nu,P], without pair compression. */
template <bool Derivative, unsigned Math = 0, unsigned Lanes = 1, bool ClassFiltered = false>
__global__ void build_cuda_df_integrals_kernel(
    DeviceBatch batch, std::size_t orbital_count, std::size_t auxiliary_count,
    std::size_t dummy_index, std::size_t metric_elements, std::size_t three_center_elements,
    std::size_t system_base, std::size_t launch_batch_size, std::int64_t derivative_coordinate,
    double* metric, double* three_center) {
  const unsigned lane = threadIdx.x % Lanes;
  const std::size_t element =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / Lanes;
  const std::size_t per_system = metric_elements + three_center_elements;
  const std::size_t total = launch_batch_size * per_system;
  if (element >= total) return;
  const std::size_t local_system = element / per_system;
  const std::size_t system = system_base + local_system;
  const std::size_t system_local = element % per_system;
  const std::int64_t system_derivative_coordinate =
      derivative_coordinate < 0 ? derivative_coordinate
                                : derivative_coordinate + batch.atom_offsets[system] * 3;

  if (system_local < metric_elements) {
    if constexpr (ClassFiltered && Lanes != 1) return;
    const std::size_t first_aux = system_local / auxiliary_count;
    const std::size_t second_aux = system_local % auxiliary_count;
    auto value = contracted_df<Derivative, true>(
        batch, static_cast<std::int32_t>(system),
        static_cast<std::int32_t>(orbital_count + first_aux),
        static_cast<std::int32_t>(dummy_index),
        static_cast<std::int32_t>(orbital_count + second_aux),
        static_cast<std::int32_t>(dummy_index), system_derivative_coordinate, lane, Lanes);
    const unsigned mask = __activemask();
    for (unsigned d = Lanes / 2; d; d /= 2) value += __shfl_down_sync(mask, value, d, Lanes);
    if (lane == 0) metric[local_system * metric_elements + system_local] = value;
    return;
  }

  const std::size_t local = system_local - metric_elements;
  const std::size_t orbital_pair = local / auxiliary_count;
  const std::size_t auxiliary = local % auxiliary_count;
  const std::size_t first_orbital = orbital_pair / orbital_count;
  const std::size_t second_orbital = orbital_pair % orbital_count;
  if constexpr (ClassFiltered) {
    // The manifest covers total angular degree <=2. Keep the exact scalar
    // schedule for all other classes and for M; a bounded second grid visits
    // only their metadata, never their primitive recurrence. No task queue or
    // unqualified high-angular cooperative schedule is introduced.
    const auto base = system * batch.nbf;
    const auto degree = batch.shell_angular[batch.ao_shells[base + first_orbital]] +
                        batch.shell_angular[batch.ao_shells[base + second_orbital]] +
                        batch.shell_angular[batch.ao_shells[base + orbital_count + auxiliary]];
    if ((Lanes == 1) == (degree <= 2)) return;
  }
  auto value = contracted_df<Derivative, false, Math>(
      batch, static_cast<std::int32_t>(system), static_cast<std::int32_t>(first_orbital),
      static_cast<std::int32_t>(second_orbital),
      static_cast<std::int32_t>(orbital_count + auxiliary), static_cast<std::int32_t>(dummy_index),
      system_derivative_coordinate, lane, Lanes);
  const unsigned mask = __activemask();
  for (unsigned d = Lanes / 2; d; d /= 2) value += __shfl_down_sync(mask, value, d, Lanes);
  if (lane == 0) three_center[local_system * three_center_elements + local] = value;
}

/**
 * Generate one public-basis three-center tile without materializing the raw
 * Cartesian tensor.  The source recurrence is evaluated directly for each
 * requested AO/auxiliary element and contracted with the already prepared
 * metric inverse square root.  This intentionally trades redundant arithmetic
 * for a strict O(pair_tile*aux_tile) device footprint in budgeted plans.
 */
template <bool Derivative, unsigned Math = 0, bool Compensated = false>
__global__ void build_cuda_df_transformed_tile_kernel(
    DeviceBatch batch, std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_nbf, std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t pair_begin, std::size_t pair_count, std::size_t auxiliary_begin,
    std::size_t auxiliary_count, std::int64_t derivative_coordinate,
    const DfPublicAoExpansion* orbital_to_cartesian,
    const DfPublicAoExpansion* auxiliary_to_cartesian, const double* inverse_square_root,
    bool apply_metric_transform, double* output, unsigned mapping = 0U,
    double* low_output = nullptr, bool packed_pairs = false) {
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
  using Value = std::conditional_t<Compensated, generated_df::fp64_expansion::Wide, double>;
#else
  using Value = double;
#endif
  const unsigned lanes = !Derivative && mapping == 2U ? 32U : 1U;
  const unsigned lane = threadIdx.x % lanes;
  const std::size_t element =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / lanes;
  const std::size_t tile_elements = pair_count * auxiliary_count;
  if (element >= tile_elements) return;
  const bool components_contiguous = !Derivative && mapping == 1U;
  const std::size_t pair =
      pair_begin + (components_contiguous ? element % pair_count : element / auxiliary_count);
  const std::size_t auxiliary =
      auxiliary_begin + (components_contiguous ? element / pair_count : element % auxiliary_count);
  std::size_t public_first = pair / public_nbf;
  std::size_t public_second = pair % public_nbf;
  if (packed_pairs) {
    // This is a value-layout index, independent of Direct shell/task queues.
    // Correct the floating inverse at row boundaries before using the index.
    public_first = static_cast<std::size_t>(0.5 * (sqrt(8.0 * double(pair) + 1.0) - 1.0));
    while ((public_first + 1) * (public_first + 2) / 2 <= pair) ++public_first;
    while (public_first * (public_first + 1) / 2 > pair) --public_first;
    public_second = pair - public_first * (public_first + 1) / 2;
  }
  // The source stores transforms for every system contiguously.  A fleet can
  // legitimately mix different shell layouts while keeping the same public
  // AO dimensions, so never reuse system zero's transform for later items.
  const auto& first_expansion = orbital_to_cartesian[system * public_nbf + public_first];
  const auto& second_expansion = orbital_to_cartesian[system * public_nbf + public_second];
  const auto* system_auxiliary_to_cartesian = auxiliary_to_cartesian + system * public_naux;
  Value value = 0.0;
  // Bounded negligible-overlap shell-pair bra screening for raw single-auxiliary
  // tiles before iterating over Cartesian expansion terms (transformed tiles
  // apply the exact per-auxiliary-shell bound inside contracted_df).
  bool pair_screened_zero = false;
  if (!apply_metric_transform && first_expansion.count > 0 && second_expansion.count > 0) {
    const auto& aux_expansion = system_auxiliary_to_cartesian[auxiliary];
    if (aux_expansion.count > 0) {
      const std::int64_t base = static_cast<std::int64_t>(system) * batch.nbf;
      const auto s0 = batch.ao_shells[base + first_expansion.cartesian[0]];
      const auto s1 = batch.ao_shells[base + second_expansion.cartesian[0]];
      const auto s2 = batch.ao_shells[base + cartesian_orbital_count + aux_expansion.cartesian[0]];
      const auto a0 = batch.shell_atoms[s0];
      const auto a1 = batch.shell_atoms[s1];
      const auto p0_begin = batch.shell_primitive_offsets[s0];
      const auto p0_end = batch.shell_primitive_offsets[s0 + 1];
      const auto p1_begin = batch.shell_primitive_offsets[s1];
      const auto p1_end = batch.shell_primitive_offsets[s1 + 1];
      const auto p2_begin = batch.shell_primitive_offsets[s2];
      const auto p2_end = batch.shell_primitive_offsets[s2 + 1];
      if (a0 != a1 && p0_begin < p0_end && p1_begin < p1_end && p2_begin < p2_end) {
        const double dx = batch.positions[3 * a0 + 0] - batch.positions[3 * a1 + 0];
        const double dy = batch.positions[3 * a0 + 1] - batch.positions[3 * a1 + 1];
        const double dz = batch.positions[3 * a0 + 2] - batch.positions[3 * a1 + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        double e0_min = batch.primitive_exponents[p0_begin], e0_max = e0_min,
               c0_max = fabs(batch.primitive_coefficients[p0_begin]);
        for (auto idx = p0_begin + 1; idx < p0_end; ++idx) {
          e0_min = fmin(e0_min, batch.primitive_exponents[idx]);
          e0_max = fmax(e0_max, batch.primitive_exponents[idx]);
          c0_max = fmax(c0_max, fabs(batch.primitive_coefficients[idx]));
        }
        double e1_min = batch.primitive_exponents[p1_begin], e1_max = e1_min,
               c1_max = fabs(batch.primitive_coefficients[p1_begin]);
        for (auto idx = p1_begin + 1; idx < p1_end; ++idx) {
          e1_min = fmin(e1_min, batch.primitive_exponents[idx]);
          e1_max = fmax(e1_max, batch.primitive_exponents[idx]);
          c1_max = fmax(c1_max, fabs(batch.primitive_coefficients[idx]));
        }
        double aux_log = 0.0;
        bool aux_ok = true;
        for (auto idx = p2_begin; idx < p2_end; ++idx) {
          const double ea = batch.primitive_exponents[idx];
          const double ca = fabs(batch.primitive_coefficients[idx]);
          if (!(ea > 0.0)) {
            aux_ok = false;
            break;
          }
          if (ca > 0.0) {
            double ls = log(ca) - log(ea);
            if (2.0 * ea < 1.0) ls -= 2.0 * log(2.0 * ea);
            if (ls > aux_log) aux_log = ls;
          }
        }
        const double sum_min = e0_min + e1_min;
        if (aux_ok && e0_min > 0.0 && e1_min > 0.0 && c0_max > 0.0 && c1_max > 0.0) {
          const double r = sqrt(r2);
          const double deriv_scale =
              Derivative ? fmax(1.0, 2.0 * fmax(e0_max, e1_max) * (1.0 + r)) : 1.0;
          const double log_bound = log(35.0) + log(c0_max) + log(c1_max) - 1.5 * log(sum_min) +
                                   6.0 * log(1.0 + r) + log(deriv_scale) + aux_log;
          pair_screened_zero =
              isfinite(log_bound) && (e0_min * e1_min / sum_min) * r2 - fmax(0.0, log_bound) > 58.0;
        }
      }
    }
  }
  const std::size_t source_begin = apply_metric_transform ? 0U : auxiliary;
  const std::size_t source_end = pair_screened_zero
                                     ? source_begin
                                     : (apply_metric_transform ? public_naux : source_begin + 1U);
  // A transformed output reduces over both source auxiliaries and primitive
  // products. The generated schedule splits those independent extents so short
  // contractions do not leave most of the warp idle. Raw tiles have only one
  // source term and keep their full primitive-product partition. Every lane
  // still reaches the final output reduction, including ragged source tails.
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
  constexpr unsigned source_primitive_lanes =
      generated_df_policy::ValueSourceSchedule::primitive_lanes;
#else
  constexpr unsigned source_primitive_lanes = 1U;
#endif
  static_assert(source_primitive_lanes && source_primitive_lanes <= 32U &&
                !(source_primitive_lanes & (source_primitive_lanes - 1U)));
  const unsigned primitive_lanes =
      lanes == 32U && apply_metric_transform ? source_primitive_lanes : lanes;
  const unsigned source_lanes = lanes / primitive_lanes;
  for (std::size_t source = source_begin + lane / primitive_lanes; source < source_end;
       source += source_lanes) {
    Value transformed_raw = 0.0;
    const auto& auxiliary_expansion = system_auxiliary_to_cartesian[source];
    for (unsigned i = 0; i < first_expansion.count; ++i) {
      const auto first = first_expansion.cartesian[i];
      const double first_coefficient = first_expansion.coefficients[i];
      for (unsigned j = 0; j < second_expansion.count; ++j) {
        const auto second = second_expansion.cartesian[j];
        const double second_coefficient = second_expansion.coefficients[j];
        for (unsigned k = 0; k < auxiliary_expansion.count; ++k) {
          const auto cartesian_auxiliary = auxiliary_expansion.cartesian[k];
          const double auxiliary_coefficient = auxiliary_expansion.coefficients[k];
          const auto raw = contracted_df<Derivative, false, Math, Compensated>(
              batch, static_cast<std::int32_t>(system), static_cast<std::int32_t>(first),
              static_cast<std::int32_t>(second),
              static_cast<std::int32_t>(cartesian_orbital_count + cartesian_auxiliary),
              static_cast<std::int32_t>(dummy_index), derivative_coordinate, lane % primitive_lanes,
              primitive_lanes);
          transformed_raw +=
              Value(first_coefficient) * second_coefficient * auxiliary_coefficient * raw;
        }
      }
    }
    value += apply_metric_transform
                 ? transformed_raw * inverse_square_root[auxiliary * public_naux + source]
                 : transformed_raw;
  }
  if constexpr (!Compensated) {
    if (lanes == 32U) {
      // Each warp owns a complete output, including ragged tails; no lane can
      // exit independently before this full-mask deterministic reduction.
      for (unsigned offset = 16U; offset != 0U; offset /= 2U) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
      }
    }
    if (lane == 0U)
      output[(pair - pair_begin) * auxiliary_count + (auxiliary - auxiliary_begin)] = value;
  } else {
#if GENERATIVEQC_DF_SOURCE_PART_VALUE
    // One lane per raw output. Preserve both components until the first MO
    // contraction; no second primitive traversal or resident raw tensor.
    output[element] = value.hi;
    low_output[element] = value.lo;
#endif
  }
}

/** Generate one public-basis auxiliary metric (or its derivative).
 * A complete value panel owns both orientations of the symmetric Coulomb
 * metric. Evaluate its lower triangle once and publish the identical value to
 * both entries. Partial panels and coordinate derivatives retain their original
 * independent ownership; they may not write outside the caller's row interval.
 */
template <bool Derivative>
__global__ void build_cuda_df_metric_source_kernel(
    DeviceBatch batch, std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t auxiliary_row_begin, std::size_t auxiliary_row_count,
    std::int64_t derivative_coordinate, const DfPublicAoExpansion* auxiliary_to_cartesian,
    double* output, unsigned mapping = 0U) {
  const unsigned lanes = !Derivative && mapping == 2U ? 32U : 1U;
  const unsigned lane = threadIdx.x % lanes;
  const std::size_t element =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / lanes;
  const std::size_t total = auxiliary_row_count * public_naux;
  if (element >= total) return;
  const bool components_contiguous = !Derivative && mapping == 1U;
  const std::size_t first =
      auxiliary_row_begin +
      (components_contiguous ? element % auxiliary_row_count : element / public_naux);
  const std::size_t second =
      components_contiguous ? element / auxiliary_row_count : element % public_naux;
  const bool symmetric_full =
      !Derivative && auxiliary_row_begin == 0 && auxiliary_row_count == public_naux;
  // Primitive-cooperative mappings assign a whole warp to one public pair, so
  // every lane takes the same branch before the complete-warp reduction below.
  if (symmetric_full && first < second) return;
  const auto& first_expansion = auxiliary_to_cartesian[system * public_naux + first];
  const auto& second_expansion = auxiliary_to_cartesian[system * public_naux + second];
  double value = 0.0;
  for (unsigned i = 0; i < first_expansion.count; ++i) {
    const auto cartesian_first = first_expansion.cartesian[i];
    const double first_coefficient = first_expansion.coefficients[i];
    for (unsigned j = 0; j < second_expansion.count; ++j) {
      const auto cartesian_second = second_expansion.cartesian[j];
      const double second_coefficient = second_expansion.coefficients[j];
      const double raw = contracted_df<Derivative, true>(
          batch, static_cast<std::int32_t>(system),
          static_cast<std::int32_t>(cartesian_orbital_count + cartesian_first),
          static_cast<std::int32_t>(dummy_index),
          static_cast<std::int32_t>(cartesian_orbital_count + cartesian_second),
          static_cast<std::int32_t>(dummy_index), derivative_coordinate, lane, lanes);
      value += first_coefficient * second_coefficient * raw;
    }
  }
  if (lanes == 32U) {
    for (unsigned offset = 16U; offset != 0U; offset /= 2U) {
      value += __shfl_down_sync(0xffffffffU, value, offset);
    }
  }
  if (lane == 0U) {
    output[(first - auxiliary_row_begin) * public_naux + second] = value;
    if (symmetric_full && first != second) output[second * public_naux + first] = value;
  }
}

}  // namespace

#if GENERATIVEQC_DF_SOURCE_PART_VALUE
void launch_build_cuda_df_integrals_kernel(
    bool derivative, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, std::size_t orbital_count, std::size_t auxiliary_count,
    std::size_t dummy_index, std::size_t metric_elements, std::size_t three_center_elements,
    std::size_t system_base, std::size_t launch_batch_size, std::int64_t derivative_coordinate,
    double* metric, double* three_center, unsigned math, unsigned lanes) {
  if (derivative) {
    df_source_kernels_partition::launch_build_cuda_df_integrals_derivative(
        grid, block, shared_bytes, stream, batch, orbital_count, auxiliary_count, dummy_index,
        metric_elements, three_center_elements, system_base, launch_batch_size,
        derivative_coordinate, metric, three_center);
  } else {
    const auto launch = [&]<unsigned Math>() {
      const auto schedule = [&]<unsigned Lanes>() {
        build_cuda_df_integrals_kernel<false, Math, Lanes>
            <<<dim3(grid.x * Lanes), block, shared_bytes, stream>>>(
                batch, orbital_count, auxiliary_count, dummy_index, metric_elements,
                three_center_elements, system_base, launch_batch_size, derivative_coordinate,
                metric, three_center);
      };
      if (lanes == cuda_policy::kDfCandidateRawSchedule) {
        const auto filtered = [&]<unsigned Lanes>() {
          build_cuda_df_integrals_kernel<false, Math, Lanes, true>
              <<<dim3(grid.x * Lanes), block, shared_bytes, stream>>>(
                  batch, orbital_count, auxiliary_count, dummy_index, metric_elements,
                  three_center_elements, system_base, launch_batch_size, derivative_coordinate,
                  metric, three_center);
        };
        constexpr unsigned selected = generated_df_value_candidates::candidate_raw_lanes;
        if constexpr (selected == 1) {
          schedule.template operator()<1>();
        } else {
          filtered.template operator()<selected>();
          filtered.template operator()<1>();
        }
      } else if (lanes == 4)
        schedule.template operator()<4>();
      else if (lanes == 32)
        schedule.template operator()<32>();
      else
        schedule.template operator()<1>();
    };
    if (math == 1)
      launch.template operator()<1>();
    else if (math == 2)
      launch.template operator()<2>();
    else if (math == 3)
      launch.template operator()<3>();
    else
      launch.template operator()<0>();
  }
}

void launch_build_cuda_df_metric_source_kernel(
    bool derivative, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t auxiliary_row_begin, std::size_t auxiliary_row_count,
    std::int64_t derivative_coordinate, const DfPublicAoExpansion* auxiliary_to_cartesian,
    double* output, unsigned mapping) {
  if (derivative) {
    df_source_kernels_partition::launch_build_cuda_df_metric_source_derivative(
        grid, block, shared_bytes, stream, batch, cartesian_orbital_count,
        cartesian_auxiliary_count, public_naux, dummy_index, system, auxiliary_row_begin,
        auxiliary_row_count, derivative_coordinate, auxiliary_to_cartesian, output, mapping);
  } else {
    build_cuda_df_metric_source_kernel<false><<<grid, block, shared_bytes, stream>>>(
        batch, cartesian_orbital_count, cartesian_auxiliary_count, public_naux, dummy_index, system,
        auxiliary_row_begin, auxiliary_row_count, derivative_coordinate, auxiliary_to_cartesian,
        output, mapping);
  }
}

void launch_build_cuda_df_transformed_tile_kernel(
    bool derivative, dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
    DeviceBatch batch, std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_nbf, std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t pair_begin, std::size_t pair_count, std::size_t auxiliary_begin,
    std::size_t auxiliary_count, std::int64_t derivative_coordinate,
    const DfPublicAoExpansion* orbital_to_cartesian,
    const DfPublicAoExpansion* auxiliary_to_cartesian, const double* inverse_square_root,
    bool apply_metric_transform, double* output, unsigned mapping, unsigned math,
    double* low_output, bool packed_pairs) {
  if (low_output) {
    build_cuda_df_transformed_tile_kernel<false, 0, true><<<grid, block, shared_bytes, stream>>>(
        batch, cartesian_orbital_count, cartesian_auxiliary_count, public_nbf, public_naux,
        dummy_index, system, pair_begin, pair_count, auxiliary_begin, auxiliary_count, -1,
        orbital_to_cartesian, auxiliary_to_cartesian, nullptr, false, output, 0, low_output);
  } else if (derivative) {
    df_source_kernels_partition::launch_build_cuda_df_transformed_tile_derivative(
        grid, block, shared_bytes, stream, batch, cartesian_orbital_count,
        cartesian_auxiliary_count, public_nbf, public_naux, dummy_index, system, pair_begin,
        pair_count, auxiliary_begin, auxiliary_count, derivative_coordinate, orbital_to_cartesian,
        auxiliary_to_cartesian, inverse_square_root, apply_metric_transform, output, mapping);
  } else {
    const auto launch = [&]<unsigned Math>() {
      build_cuda_df_transformed_tile_kernel<false, Math><<<grid, block, shared_bytes, stream>>>(
          batch, cartesian_orbital_count, cartesian_auxiliary_count, public_nbf, public_naux,
          dummy_index, system, pair_begin, pair_count, auxiliary_begin, auxiliary_count,
          derivative_coordinate, orbital_to_cartesian, auxiliary_to_cartesian, inverse_square_root,
          apply_metric_transform, output, mapping, nullptr, packed_pairs);
    };
    if (math == 1)
      launch.template operator()<1>();
    else if (math == 2)
      launch.template operator()<2>();
    else if (math == 3)
      launch.template operator()<3>();
    else
      launch.template operator()<0>();
  }
}
#endif

#if GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE
namespace df_source_kernels_partition {

void launch_build_cuda_df_integrals_derivative(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch,
    std::size_t orbital_count, std::size_t auxiliary_count, std::size_t dummy_index,
    std::size_t metric_elements, std::size_t three_center_elements, std::size_t system_base,
    std::size_t launch_batch_size, std::int64_t derivative_coordinate, double* metric,
    double* three_center) {
  build_cuda_df_integrals_kernel<true><<<grid, block, shared_bytes, stream>>>(
      batch, orbital_count, auxiliary_count, dummy_index, metric_elements, three_center_elements,
      system_base, launch_batch_size, derivative_coordinate, metric, three_center);
}

void launch_build_cuda_df_metric_source_derivative(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch,
    std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t auxiliary_row_begin, std::size_t auxiliary_row_count,
    std::int64_t derivative_coordinate, const DfPublicAoExpansion* auxiliary_to_cartesian,
    double* output, unsigned mapping) {
  build_cuda_df_metric_source_kernel<true><<<grid, block, shared_bytes, stream>>>(
      batch, cartesian_orbital_count, cartesian_auxiliary_count, public_naux, dummy_index, system,
      auxiliary_row_begin, auxiliary_row_count, derivative_coordinate, auxiliary_to_cartesian,
      output, mapping);
}

void launch_build_cuda_df_transformed_tile_derivative(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, DeviceBatch batch,
    std::size_t cartesian_orbital_count, std::size_t cartesian_auxiliary_count,
    std::size_t public_nbf, std::size_t public_naux, std::size_t dummy_index, std::size_t system,
    std::size_t pair_begin, std::size_t pair_count, std::size_t auxiliary_begin,
    std::size_t auxiliary_count, std::int64_t derivative_coordinate,
    const DfPublicAoExpansion* orbital_to_cartesian,
    const DfPublicAoExpansion* auxiliary_to_cartesian, const double* inverse_square_root,
    bool apply_metric_transform, double* output, unsigned mapping) {
  build_cuda_df_transformed_tile_kernel<true><<<grid, block, shared_bytes, stream>>>(
      batch, cartesian_orbital_count, cartesian_auxiliary_count, public_nbf, public_naux,
      dummy_index, system, pair_begin, pair_count, auxiliary_begin, auxiliary_count,
      derivative_coordinate, orbital_to_cartesian, auxiliary_to_cartesian, inverse_square_root,
      apply_metric_transform, output, mapping);
}

}  // namespace df_source_kernels_partition
#endif

}  // namespace generativeqc::scf::cuda_execution
