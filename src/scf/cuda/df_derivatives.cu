#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "generated_df_derivative_policy.cuh"
#include "generated_df_derivative_schedule.cuh"
#include "molecule/basis.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_subgroup.cuh"
#include "scf/cuda/df_derivatives.cuh"
namespace generativeqc::scf {
namespace {
namespace products = runtime::cuda_gaussian_products;
constexpr std::size_t terms = molecule::kMaximumAoExpansionTerms;
template <std::size_t Terms>
using PolicyFor = std::conditional_t<Terms == molecule::kMaximumAuxiliaryAoExpansionTerms,
                                     generated_df_policy::AuxiliaryHighDerivative,
                                     generated_df_policy::Derivative>;
using Schedule = generated_df_policy::WeightedSchedule;
constexpr unsigned threads = Schedule::block_threads;
constexpr unsigned lanes = Schedule::lanes_per_element;
constexpr unsigned elements_per_block = threads / lanes;
static_assert(threads % 32 == 0 && threads % lanes == 0);

/** Contract independent primitive partitions before the shared gradient sink. */
template <std::size_t Terms, unsigned Lanes, unsigned Rank>
__device__ typename PolicyFor<Terms>::Accumulator cooperative_contract(
    const products::Factor (&factors)[Rank], const double* positions, unsigned lane, double omega) {
  // Capture before traversal: different contraction lengths diverge within a
  // warp, but every live subgroup must rendezvous with the same original mask.
  const auto mask = __activemask();
  if (omega > 0.0) {
    const auto ranged = products::contract<generated_df_policy::LongRangeDerivative, Terms>(
        factors, positions, lane, Lanes, {omega});
    typename PolicyFor<Terms>::Accumulator result{};
    for (unsigned slot = 0; slot < Rank; ++slot)
      for (unsigned axis = 0; axis < 3; ++axis)
        result.gradient[slot][axis] = ranged.gradient[slot][axis];
    runtime::subgroup_sum<Rank, Lanes>(result.gradient, mask);
    return result;
  }
  auto result = products::contract<PolicyFor<Terms>, Terms>(factors, positions, lane, Lanes);
  runtime::subgroup_sum<Rank, Lanes>(result.gradient, mask);
  return result;
}

/** Full dense weights count once; shared atoms are summed by the runtime sink. */
template <std::size_t Terms, unsigned Lanes = 1, bool SkipSpShells = false,
          bool AuxiliaryGOnly = false>
__device__ void contract(DfDerivativeBasisView o, DfDerivativeBasisView x, const double* positions,
                         unsigned kind, std::size_t element, double weight, double* gradient,
                         unsigned lane = 0, double omega = 0.0) {
  if (weight == 0) return;
  const auto p = static_cast<std::int64_t>(element % x.nbf);
  if (kind) {
    const products::Factor factors[2]{{x, static_cast<std::int64_t>(element / x.nbf)}, {x, p}};
    const auto result = cooperative_contract<Terms, Lanes>(factors, positions, lane, omega);
    if (lane == 0) products::scatter(factors, result, weight, gradient);
  } else {
    if constexpr (AuxiliaryGOnly) {
      const auto* power = x.term_angular + 3 * Terms * p;
      // Public admission bounds auxiliary angular momentum by g. The shell
      // consumer owns every lower class, so these domains are disjoint and
      // complete even when a response panel cuts through a spherical shell.
      if (power[0] + power[1] + power[2] != 4) return;
    }
    if constexpr (SkipSpShells) {
      // Every expansion term has the shell's total angular degree, including
      // spherical d/f terms. The shell worker consumed these s/p components.
      const auto mu = element / x.nbf / o.nbf, nu = element / x.nbf % o.nbf;
      const auto* ai = o.term_angular + 3 * Terms * mu;
      const auto* aj = o.term_angular + 3 * Terms * nu;
      const auto* ap = x.term_angular + 3 * Terms * p;
      const unsigned li = ai[0] + ai[1] + ai[2], lj = aj[0] + aj[1] + aj[2];
      const unsigned lp = ap[0] + ap[1] + ap[2];
      if (li <= 1 && lj <= 1 && lp <= 1 && li + lj + lp != 0) return;
    }
    const auto mu = static_cast<std::int64_t>(element / x.nbf / o.nbf);
    const auto nu = static_cast<std::int64_t>(element / x.nbf % o.nbf);
    // Bounded negligible-overlap shell-pair bra screening: account for orbital
    // and auxiliary primitive coefficients, exponents, and derivative prefactor
    // scaling so only pairs whose bounded three-center derivative contribution
    // is < exp(-58) (~6.5e-26) are skipped. Same-atom pairs always survive.
    const auto s0 = o.ao_shells[mu];
    const auto s1 = o.ao_shells[nu];
    const auto s2 = x.ao_shells[p];
    const auto a0 = o.shell_atoms[s0];
    const auto a1 = o.shell_atoms[s1];
    const auto p0_begin = o.primitive_offsets[s0], p0_end = o.primitive_offsets[s0 + 1];
    const auto p1_begin = o.primitive_offsets[s1], p1_end = o.primitive_offsets[s1 + 1];
    const auto p2_begin = x.primitive_offsets[s2], p2_end = x.primitive_offsets[s2 + 1];
    if (a0 != a1 && p0_begin < p0_end && p1_begin < p1_end && p2_begin < p2_end) {
      const double dx = positions[3 * a0 + 0] - positions[3 * a1 + 0];
      const double dy = positions[3 * a0 + 1] - positions[3 * a1 + 1];
      const double dz = positions[3 * a0 + 2] - positions[3 * a1 + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      double e0_min = o.exponents[p0_begin], e0_max = e0_min,
             c0_max = fabs(o.coefficients[p0_begin]);
      for (auto idx = p0_begin + 1; idx < p0_end; ++idx) {
        e0_min = fmin(e0_min, o.exponents[idx]);
        e0_max = fmax(e0_max, o.exponents[idx]);
        c0_max = fmax(c0_max, fabs(o.coefficients[idx]));
      }
      double e1_min = o.exponents[p1_begin], e1_max = e1_min,
             c1_max = fabs(o.coefficients[p1_begin]);
      for (auto idx = p1_begin + 1; idx < p1_end; ++idx) {
        e1_min = fmin(e1_min, o.exponents[idx]);
        e1_max = fmax(e1_max, o.exponents[idx]);
        c1_max = fmax(c1_max, fabs(o.coefficients[idx]));
      }
      double aux_log = 0.0;
      bool aux_ok = true;
      for (auto idx = p2_begin; idx < p2_end; ++idx) {
        const double ea = x.exponents[idx];
        const double ca = fabs(x.coefficients[idx]);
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
        const double deriv_scale = fmax(1.0, 2.0 * fmax(e0_max, e1_max) * (1.0 + r));
        const double log_bound = log(35.0) + log(c0_max) + log(c1_max) - 1.5 * log(sum_min) +
                                 6.0 * log(1.0 + r) + log(deriv_scale) + aux_log;
        if (isfinite(log_bound) && (e0_min * e1_min / sum_min) * r2 - fmax(0.0, log_bound) > 58.0)
          return;
      }
    }
    const products::Factor factors[3]{{o, mu}, {o, nu}, {x, p}};
    const auto result = cooperative_contract<Terms, Lanes>(factors, positions, lane, omega);
    if (lane == 0) products::scatter(factors, result, weight, gradient);
  }
}
template <bool DistributedSink, bool SkipSpShells, std::size_t Terms, bool AuxiliaryGOnly = false>
__global__ void derivative_tile(DfDerivativeBasisView o, DfDerivativeBasisView x,
                                const double* positions, unsigned kind, runtime::StridedRange range,
                                std::size_t count, const double* weights, unsigned schedule,
                                double* gradient, std::size_t begin, std::size_t gradient_stride,
                                unsigned gradient_copies, double omega) {
  if constexpr (DistributedSink) gradient += (blockIdx.x % gradient_copies) * gradient_stride;
  const auto thread = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (schedule) {
    if (thread == 0)
      for (std::size_t item = 0; item < count; ++item)
        contract<Terms>(o, x, positions, kind, range.index(begin + item), weights[item], gradient,
                        0, omega);
  } else if (thread / lanes < count)
    contract<Terms, lanes, SkipSpShells, AuxiliaryGOnly>(
        o, x, positions, kind, range.index(begin + thread / lanes), weights[thread / lanes],
        gradient, thread % lanes, omega);
}

/** A complete metric panel owns both orientations of each auxiliary pair.
 * M[P,Q] and M[Q,P] are the same scalar function of the physical centers.
 * Evaluate its generated derivative once, then scatter each original weight
 * separately. This accepts nonsymmetric weights and avoids overflowing their
 * sum. Partial/strided panels and the ordered diagnostic keep dense traversal.
 */
template <std::size_t Terms>
__global__ void metric_pair_derivatives(DfDerivativeBasisView x, const double* positions,
                                        std::size_t pairs, const double* weights, double* gradient,
                                        double omega) {
  const auto thread = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto pair = thread / lanes;
  if (pair >= pairs) return;
  auto first = static_cast<std::size_t>((sqrt(8.0 * double(pair) + 1) - 1) * .5);
  while (first * (first + 1) / 2 > pair) --first;
  while ((first + 1) * (first + 2) / 2 <= pair) ++first;
  const auto second = pair - first * (first + 1) / 2;
  const double forward = weights[first * x.nbf + second];
  const double reverse = first == second ? 0.0 : weights[second * x.nbf + first];
  if (forward == 0 && reverse == 0) return;
  const products::Factor factors[2]{{x, static_cast<std::int64_t>(first)},
                                    {x, static_cast<std::int64_t>(second)}};
  const auto result = cooperative_contract<Terms, lanes>(factors, positions, thread % lanes, omega);
  if (thread % lanes == 0) {
    if (forward != 0) products::scatter(factors, result, forward, gradient);
    if (reverse != 0) products::scatter(factors, result, reverse, gradient);
  }
}
}  // namespace
cudaError_t launch_df_derivative_tile(DfDerivativeBasisView o, DfDerivativeBasisView x,
                                      const double* positions, unsigned kind,
                                      runtime::StridedRange range, std::size_t count,
                                      const double* weights, unsigned schedule, double* gradient,
                                      cudaStream_t stream, std::size_t begin,
                                      std::size_t gradient_stride, unsigned gradient_copies,
                                      bool skip_sp_shells, unsigned expansion_terms,
                                      bool auxiliary_g_only, double omega) {
  if (!expansion_terms) expansion_terms = terms;
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (!o.nbf || !x.nbf || kind > 1 || schedule > 1 || !positions || !weights || !gradient ||
      !std::isfinite(omega) || omega < 0.0 || !count || o.nbf > maximum / o.nbf ||
      o.nbf * o.nbf > maximum / x.nbf || x.nbf > maximum / x.nbf || !gradient_copies ||
      (gradient_copies > 1 && (!gradient_stride || gradient_stride > maximum / gradient_copies)) ||
      (expansion_terms != terms && expansion_terms != molecule::kMaximumAuxiliaryAoExpansionTerms))
    return cudaErrorInvalidValue;
  const auto elements = kind ? x.nbf * x.nbf : o.nbf * o.nbf * x.nbf;
  if (!range.row_length || !range.row_stride || !range.column_stride || range.offset >= elements ||
      count - 1 > maximum - begin ||
      (count - 1) / elements_per_block >= std::numeric_limits<int>::max())
    return cudaErrorInvalidValue;
  // A transposed range is not globally monotone: its last partial row may
  // end below the preceding full row. Check both maxima without overflow.
  const auto fits = [&](std::size_t index) {
    const auto row = index / range.row_length, column = index % range.row_length;
    const auto remaining = elements - 1 - range.offset;
    return row <= remaining / range.row_stride &&
           column <= (remaining - row * range.row_stride) / range.column_stride;
  };
  const auto end = begin + count - 1;
  if (!fits(end) || (end / range.row_length > begin / range.row_length &&
                     !fits((end / range.row_length) * range.row_length - 1)))
    return cudaErrorInvalidValue;
  const auto blocks = schedule ? 1U : static_cast<unsigned>((count - 1) / elements_per_block + 1);
  if (skip_sp_shells && (kind || schedule || gradient_copies != 1)) return cudaErrorInvalidValue;
  if (auxiliary_g_only && (kind || schedule || gradient_copies != 1 || skip_sp_shells ||
                           expansion_terms != molecule::kMaximumAuxiliaryAoExpansionTerms))
    return cudaErrorInvalidValue;
  // The panel must contain the entire contiguous row-major metric. In
  // particular, count alone cannot license folding an offset/transposed view.
  bool metric_pairs = kind == 1 && !schedule && gradient_copies == 1 && !begin && !range.offset &&
                      count == elements && range.column_stride == 1 &&
                      range.row_stride == range.row_length;
  if (kind == 1) {
    const char* selection = std::getenv("GENERATIVEQC_DF_METRIC_DERIVATIVE_PAIRS");
    if (selection && std::strcmp(selection, "0") && std::strcmp(selection, "1"))
      return cudaErrorInvalidValue;
    if (selection && std::strcmp(selection, "0") == 0) metric_pairs = false;
  }
  const auto pairs = x.nbf * (x.nbf + 1) / 2;
  if (kind == 1) {
    runtime::cuda_trace::trace_counter("metric_derivative_dense_weights", count);
    runtime::cuda_trace::trace_counter("metric_derivative_pair_tasks",
                                       metric_pairs ? pairs : count);
    runtime::cuda_trace::trace_counter("metric_derivative_folded_panels", metric_pairs ? 1 : 0);
  }
  const auto launch = [&]<std::size_t Terms>() {
    if (metric_pairs)
      metric_pair_derivatives<Terms>
          <<<static_cast<unsigned>((pairs - 1) / elements_per_block + 1), threads, 0, stream>>>(
              x, positions, pairs, weights, gradient, omega);
    else if (auxiliary_g_only)
      derivative_tile<false, false, Terms, true><<<blocks, threads, 0, stream>>>(
          o, x, positions, kind, range, count, weights, schedule, gradient, begin, 0, 1, omega);
    else if (skip_sp_shells)
      derivative_tile<false, true, Terms><<<blocks, threads, 0, stream>>>(
          o, x, positions, kind, range, count, weights, schedule, gradient, begin, 0, 1, omega);
    else if (gradient_copies > 1)
      derivative_tile<true, false, Terms><<<blocks, threads, 0, stream>>>(
          o, x, positions, kind, range, count, weights, schedule, gradient, begin, gradient_stride,
          gradient_copies, omega);
    else
      derivative_tile<false, false, Terms><<<blocks, threads, 0, stream>>>(
          o, x, positions, kind, range, count, weights, schedule, gradient, begin, 0, 1, omega);
  };
  if (expansion_terms == molecule::kMaximumAuxiliaryAoExpansionTerms)
    launch.template operator()<molecule::kMaximumAuxiliaryAoExpansionTerms>();
  else
    launch.template operator()<terms>();
  return cudaPeekAtLastError();
}
}  // namespace generativeqc::scf
