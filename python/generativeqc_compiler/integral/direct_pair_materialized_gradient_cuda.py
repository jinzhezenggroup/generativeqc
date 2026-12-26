"""Share scalar Coulomb recurrences across component and atomic responses.

The Coulomb IR defines states as Cartesian spatial derivatives, so its first
response is a raised spatial state. Existing Dual3 Hermite coefficients carry
the pair geometry response; the scalar L+1 simplex is prepared once per product.
The bounded high-order component consumer stores one relative-center Dual per
Hermite axis and reuses its primal geometry for all independent atomic responses.
"""

from .direct_relative_response_cuda import emit_direct_relative_response_support


def emit_direct_pair_materialized_gradient_support() -> str:
    """Emit shared dddd and bounded high-order independent-center force support.

    Six 256-component slots cover the Cartesian shell domain. The caller must
    prove a full-range operator, resident cache and retained recurrence mode.
    Every AO component retains its Schwarz and independent density gates.
    Component-local order-seven-through-eleven responses need no resident cache
    or CTA synchronization; optional derivative schedules keep explicit fallback.
    """
    source = r"""
#if defined(__CUDACC__)
#include <limits>
#include "scf/cuda/direct_force_density.cuh"
#include "scf/cuda/direct_force_profile.cuh"
#include "generated_direct_fock_accumulation.cuh"
#include "scf/cuda/direct_force_sources.hpp"

namespace generativeqc::scf::cuda_execution {

/** The scalar Coulomb IR's first spatial response is the next Cartesian state.
 * R^n_tuv differentiates (-2*rho)^n F_n(rho |P-Q|^2), as defined by the existing
 * Coulomb derivative algebra. The atom response scales each raised state by
 * d(P-Q)/dR_atom. At fixed exponents and omega, full/SR/LR radial moments obey
 * dM_n/dT=-M_(n+1). The scalar L+1 bound must supply every raised response read;
 * the existing dddd consumer retains its qualified full-range degree-eight view. */
template <unsigned MaximumAngular>
struct DirectCoulombSpatialResponse {
  const CoulombAuxiliary<double, MaximumAngular>& scalar_states;
  double product_response;
  __device__ Dual3 at(unsigned n, unsigned t, unsigned u, unsigned v) const {
    return {scalar_states.at(n, t, u, v),
            product_response * scalar_states.at(n, t + 1, u, v),
            product_response * scalar_states.at(n, t, u + 1, v),
            product_response * scalar_states.at(n, t, u, v + 1)};
  }
};
using MaterializedCoulombSpatialResponse = DirectCoulombSpatialResponse<9>;
inline constexpr double kInvalidDirectSharedResponse = std::numeric_limits<double>::quiet_NaN();

/** Each one-dimensional Hermite coefficient depends only on A-B. Its B
 * response is minus its A response; nuclear translation of both cancels.
 * Store one Dual per axis, then lend its response to any independent atom.
 * Zero Gaussian factors are never divided out to recover coefficients. */
struct DirectHermiteAxisResponse {
  using Pair = ShellPairHermiteCoefficients<Dual, kMaximumAngularMomentum,
                                            kMaximumAngularMomentum>;
  const Pair* coefficients;
  double response;
  unsigned axis;
  __device__ Dual3 at(unsigned first, unsigned second, unsigned state) const {
    const auto coefficient = coefficients->at(first, second, state);
    const double derivative = response * coefficient.derivative;
    return {coefficient.value, axis == 0U ? derivative : 0.0,
            axis == 1U ? derivative : 0.0, axis == 2U ? derivative : 0.0};
  }
};

/** Prepare complete axis arrays with only the first center's displacement.
 * The primal geometry and Gaussian arithmetic are the retained pair algebra;
 * the view above supplies second-center and repeated-atom responses. */
__device__ inline void prepare_direct_hermite_axis_response(
    double alpha, double beta, const Vec3<double>& first, const Vec3<double>& second,
    unsigned first_angular, unsigned second_angular,
    DirectHermiteAxisResponse::Pair (&coefficients)[3]) {
  const double exponent = alpha + beta, inv_exponent = 1.0 / exponent;
  const double reduced = alpha * beta * inv_exponent;
  const double alpha_scale = alpha * inv_exponent, beta_scale = beta * inv_exponent;
  for (unsigned axis = 0; axis < 3U; ++axis) {
    const Dual first_axis{vec_axis(first, axis), 1.0}, second_axis{vec_axis(second, axis), 0.0};
    const Dual product{alpha_scale * first_axis.value + beta_scale * second_axis.value, alpha_scale};
    const Dual difference = first_axis - second_axis;
    fill_shell_pair_hermite_geometry<kMaximumAngularMomentum, kMaximumAngularMomentum>(
        first_angular, second_angular, product, first_axis, second_axis, exponent,
        qexp(-reduced * difference * difference), coefficients[axis]);
  }
}

/** Independent atomic responses in the caller's unique-atom order, not shell
 * order. The final atom remains owned by the caller's translational scatter. */
struct SharedDirectIndependentGradient {
  double center[3][3];
};

/** Reuse one scalar L+1 simplex and two compact pair responses per primitive.
 * No AO/primitive tensor, shared allocation, cache lease or queue is required.
 * The retained contraction body consumes response views for all N-1 atoms.
 * L+1 must fit the existing Coulomb bound; order twelve keeps its AD fallback.
 * Optional reachable/convolved algebra is selected by the caller, not here. */
template <unsigned AngularOrder>
__device__ inline __noinline__ SharedDirectIndependentGradient
contracted_direct_shared_response_gradient(
    const DeviceBatch& batch, std::int32_t system, std::int32_t first_ao, std::int32_t second_ao,
    std::int32_t third_ao, std::int32_t fourth_ao, const std::int32_t* unique_atoms, unsigned centers,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0, MaterializedDirectPairWork* work = nullptr) {
  static_assert(AngularOrder >= 7U && AngularOrder < kMaximumCoulombOrder);
  SharedDirectIndependentGradient result{};
  if (centers <= 1U) return result;
  const std::size_t begin = std::size_t(system) * batch.direct_nbf;
  const std::int64_t aos[4] = {std::int64_t(begin + first_ao), std::int64_t(begin + second_ao),
                             std::int64_t(begin + third_ao), std::int64_t(begin + fourth_ao)};
  const std::int32_t shells[4] = {batch.direct_ao_shells[aos[0]], batch.direct_ao_shells[aos[1]],
                                batch.direct_ao_shells[aos[2]], batch.direct_ao_shells[aos[3]]};
  const std::int32_t atoms[4] = {batch.shell_atoms[shells[0]], batch.shell_atoms[shells[1]],
                               batch.shell_atoms[shells[2]], batch.shell_atoms[shells[3]]};
  const Vec3<double> positions[4] = {atom_position<double>(batch, atoms[0], -1),
      atom_position<double>(batch, atoms[1], -1), atom_position<double>(batch, atoms[2], -1),
      atom_position<double>(batch, atoms[3], -1)};
  const Angular angular[4] = {direct_ao_angular(batch, aos[0]), direct_ao_angular(batch, aos[1]),
                             direct_ao_angular(batch, aos[2]), direct_ao_angular(batch, aos[3])};
  const double ao_coefficient = batch.direct_ao_coefficients[aos[0]] *
      batch.direct_ao_coefficients[aos[1]] * batch.direct_ao_coefficients[aos[2]] *
      batch.direct_ao_coefficients[aos[3]];
  DirectHermiteAxisResponse::Pair bra[3], ket[3];
  CoulombAuxiliary<double, AngularOrder + 1U> coulomb;
  for (auto first = batch.shell_primitive_offsets[shells[0]];
       first < batch.shell_primitive_offsets[shells[0] + 1]; ++first) {
    for (auto second = batch.shell_primitive_offsets[shells[1]];
         second < batch.shell_primitive_offsets[shells[1] + 1]; ++second) {
      const double alpha = batch.primitive_exponents[first], beta = batch.primitive_exponents[second];
      const double first_exponent_sum = alpha + beta, inv_first = 1.0 / first_exponent_sum;
      const double alpha_scale = alpha * inv_first, beta_scale = beta * inv_first;
      const double bra_weight =
          ao_coefficient * batch.primitive_coefficients[first] * batch.primitive_coefficients[second];
      const auto first_product = product_center(alpha, positions[0], beta, positions[1]);
      prepare_direct_hermite_axis_response(alpha, beta, positions[0], positions[1],
          batch.shell_angular[shells[0]], batch.shell_angular[shells[1]], bra);
      if (work) atomicAdd(&work->bra_preparations, 1ULL);
      for (auto third = batch.shell_primitive_offsets[shells[2]];
           third < batch.shell_primitive_offsets[shells[2] + 1]; ++third) {
        for (auto fourth = batch.shell_primitive_offsets[shells[3]];
             fourth < batch.shell_primitive_offsets[shells[3] + 1]; ++fourth) {
          const double gamma = batch.primitive_exponents[third], delta = batch.primitive_exponents[fourth];
          const double second_exponent_sum = gamma + delta, inv_second = 1.0 / second_exponent_sum;
          const double gamma_scale = gamma * inv_second, delta_scale = delta * inv_second;
          const double rho = first_exponent_sum * second_exponent_sum /
                            (first_exponent_sum + second_exponent_sum);
          const auto second_product = product_center(gamma, positions[2], delta, positions[3]);
          prepare_direct_hermite_axis_response(gamma, delta, positions[2], positions[3],
              batch.shell_angular[shells[2]], batch.shell_angular[shells[3]], ket);
          if (range == generativeqc::integrals::CoulombRange::Full) {
            fill_coulomb<AngularOrder + 1U>(rho, first_product, second_product, coulomb);
          } else if (!fill_range_coulomb<AngularOrder + 1U>(
                         rho, first_product, second_product, range, omega, coulomb)) {
            for (unsigned center = 0; center + 1U < centers; ++center)
              for (unsigned axis = 0; axis < 3U; ++axis)
                result.center[center][axis] = kInvalidDirectSharedResponse;
            return result;
          }
          if (work) {
            atomicAdd(&work->ket_preparations, 1ULL);
            atomicAdd(&work->coulomb_preparations, 1ULL);
          }
          const double weight = bra_weight * batch.primitive_coefficients[third] *
              batch.primitive_coefficients[fourth];
          for (unsigned center = 0; center + 1U < centers; ++center) {
            const auto atom = unique_atoms[center];
            const double first_response = double(atoms[0] == atom) - double(atoms[1] == atom);
            const double second_response = double(atoms[2] == atom) - double(atoms[3] == atom);
            const double product_response =
                alpha_scale * double(atoms[0] == atom) + beta_scale * double(atoms[1] == atom) -
                gamma_scale * double(atoms[2] == atom) - delta_scale * double(atoms[3] == atom);
            const DirectHermiteAxisResponse bra_response[3] = {
                {bra, first_response, 0U}, {bra + 1, first_response, 1U},
                {bra + 2, first_response, 2U}};
            const DirectHermiteAxisResponse ket_response[3] = {
                {ket, second_response, 0U}, {ket + 1, second_response, 1U},
                {ket + 2, second_response, 2U}};
            const DirectCoulombSpatialResponse<AngularOrder + 1U> response{coulomb, product_response};
            const auto component = weight * consume_cartesian_coulomb_states<AngularOrder, Dual3>(
                first_exponent_sum, second_exponent_sum, angular[0], angular[1], angular[2], angular[3],
                bra_response, ket_response, response);
            result.center[center][0] += component.derivative_x;
            result.center[center][1] += component.derivative_y;
            result.center[center][2] += component.derivative_z;
            if (work) atomicAdd(&work->component_contractions, 1ULL);
          }
        }
      }
    }
  }
  if (work) atomicAdd(&work->published_components, 1ULL);
  return result;
}

/** Bra Hermite responses and scalar Coulomb states share the same bounded
 * relative-pair response basis as order seven. */
using MaterializedDirectPairDerivativeRecurrence = DirectRelativePairDerivativeRecurrence;
static_assert(sizeof(MaterializedDirectPairDerivativeRecurrence) <= (32U << 10));

/** Uniform CTA entry; all six packets and atoms share each prepared pair product.
 * Separate preserves independent J'/K' outputs; Combined precontracts their
 * signed density weights before the shared component derivative is consumed.
 * Inactive lanes participate in every publish/retire barrier. */
template <bool Unrestricted, DirectForceOutputMode Mode = DirectForceOutputMode::Separate>
__device__ inline void contract_materialized_direct_pair_force(
    DeviceBatch batch, const ActiveShellQuartetTile& task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active,
    double* forces, double coulomb_coefficient, double exchange_coefficient,
    MaterializedDirectPairDerivativeRecurrence& shared,
    MaterializedDirectPairWork* work = nullptr, double* checked_derivatives = nullptr) {
  constexpr unsigned Slots = 6;
  constexpr unsigned Sources = DirectForceSources<Mode>::count;
  const auto first_pair = task.first_pair, second_pair = task.second_pair;
  const auto system = batch.shell_pair_systems[first_pair];
  if ((active && !active[system]) ||
      (coulomb_coefficient == 0.0 && exchange_coefficient == 0.0)) return;
  const auto si = batch.shell_pair_first[first_pair], sj = batch.shell_pair_second[first_pair];
  const auto sk = batch.shell_pair_first[second_pair], sl = batch.shell_pair_second[second_pair];
  const std::int32_t atoms[4] = {batch.shell_atoms[si], batch.shell_atoms[sj],
                               batch.shell_atoms[sk], batch.shell_atoms[sl]};
  std::int32_t unique_atoms[4];
  const unsigned centers = direct_force_unique_center_atoms(atoms, unique_atoms);
  if (centers <= 1) return;
  const std::size_t n = batch.direct_nbf, physical = std::size_t(system) * n * n;
  const std::size_t spin = 2 * physical, ao_begin = std::size_t(system) * n;
  const auto first_count = shell_ao_pair_count(batch, first_pair);
  const auto second_count = shell_ao_pair_count(batch, second_pair);
  const auto count = first_pair == second_pair ? first_count * (first_count + 1) / 2
                                             : first_count * second_count;
  std::size_t i[Slots]{}, j[Slots]{}, k[Slots]{}, l[Slots]{};
  bool admitted[Slots]{};
  double weights[Slots][Sources]{}, derivative_sum[Slots][3]{};
  bool any_admitted = false;
  for (unsigned slot = 0; slot < Slots; ++slot) {
    const std::size_t ordinal = slot * detail::kDirectQuartetTileSize + threadIdx.x;
    if (ordinal >= count || !decode_direct_tile_ao_ordinal(batch, task, ordinal,
        first_count, second_count, ao_begin, n, i[slot], j[slot], k[slot], l[slot]) ||
        !direct_ao_quartet_survives_schwarz(schwarz_bounds, physical, n,
            i[slot], j[slot], k[slot], l[slot], screening_tolerance)) continue;
    // The common source contract carries the caller's signed coefficients;
    // Combined must not introduce an extra exchange or spin factor.
    for (unsigned source = 0; source < Sources; ++source) {
      const auto coefficients = DirectForceSources<Mode>::coefficients(
          source, coulomb_coefficient, exchange_coefficient);
      weights[slot][source] = direct_force_density_coefficient_scaled<Unrestricted>(
          n, physical, spin, density, i[slot], j[slot], k[slot], l[slot],
          coefficients.coulomb, coefficients.exchange, batch.direct_force_seed);
      admitted[slot] |= weights[slot][source] != 0.0;
    }
    any_admitted |= admitted[slot];
  }
  if (!__syncthreads_or(any_admitted)) return;
  auto* diagnostic = direct_force_task_work(batch, task);
  if (diagnostic) {
    if (threadIdx.x == 0U) {
      atomicAdd(&diagnostic->executed_shells, 1ULL);
      profile_direct_force_primitive_products(batch, diagnostic, first_pair, second_pair);
    }
    unsigned components = 0;
    for (unsigned slot = 0; slot < Slots; ++slot) components += admitted[slot];
    if (components) atomicAdd(&diagnostic->executed_components,
                               static_cast<unsigned long long>(components));
    if (!work) work = &diagnostic->recurrence;
  }
  const auto bra_begin = batch.shell_pair_primitive_offsets[first_pair];
  const auto ket_begin = batch.shell_pair_primitive_offsets[second_pair];
  const auto nb = batch.shell_primitive_offsets[sj + 1] - batch.shell_primitive_offsets[sj];
  const auto nd = batch.shell_primitive_offsets[sl + 1] - batch.shell_primitive_offsets[sl];
  const std::size_t source_stride = std::size_t(batch.total_atoms) * 3;
  // Preload primitive-loop-invariant AO coefficients and Cartesian angular tuples
  // once per admitted slot instead of re-reading global memory on every (bra, ket).
  double ao_coefficients[Slots]{};
  Angular ao_angular[Slots][4]{};
  for (unsigned slot = 0; slot < Slots; ++slot) {
    if (!admitted[slot]) continue;
    ao_coefficients[slot] = batch.direct_ao_coefficients[ao_begin + i[slot]] *
        batch.direct_ao_coefficients[ao_begin + j[slot]] *
        batch.direct_ao_coefficients[ao_begin + k[slot]] *
        batch.direct_ao_coefficients[ao_begin + l[slot]];
    ao_angular[slot][0] = direct_ao_angular(batch, ao_begin + i[slot]);
    ao_angular[slot][1] = direct_ao_angular(batch, ao_begin + j[slot]);
    ao_angular[slot][2] = direct_ao_angular(batch, ao_begin + k[slot]);
    ao_angular[slot][3] = direct_ao_angular(batch, ao_begin + l[slot]);
  }
  const auto pos0 = atom_position<double>(batch, atoms[0], -1);
  const auto pos1 = atom_position<double>(batch, atoms[1], -1);
  const auto pos2 = atom_position<double>(batch, atoms[2], -1);
  const auto pos3 = atom_position<double>(batch, atoms[3], -1);
  // Keep a bounded derivative sum per component/independent atom. Primitive
  // traversal and coefficient order remain unchanged within each response.
  double gradients[3][Slots][3]{};
  for (auto bra = bra_begin; bra < batch.shell_pair_primitive_offsets[first_pair + 1]; ++bra) {
    if (threadIdx.x < 3U) {
      const auto& cached = batch.shell_primitive_pairs[bra];
      const auto a = batch.shell_primitive_offsets[si] + (bra - bra_begin) / nb;
      const auto b = batch.shell_primitive_offsets[sj] + (bra - bra_begin) % nb;
      prepare_direct_relative_pair(cached,
          batch.primitive_exponents[a], batch.primitive_exponents[b],
          pos0, pos1, shared.bra, 2U, 2U, threadIdx.x);
    }
    if (threadIdx.x == 0) {
      const auto& cached = batch.shell_primitive_pairs[bra];
      const auto a = batch.shell_primitive_offsets[si] + (bra - bra_begin) / nb;
      const auto b = batch.shell_primitive_offsets[sj] + (bra - bra_begin) % nb;
      const double inv_p = 1.0 / cached.exponent_sum;
      shared.p = cached.exponent_sum;
      shared.coefficients[0] = batch.primitive_coefficients[a];
      shared.coefficients[1] = batch.primitive_coefficients[b];
      shared.product_scales[0] = batch.primitive_exponents[a] * inv_p;
      shared.product_scales[1] = batch.primitive_exponents[b] * inv_p;
      shared.first_product = cached.product_center;
      if (work) atomicAdd(&work->bra_preparations, 1ULL);
    }
    __syncthreads();
    for (auto ket = ket_begin; ket < batch.shell_pair_primitive_offsets[second_pair + 1]; ++ket) {
      if (threadIdx.x < 3U) {
        const auto& cached = batch.shell_primitive_pairs[ket];
        const auto c = batch.shell_primitive_offsets[sk] + (ket - ket_begin) / nd;
        const auto d = batch.shell_primitive_offsets[sl] + (ket - ket_begin) % nd;
        prepare_direct_relative_pair(cached,
            batch.primitive_exponents[c], batch.primitive_exponents[d],
            pos2, pos3, shared.ket, 2U, 2U, threadIdx.x);
      }
      if (threadIdx.x == 0) {
        const auto& cached = batch.shell_primitive_pairs[ket];
        const auto c = batch.shell_primitive_offsets[sk] + (ket - ket_begin) / nd;
        const auto d = batch.shell_primitive_offsets[sl] + (ket - ket_begin) % nd;
        const double inv_q = 1.0 / cached.exponent_sum;
        const double pq_sum = shared.p + cached.exponent_sum;
        shared.q = cached.exponent_sum;
        shared.coefficients[2] = batch.primitive_coefficients[c];
        shared.coefficients[3] = batch.primitive_coefficients[d];
        shared.product_scales[2] = batch.primitive_exponents[c] * inv_q;
        shared.product_scales[3] = batch.primitive_exponents[d] * inv_q;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        const double inv_sqrt_pq = rsqrt(pq_sum);
#else
        const double inv_sqrt_pq = 1.0 / sqrt(pq_sum);
#endif
        shared.primitive_prefactor =
            (shared.coefficients[0] * shared.coefficients[1] *
             shared.coefficients[2] * shared.coefficients[3]) *
            (34.986836655249725694 * inv_sqrt_pq) / (shared.p * shared.q);
        for (unsigned center = 0; center + 1U < centers; ++center) {
          const auto atom = unique_atoms[center];
          shared.response_scales[center][0] = double(atoms[0] == atom) - double(atoms[1] == atom);
          shared.response_scales[center][1] = double(atoms[2] == atom) - double(atoms[3] == atom);
          shared.response_scales[center][2] = shared.product_scales[0] * double(atoms[0] == atom) +
              shared.product_scales[1] * double(atoms[1] == atom) -
              shared.product_scales[2] * double(atoms[2] == atom) -
              shared.product_scales[3] * double(atoms[3] == atom);
        }
#if defined(__CUDA_ARCH__)
        seed_coulomb_boys<9>((shared.p * shared.q) / pq_sum,
                             shared.first_product, cached.product_center, shared.coulomb);
#else
        fill_coulomb<9>((shared.p * shared.q) / pq_sum,
                       shared.first_product, cached.product_center, shared.coulomb);
#endif
        if (work) {
          atomicAdd(&work->coulomb_preparations, 1ULL);
          atomicAdd(&work->ket_preparations, 1ULL);
        }
      }
      __syncthreads();
#if defined(__CUDA_ARCH__)
      {
        const auto& ket_cached = batch.shell_primitive_pairs[ket];
        const Vec3<double> pc{
            shared.first_product.x - ket_cached.product_center.x,
            shared.first_product.y - ket_cached.product_center.y,
            shared.first_product.z - ket_cached.product_center.z};
        finish_coulomb_recurrence_cooperative<9U, detail::kDirectQuartetTileSize>(
            pc, shared.coulomb);
      }
#endif
      const double primitive_prefactor = shared.primitive_prefactor;
      for (unsigned slot = 0; slot < Slots; ++slot) {
          if (!admitted[slot]) continue;
          double responses[3][3]{};
          contract_direct_relative_response_basis(ao_angular[slot][0], ao_angular[slot][1],
              ao_angular[slot][2], ao_angular[slot][3], shared, responses);
          const double prefactor = ao_coefficients[slot] * primitive_prefactor;
          for (unsigned center = 0; center + 1U < centers; ++center) {
            const auto* scales = shared.response_scales[center];
            for (unsigned axis = 0; axis < 3U; ++axis)
              gradients[center][slot][axis] += prefactor * (scales[0] * responses[0][axis] +
                  scales[1] * responses[1][axis] + scales[2] * responses[2][axis]);
          }
          if (work) atomicAdd(&work->component_contractions, 1ULL);
        }
      __syncthreads();
    }
  }
  for (unsigned center = 0; center + 1 < centers; ++center) {
    const auto coordinate = std::int64_t(unique_atoms[center]) * 3;
    for (unsigned slot = 0; slot < Slots; ++slot) {
      if (!admitted[slot]) continue;
      const auto& derivative = gradients[center][slot];
      const std::size_t ordinal = slot * detail::kDirectQuartetTileSize + threadIdx.x;
      for (unsigned axis = 0; axis < 3; ++axis) {
        derivative_sum[slot][axis] += derivative[axis];
        if (checked_derivatives) checked_derivatives[(ordinal * 4 + center) * 3 + axis] = derivative[axis];
        for (unsigned source = 0; source < Sources; ++source) {
          const double value = -weights[slot][source] * derivative[axis];
          if (value != 0.0) atomicAdd(forces + source * source_stride + coordinate + axis, value);
        }
      }
    }
  }
  const auto final_coordinate = std::int64_t(unique_atoms[centers - 1]) * 3;
  for (unsigned slot = 0; slot < Slots; ++slot) {
    if (!admitted[slot]) continue;
    const std::size_t ordinal = slot * detail::kDirectQuartetTileSize + threadIdx.x;
    for (unsigned axis = 0; axis < 3; ++axis) {
      if (checked_derivatives) checked_derivatives[(ordinal * 4 + centers - 1) * 3 + axis] = -derivative_sum[slot][axis];
      for (unsigned source = 0; source < Sources; ++source) {
        const double value = weights[slot][source] * derivative_sum[slot][axis];
        if (value != 0.0) atomicAdd(forces + source * source_stride + final_coordinate + axis, value);
      }
    }
    if (work) atomicAdd(&work->published_components, 1ULL);
  }
}
}  // namespace generativeqc::scf::cuda_execution
#endif
"""
    namespace_marker = "namespace generativeqc::scf::cuda_execution {\n"
    return source.replace(
        namespace_marker,
        namespace_marker + emit_direct_relative_response_support(),
        1,
    )
