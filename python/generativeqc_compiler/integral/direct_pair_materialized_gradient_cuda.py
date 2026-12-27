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

/** 1D McMurchie--Davidson Hermite row E[0..a+b] and its d/d(A-B) derivative dE.
 *
 * Uses O(L^2) scalar registers with no 3D recurrence tables; the Gaussian pair
 * exponential factor is applied outside this polynomial recurrence. */
template <unsigned MaxPairOrder>
__device__ inline void build_direct_pair_md_1d(
    unsigned a_l, unsigned b_l,
    double shift_a, double shift_b, double dshift_a, double dshift_b, double inv_2p,
    double (&E)[MaxPairOrder + 1], double (&dE)[MaxPairOrder + 1]) {
  E[0] = 1.0;
  dE[0] = 0.0;
  unsigned deg = 0U;
  for (unsigned step = 0U; step < a_l; ++step) {
    double prev_e = 0.0, prev_de = 0.0;
    for (unsigned t = 0U; t <= deg; ++t) {
      const double curr_e = E[t], curr_de = dE[t];
      const double next_e = (t < deg) ? E[t + 1U] : 0.0;
      const double next_de = (t < deg) ? dE[t + 1U] : 0.0;
      const double tp1 = static_cast<double>(t + 1U);
      E[t] = inv_2p * prev_e + shift_a * curr_e + tp1 * next_e;
      dE[t] = inv_2p * prev_de + shift_a * curr_de + dshift_a * curr_e + tp1 * next_de;
      prev_e = curr_e;
      prev_de = curr_de;
    }
    ++deg;
    E[deg] = inv_2p * prev_e;
    dE[deg] = inv_2p * prev_de;
  }
  for (unsigned step = 0U; step < b_l; ++step) {
    double prev_e = 0.0, prev_de = 0.0;
    for (unsigned t = 0U; t <= deg; ++t) {
      const double curr_e = E[t], curr_de = dE[t];
      const double next_e = (t < deg) ? E[t + 1U] : 0.0;
      const double next_de = (t < deg) ? dE[t + 1U] : 0.0;
      const double tp1 = static_cast<double>(t + 1U);
      E[t] = inv_2p * prev_e + shift_b * curr_e + tp1 * next_e;
      dE[t] = inv_2p * prev_de + shift_b * curr_de + dshift_b * curr_e + tp1 * next_de;
      prev_e = curr_e;
      prev_de = curr_de;
    }
    ++deg;
    E[deg] = inv_2p * prev_e;
    dE[deg] = inv_2p * prev_de;
  }
}

/** Project 1D bra/ket Hermite rows onto the 1D shift-polynomial basis W, dW1,
 * dW2, and Wp (d/d(P-Q)) in O(L^2) operations and O(L) stack storage. */
template <unsigned MaxOrder, unsigned MaxBraOrder, unsigned MaxKetOrder>
__device__ inline void project_direct_axis_shift_polynomials(
    unsigned L1, unsigned L2,
    const double (&E1)[MaxBraOrder + 1], const double (&dE1)[MaxBraOrder + 1],
    const double (&E2)[MaxKetOrder + 1], const double (&dE2)[MaxKetOrder + 1],
    double delta,
    double (&W)[MaxOrder + 1], double (&dW1)[MaxOrder + 1],
    double (&dW2)[MaxOrder + 1], double (&Wp)[MaxOrder + 2]) {
  const unsigned L = L1 + L2;
  double C[MaxOrder + 1];
  double dC1[MaxOrder + 1];
  double dC2[MaxOrder + 1];
  if (L2 == 0U) {
    for (unsigned t = 0U; t <= L1; ++t) {
      C[t] = E1[t];
      dC1[t] = dE1[t];
      dC2[t] = 0.0;
    }
  } else if (L1 == 0U) {
    for (unsigned t = 0U; t <= L2; ++t) {
      const double sgn = (t & 1U) ? -1.0 : 1.0;
      C[t] = sgn * E2[t];
      dC1[t] = 0.0;
      dC2[t] = sgn * dE2[t];
    }
  } else {
    for (unsigned t = 0U; t <= L; ++t) {
      C[t] = 0.0;
      dC1[t] = 0.0;
      dC2[t] = 0.0;
    }
    for (unsigned t1 = 0U; t1 <= L1; ++t1) {
      const double e1 = E1[t1], de1 = dE1[t1];
      for (unsigned t2 = 0U; t2 <= L2; ++t2) {
        const double sgn = (t2 & 1U) ? -1.0 : 1.0;
        const double e2 = sgn * E2[t2], de2 = sgn * dE2[t2];
        C[t1 + t2] += e1 * e2;
        dC1[t1 + t2] += de1 * e2;
        dC2[t1 + t2] += e1 * de2;
      }
    }
  }

  for (unsigned m = 0U; m <= L; ++m) {
    W[m] = 0.0;
    dW1[m] = 0.0;
    dW2[m] = 0.0;
    Wp[m] = 0.0;
  }
  Wp[L + 1U] = 0.0;

  double p_buf[2][MaxOrder + 2];
  for (unsigned m = 0U; m <= L + 1U; ++m) {
    p_buf[0][m] = 0.0;
    p_buf[1][m] = 0.0;
  }
  unsigned cur = 0U;
  p_buf[0][0] = 1.0;

  for (unsigned t = 0U; t <= L; ++t) {
    const unsigned prv = 1U - cur;
    const unsigned m_lo = (t + 1U) >> 1;
    const double ct = C[t], dc1t = dC1[t], dc2t = dC2[t];
    for (unsigned m = m_lo; m <= t; ++m) {
      const double pm = p_buf[cur][m];
      W[m] += ct * pm;
      dW1[m] += dc1t * pm;
      dW2[m] += dc2t * pm;
    }
    const unsigned n_lo = (t + 2U) >> 1;
    const double dt = static_cast<double>(t);
    for (unsigned m = t + 1U; m >= n_lo; --m) {
      const double pn = delta * p_buf[cur][m - 1U] + dt * p_buf[prv][m - 1U];
      p_buf[prv][m] = pn;
      Wp[m] += ct * pn;
    }
    for (unsigned m = 0U; m < n_lo; ++m) p_buf[prv][m] = 0.0;
    cur = prv;
  }
}

/** Factorized O(L^2) 1D Hermite-shift-polynomial gradient for orders 7..11.
 *
 * Replaces the O(L^6) 3D CoulombAuxiliary<double, L+1> + Dual3 tensor
 * contraction with three 1D shift-polynomial projections and 1D Hankel moment
 * dots, shrinking per-thread stack by ~8x while computing all independent
 * atomic center responses in one pass for full-range and range-separated
 * operators. Exact work counters and invalid-range sentinels are preserved. */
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
  const double ab_diff[3] = {
      positions[0].x - positions[1].x,
      positions[0].y - positions[1].y,
      positions[0].z - positions[1].z,
  };
  const double ab_r2 = ab_diff[0] * ab_diff[0] + ab_diff[1] * ab_diff[1] + ab_diff[2] * ab_diff[2];
  const double cd_diff[3] = {
      positions[2].x - positions[3].x,
      positions[2].y - positions[3].y,
      positions[2].z - positions[3].z,
  };
  const double cd_r2 = cd_diff[0] * cd_diff[0] + cd_diff[1] * cd_diff[1] + cd_diff[2] * cd_diff[2];
  const unsigned L1[3] = {
      angular[0].x + angular[1].x,
      angular[0].y + angular[1].y,
      angular[0].z + angular[1].z,
  };
  const unsigned L2[3] = {
      angular[2].x + angular[3].x,
      angular[2].y + angular[3].y,
      angular[2].z + angular[3].z,
  };
  const unsigned L_axis[3] = {L1[0] + L2[0], L1[1] + L2[1], L1[2] + L2[2]};
  constexpr unsigned MaxPairOrder = 2U * kMaximumAngularMomentum;

  for (auto first = batch.shell_primitive_offsets[shells[0]];
       first < batch.shell_primitive_offsets[shells[0] + 1]; ++first) {
    const double alpha = batch.primitive_exponents[first];
    const double ca = ao_coefficient * batch.primitive_coefficients[first];
    for (auto second = batch.shell_primitive_offsets[shells[1]];
         second < batch.shell_primitive_offsets[shells[1] + 1]; ++second) {
      const double beta = batch.primitive_exponents[second];
      const double p = alpha + beta;
      const double inv_p = 1.0 / p;
      const double alpha_scale = alpha * inv_p;
      const double beta_scale = beta * inv_p;
      const double mu = alpha * beta_scale;
      const double inv_2p = 0.5 * inv_p;
      const double bra_decay = exp(-mu * ab_r2);
      const double bra_coeff =
          ca * batch.primitive_coefficients[second] * bra_decay * 34.986836655249725694 * inv_p;
      const Vec3<double> first_product = product_center(alpha, positions[0], beta, positions[1]);
      const double dshift_a = alpha_scale - 1.0;
      const double dshift_b = alpha_scale;
      double E1[3][MaxPairOrder + 1];
      double dE1[3][MaxPairOrder + 1];
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
      for (int axis = 0; axis < 3; ++axis) {
        build_direct_pair_md_1d<MaxPairOrder>(
            angular_axis(angular[0], axis), angular_axis(angular[1], axis),
            vec_axis(first_product, axis) - vec_axis(positions[0], axis),
            vec_axis(first_product, axis) - vec_axis(positions[1], axis),
            dshift_a, dshift_b, inv_2p, E1[axis], dE1[axis]);
      }
      if (work) atomicAdd(&work->bra_preparations, 1ULL);

      for (auto third = batch.shell_primitive_offsets[shells[2]];
           third < batch.shell_primitive_offsets[shells[2] + 1]; ++third) {
        const double gamma = batch.primitive_exponents[third];
        const double cc = bra_coeff * batch.primitive_coefficients[third];
        for (auto fourth = batch.shell_primitive_offsets[shells[3]];
             fourth < batch.shell_primitive_offsets[shells[3] + 1]; ++fourth) {
          const double delta = batch.primitive_exponents[fourth];
          const double q = gamma + delta;
          const double inv_q = 1.0 / q;
          const double gamma_scale = gamma * inv_q;
          const double delta_scale = delta * inv_q;
          const double nu = gamma * delta_scale;
          const double inv_2q = 0.5 * inv_q;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
          const double inv_sqrt_pq = rsqrt(p + q);
#else
          const double inv_sqrt_pq = 1.0 / sqrt(p + q);
#endif
          const double rho = p * q * (inv_sqrt_pq * inv_sqrt_pq);
          const Vec3<double> second_product = product_center(gamma, positions[2], delta, positions[3]);
          const double diff[3] = {
              first_product.x - second_product.x,
              first_product.y - second_product.y,
              first_product.z - second_product.z,
          };
          const double T = rho * (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]);
          double moments[AngularOrder + 2];
          if (range == generativeqc::integrals::CoulombRange::Full) {
            boys_values<AngularOrder + 1U>(T, moments);
          } else if (!generativeqc::integrals::bounded_range_moments<AngularOrder + 1U>(
                         AngularOrder + 1U, T, rho, range, omega, moments)) {
            for (unsigned center = 0U; center + 1U < centers; ++center)
              for (unsigned axis = 0U; axis < 3U; ++axis)
                result.center[center][axis] = kInvalidDirectSharedResponse;
            return result;
          }
          if (work) {
            atomicAdd(&work->ket_preparations, 1ULL);
            atomicAdd(&work->coulomb_preparations, 1ULL);
          }
          double r0[AngularOrder + 2];
          double scale = 1.0;
          const double neg_two_rho = -2.0 * rho;
          for (unsigned n = 0U; n <= AngularOrder + 1U; ++n) {
            r0[n] = scale * moments[n];
            scale *= neg_two_rho;
          }

          const double dshift_c = gamma_scale - 1.0;
          const double dshift_d = gamma_scale;
          double W[3][AngularOrder + 1];
          double dW1[3][AngularOrder + 1];
          double dW2[3][AngularOrder + 1];
          double Wp[3][AngularOrder + 2];
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
          for (int axis = 0; axis < 3; ++axis) {
            double E2[MaxPairOrder + 1];
            double dE2[MaxPairOrder + 1];
            build_direct_pair_md_1d<MaxPairOrder>(
                angular_axis(angular[2], axis), angular_axis(angular[3], axis),
                vec_axis(second_product, axis) - vec_axis(positions[2], axis),
                vec_axis(second_product, axis) - vec_axis(positions[3], axis),
                dshift_c, dshift_d, inv_2q, E2, dE2);
            project_direct_axis_shift_polynomials<AngularOrder, MaxPairOrder, MaxPairOrder>(
                L1[axis], L2[axis], E1[axis], dE1[axis], E2, dE2, diff[axis],
                W[axis], dW1[axis], dW2[axis], Wp[axis]);
          }

          double value = 0.0;
          double d_bra[3]{}, d_ket[3]{}, d_pq[3]{};
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
          for (unsigned axis = 0U; axis < 3U; ++axis) {
            const unsigned o1 = (axis == 0U) ? 1U : 0U;
            const unsigned o2 = (axis == 2U) ? 1U : 2U;
            const unsigned La = L_axis[axis];
            const unsigned Lo1 = L_axis[o1];
            const unsigned Lo2 = L_axis[o2];
            const unsigned Lother = Lo1 + Lo2;
            double Wother[AngularOrder + 1];
            if (Lo1 == 0U) {
              const double w0 = W[o1][0];
              for (unsigned j = 0U; j <= Lo2; ++j) Wother[j] = w0 * W[o2][j];
            } else if (Lo2 == 0U) {
              const double w0 = W[o2][0];
              for (unsigned i = 0U; i <= Lo1; ++i) Wother[i] = W[o1][i] * w0;
            } else {
              for (unsigned m = 0U; m <= Lother; ++m) Wother[m] = 0.0;
              for (unsigned i = 0U; i <= Lo1; ++i) {
                const double w1 = W[o1][i];
                for (unsigned j = 0U; j <= Lo2; ++j) Wother[i + j] += w1 * W[o2][j];
              }
            }
            double val_acc = 0.0, bra_acc = 0.0, ket_acc = 0.0, pq_acc = 0.0;
            for (unsigned k = 0U; k <= La + 1U; ++k) {
              double gk = 0.0;
              const double* rk = r0 + k;
              for (unsigned m = 0U; m <= Lother; ++m) gk += Wother[m] * rk[m];
              pq_acc += Wp[axis][k] * gk;
              if (k <= La) {
                if (axis == 0U) val_acc += W[0][k] * gk;
                bra_acc += dW1[axis][k] * gk;
                ket_acc += dW2[axis][k] * gk;
              }
            }
            if (axis == 0U) value = val_acc;
            d_bra[axis] = bra_acc;
            d_ket[axis] = ket_acc;
            d_pq[axis] = pq_acc;
          }

          const double ket_decay = exp(-nu * cd_r2);
          const double prefactor =
              cc * batch.primitive_coefficients[fourth] * ket_decay * inv_q * inv_sqrt_pq;
          double R_bra[3], R_ket[3], R_pq[3];
          for (unsigned axis = 0U; axis < 3U; ++axis) {
            R_bra[axis] = prefactor * (d_bra[axis] - 2.0 * mu * ab_diff[axis] * value);
            R_ket[axis] = prefactor * (d_ket[axis] - 2.0 * nu * cd_diff[axis] * value);
            R_pq[axis] = prefactor * d_pq[axis];
          }

          for (unsigned center = 0U; center + 1U < centers; ++center) {
            const auto atom = unique_atoms[center];
            const double first_response = double(atoms[0] == atom) - double(atoms[1] == atom);
            const double second_response = double(atoms[2] == atom) - double(atoms[3] == atom);
            const double product_response =
                alpha_scale * double(atoms[0] == atom) + beta_scale * double(atoms[1] == atom) -
                gamma_scale * double(atoms[2] == atom) - delta_scale * double(atoms[3] == atom);
            for (unsigned axis = 0U; axis < 3U; ++axis) {
              result.center[center][axis] +=
                  first_response * R_bra[axis] +
                  second_response * R_ket[axis] +
                  product_response * R_pq[axis];
            }
            if (work) atomicAdd(&work->component_contractions, 1ULL);
          }
        }
      }
    }
  }
  if (work) atomicAdd(&work->published_components, 1ULL);
  return result;
}

/** Bra Hermite responses paired with 1D shift polynomials and 10 radial
 * moments (replacing the 715-double 3D CoulombAuxiliary<9>). */
struct MaterializedDirectPairDerivativeRecurrence {
  using Pair = DirectRelativePairDerivativeRecurrence::Pair;
  Pair bra[3], ket[3];
  double radial_moments[10];
  double shift_poly[3][10][10];
  Vec3<double> first_product;
  double p, q, primitive_prefactor, coefficients[4], product_scales[4], response_scales[3][3];
};
static_assert(sizeof(MaterializedDirectPairDerivativeRecurrence) <= (32U << 10));

/** Contract all nine order-8 relative-pair nuclear responses in O(L^2) via 1D
 * shift-polynomial projections and adjoint Hankel contraction, keeping live
 * thread-local state compact in registers. */
__device__ inline void contract_materialized_1d_relative_response_basis(
    const Angular& first, const Angular& second, const Angular& third, const Angular& fourth,
    const MaterializedDirectPairDerivativeRecurrence& shared, double (&responses)[3][3]) {
  unsigned deg[3];
  double p_val[3][9];
  // Pass 1: build only the three primal 1D shift polynomials p_val[axis][0..L].
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    const unsigned a = angular_axis(first, axis);
    const unsigned b = angular_axis(second, axis);
    const unsigned c = angular_axis(third, axis);
    const unsigned d = angular_axis(fourth, axis);
    const unsigned bra_max = a + b;
    const unsigned ket_max = c + d;
    const unsigned total = bra_max + ket_max;
    deg[axis] = total;
    if (total == 0U) {
      p_val[axis][0] = shared.bra[axis].at(0U, 0U, 0U).value *
                       shared.ket[axis].at(0U, 0U, 0U).value;
      continue;
    }
    double wv[9];
    for (unsigned s = 0U; s <= total; ++s) wv[s] = 0.0;
    for (unsigned t = 0U; t <= bra_max; ++t) {
      const double lv = shared.bra[axis].at(a, b, t).value;
      for (unsigned tau = 0U; tau <= ket_max; ++tau) {
        const double prod = lv * shared.ket[axis].at(c, d, tau).value;
        wv[t + tau] = (tau & 1U) ? (wv[t + tau] - prod) : (wv[t + tau] + prod);
      }
    }
    p_val[axis][0] = wv[0];
    for (unsigned k = 1U; k <= total; ++k) p_val[axis][k] = 0.0;
    const auto& sp = shared.shift_poly[axis];
    for (unsigned s = 1U; s <= total; ++s) {
      const unsigned lo = (s + 1U) >> 1U;
      const double vs = wv[s];
      for (unsigned k = lo; k <= s; ++k) p_val[axis][k] += vs * sp[s][k];
    }
  }
  const unsigned lx = deg[0], ly = deg[1], lz = deg[2];
  const unsigned lxy = lx + ly;
  // Adjoint helper: given Hankel vector H[0..total+1], transform by S^T into
  // T[s] = sum_{k=ceil(s/2)}^s S_s[k] * H[k] and contract directly against
  // bra/ket Dual Hermite values for all three responses along `axis`.
  const auto accumulate_axis = [&](unsigned axis, unsigned a, unsigned b, unsigned c, unsigned d,
                                   const double* h) {
    const unsigned bra_max = a + b, ket_max = c + d, total = bra_max + ket_max;
    const auto& sp = shared.shift_poly[axis];
    double tvec[10];
    tvec[0] = h[0];
    for (unsigned s = 1U; s <= total + 1U; ++s) {
      const unsigned lo = (s + 1U) >> 1U;
      double acc = 0.0;
      for (unsigned k = lo; k <= s; ++k) acc += sp[s][k] * h[k];
      tvec[s] = acc;
    }
    double r_bra = 0.0, r_ket = 0.0, r_pq = 0.0;
    for (unsigned t = 0U; t <= bra_max; ++t) {
      const auto left = shared.bra[axis].at(a, b, t);
      for (unsigned tau = 0U; tau <= ket_max; ++tau) {
        const auto right = shared.ket[axis].at(c, d, tau);
        const double rv = (tau & 1U) ? -right.value : right.value;
        const double rd = (tau & 1U) ? -right.derivative : right.derivative;
        const double ts = tvec[t + tau];
        const double tsp1 = tvec[t + tau + 1U];
        r_bra += (left.derivative * rv) * ts;
        r_ket += (left.value * rd) * ts;
        r_pq += (left.value * rv) * tsp1;
      }
    }
    responses[0][axis] = r_bra;
    responses[1][axis] = r_ket;
    responses[2][axis] = r_pq;
  };
  // Stage 1: Gz[m] = sum_{k=0}^{lz} p_val[2][k] * B[m + k], m = 0..lx+ly+1.
  double gz[10];
  for (unsigned m = 0U; m <= lxy + 1U; ++m) {
    double acc = 0.0;
    for (unsigned k = 0U; k <= lz; ++k) acc += p_val[2][k] * shared.radial_moments[m + k];
    gz[m] = acc;
  }
  double hvec[10];
  // Axis 0 (X): H[i] = sum_{j=0}^{ly} p_val[1][j] * Gz[i + j], i = 0..lx+1.
  for (unsigned i = 0U; i <= lx + 1U; ++i) {
    double acc = 0.0;
    for (unsigned j = 0U; j <= ly; ++j) acc += p_val[1][j] * gz[i + j];
    hvec[i] = acc;
  }
  accumulate_axis(0U, first.x, second.x, third.x, fourth.x, hvec);
  // Axis 1 (Y): H[j] = sum_{i=0}^{lx} p_val[0][i] * Gz[i + j], j = 0..ly+1.
  for (unsigned j = 0U; j <= ly + 1U; ++j) {
    double acc = 0.0;
    for (unsigned i = 0U; i <= lx; ++i) acc += p_val[0][i] * gz[i + j];
    hvec[j] = acc;
  }
  accumulate_axis(1U, first.y, second.y, third.y, fourth.y, hvec);
  // Axis 2 (Z): reuse gz for Wxy = p_val[0] * p_val[1], then H[k] = sum_m Wxy[m] * B[m + k].
  for (unsigned m = 0U; m <= lxy; ++m) gz[m] = 0.0;
  for (unsigned i = 0U; i <= lx; ++i) {
    const double px = p_val[0][i];
    for (unsigned j = 0U; j <= ly; ++j) gz[i + j] += px * p_val[1][j];
  }
  for (unsigned k = 0U; k <= lz + 1U; ++k) {
    double acc = 0.0;
    for (unsigned m = 0U; m <= lxy; ++m) acc += gz[m] * shared.radial_moments[m + k];
    hvec[k] = acc;
  }
  accumulate_axis(2U, first.z, second.z, third.z, fourth.z, hvec);
}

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
        const double delta =
            vec_axis(shared.first_product, threadIdx.x) - vec_axis(cached.product_center, threadIdx.x);
        prepare_materialized_shift_poly<9U>(delta, shared.shift_poly[threadIdx.x]);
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
        const double rho = (shared.p * shared.q) * (inv_sqrt_pq * inv_sqrt_pq);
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
        seed_materialized_radial_moments<9U, double>(
            rho, shared.first_product, cached.product_center,
            generativeqc::integrals::CoulombRange::Full, 0.0, shared.radial_moments);
        if (work) {
          atomicAdd(&work->coulomb_preparations, 1ULL);
          atomicAdd(&work->ket_preparations, 1ULL);
        }
      }
      __syncthreads();
      const double primitive_prefactor = shared.primitive_prefactor;
      for (unsigned slot = 0; slot < Slots; ++slot) {
          if (!admitted[slot]) continue;
          double responses[3][3]{};
          contract_materialized_1d_relative_response_basis(ao_angular[slot][0], ao_angular[slot][1],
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
