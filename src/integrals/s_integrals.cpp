#include "integrals/s_integrals.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "generated_eri_cpu.hpp"
#include "generated_nuclear_repulsion.hpp"
#include "generated_one_electron_st_cpu.hpp"
#include "integrals/cross_overlap_registration.hpp"
#include "integrals/ecp.hpp"
#include "integrals/ecp_cuda.hpp"
#include "integrals/eri_symmetry.hpp"
#include "integrals/external_electrostatics.hpp"
#include "integrals/generated_scalar_ad.hpp"
#include "integrals/range_moments.hpp"
#include "integrals/s_integrals_internal.hpp"
#include "integrals/web_eri_scratch.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/raw_source.hpp"
#include "runtime/web_threads.hpp"
#ifdef __EMSCRIPTEN__
#include "runtime/df_progress_trace.hpp"
#endif

namespace generativeqc::integrals {
using namespace detail;

namespace {
std::vector<Jet> boys_values(unsigned maximum_order, const Jet& argument) {
  // A positive series avoids cancellation near T=0 and unstable upward
  // recurrence when the requested order exceeds T. Include F_(n+1) so
  // nuclear derivatives use the exact identity even at coincident centers.
  const double t = argument.value;
  std::vector<double> scalar(maximum_order + 2);
  const double exponential = std::exp(-t);
  if (t < static_cast<double>(maximum_order) + 16.0) {
    for (unsigned n = 0; n < scalar.size(); ++n) {
      double term = 1.0 / (2.0 * n + 1.0);
      double sum = term;
      for (unsigned k = 1; k < 512; ++k) {
        term *= 2.0 * t / (2.0 * n + 2.0 * k + 1.0);
        sum += term;
        if (term <= sum * 2.0e-16) break;
      }
      scalar[n] = exponential * sum;
    }
  } else {
    scalar[0] = 0.5 * std::sqrt(std::numbers::pi / t) * std::erf(std::sqrt(t));
    for (unsigned n = 1; n < scalar.size(); ++n)
      scalar[n] = ((2.0 * n - 1.0) * scalar[n - 1] - exponential) / (2.0 * t);
  }
  std::vector<Jet> values(maximum_order + 1, Jet(0.0, argument.derivative.size()));
  for (unsigned n = 0; n <= maximum_order; ++n) {
    values[n].value = scalar[n];
    for (std::size_t coordinate = 0; coordinate < argument.derivative.size(); ++coordinate)
      values[n].derivative[coordinate] =
          generated_scalar_ad::moment_tangent(scalar[n + 1], argument.derivative[coordinate]);
  }
  return values;
}

}  // namespace

namespace detail {
HermiteCoefficients fill_hermite(unsigned maximum_i, unsigned maximum_j, const Jet& product,
                                 const Jet& center_a, const Jet& center_b, double alpha,
                                 double beta) {
  HermiteCoefficients coefficients;
  const unsigned idim = maximum_i + 1;
  coefficients.jdim = maximum_j + 1;
  coefficients.tdim = maximum_i + maximum_j + 2;
  coefficients.data.assign(static_cast<std::size_t>(idim) * coefficients.jdim * coefficients.tdim,
                           Jet(0.0, center_a.derivative.size()));

  const double p = alpha + beta;
  const double mu = alpha * beta / p;
  const Jet ab = center_a - center_b;
  coefficients.at(0, 0, 0) = exp(-mu * ab * ab);
  const Jet pa = product - center_a;
  const Jet pb = product - center_b;
  const double inverse_two_p = 0.5 / p;

  for (unsigned i = 0; i <= maximum_i; ++i) {
    for (unsigned j = 0; j <= maximum_j; ++j) {
      if (i == 0 && j == 0) continue;
      if (i > 0) {
        coefficients.at(i, j, 0) = pa * coefficients.at(i - 1, j, 0) + coefficients.at(i - 1, j, 1);
      } else {
        coefficients.at(i, j, 0) = pb * coefficients.at(i, j - 1, 0) + coefficients.at(i, j - 1, 1);
      }
      for (unsigned t = 1; t <= i + j; ++t) {
        if (i > 0) {
          coefficients.at(i, j, t) = pa * coefficients.at(i - 1, j, t) +
                                     inverse_two_p * coefficients.at(i - 1, j, t - 1) +
                                     static_cast<double>(t + 1) * coefficients.at(i - 1, j, t + 1);
        } else {
          coefficients.at(i, j, t) = pb * coefficients.at(i, j - 1, t) +
                                     inverse_two_p * coefficients.at(i, j - 1, t - 1) +
                                     static_cast<double>(t + 1) * coefficients.at(i, j - 1, t + 1);
        }
      }
    }
  }
  return coefficients;
}

}  // namespace detail

namespace {
CoulombAuxiliary fill_coulomb_recurrence(unsigned maximum_angular, double exponent,
                                         const Vec3& product, const Vec3& center,
                                         const std::vector<Jet>& radial) {
  if (radial.size() != static_cast<std::size_t>(maximum_angular) + 1)
    throw std::invalid_argument("Coulomb radial moment count does not match angular order");
  CoulombAuxiliary auxiliary;
  auxiliary.dim = maximum_angular + 1;
  const std::size_t size =
      static_cast<std::size_t>(auxiliary.dim) * auxiliary.dim * auxiliary.dim * auxiliary.dim;
  auxiliary.data.assign(size, Jet(0.0, radial.front().derivative.size()));

  const Vec3 pc{product[0] - center[0], product[1] - center[1], product[2] - center[2]};
  double factor = 1.0;
  for (unsigned n = 0; n <= maximum_angular; ++n) {
    auxiliary.at(n, 0, 0, 0) = factor * radial[n];
    factor *= -2.0 * exponent;
  }

  for (unsigned v = 1; v <= maximum_angular; ++v) {
    for (unsigned n = 0; n + v <= maximum_angular; ++n) {
      Jet value = pc[2] * auxiliary.at(n + 1, 0, 0, v - 1);
      if (v > 1) value = value + static_cast<double>(v - 1) * auxiliary.at(n + 1, 0, 0, v - 2);
      auxiliary.at(n, 0, 0, v) = std::move(value);
    }
  }
  for (unsigned v = 0; v <= maximum_angular; ++v) {
    for (unsigned u = 1; u + v <= maximum_angular; ++u) {
      for (unsigned n = 0; n + u + v <= maximum_angular; ++n) {
        Jet value = pc[1] * auxiliary.at(n + 1, 0, u - 1, v);
        if (u > 1) value = value + static_cast<double>(u - 1) * auxiliary.at(n + 1, 0, u - 2, v);
        auxiliary.at(n, 0, u, v) = std::move(value);
      }
    }
  }
  for (unsigned v = 0; v <= maximum_angular; ++v) {
    for (unsigned u = 0; u + v <= maximum_angular; ++u) {
      for (unsigned t = 1; t + u + v <= maximum_angular; ++t) {
        for (unsigned n = 0; n + t + u + v <= maximum_angular; ++n) {
          Jet value = pc[0] * auxiliary.at(n + 1, t - 1, u, v);
          if (t > 1) value = value + static_cast<double>(t - 1) * auxiliary.at(n + 1, t - 2, u, v);
          auxiliary.at(n, t, u, v) = std::move(value);
        }
      }
    }
  }
  return auxiliary;
}

}  // namespace

namespace detail {
CoulombAuxiliary fill_coulomb(unsigned maximum_angular, double exponent, const Vec3& product,
                              const Vec3& center, double omega) {
  if (omega == 0.0) {
    return fill_coulomb_recurrence(
        maximum_angular, exponent, product, center,
        boys_values(maximum_angular, exponent * distance_squared(product, center)));
  }
  // Long-range erf(omega * r) / r scales the Boys argument by tau = omega^2 / (rho + omega^2)
  // and multiplies radial order n by tau^(n + 1/2), preserving exact McMurchie-Davidson
  // recurrences and Jet nuclear derivatives for arbitrary angular momentum.
  // Compute scale0 = sqrt(tau) via std::hypot so extreme finite omega neither overflows
  // omega * omega nor underflows prematurely when omega^2 is subnormal.
  const double scale0 = omega / std::hypot(omega, std::sqrt(exponent));
  const double tau = scale0 * scale0;
  std::vector<Jet> radial =
      boys_values(maximum_angular, (exponent * tau) * distance_squared(product, center));
  double scale = scale0;
  for (unsigned n = 0; n <= maximum_angular; ++n) {
    radial[n] = scale * radial[n];
    scale *= tau;
  }
  return fill_coulomb_recurrence(maximum_angular, exponent, product, center, radial);
}

CoulombAuxiliary fill_f12_geminal(unsigned maximum_angular, double exponent, const Vec3& product,
                                  const Vec3& center, GeminalProduct op, const FittedSlater& left,
                                  const FittedSlater& right) {
  constexpr unsigned kMaxGeminalOrder = 24;
  const std::size_t ncoord = product[0].derivative.size();
  const bool has_derivative = ncoord > 0;
  const unsigned needed_order = maximum_angular + (has_derivative ? 1U : 0U);
  if (needed_order > kMaxGeminalOrder) {
    throw std::invalid_argument("F12 geminal angular order exceeds supported moment bound");
  }
  const Jet t_jet = exponent * distance_squared(product, center);
  std::array<double, kMaxGeminalOrder + 1> moments{};
  if (!fitted_geminal_moments<kMaxGeminalOrder>(needed_order, t_jet.value, exponent, op, left,
                                                right, moments.data())) {
    throw std::runtime_error("failed to evaluate fitted Slater geminal radial moments");
  }
  std::vector<Jet> radial;
  radial.reserve(static_cast<std::size_t>(maximum_angular) + 1);
  for (unsigned n = 0; n <= maximum_angular; ++n) {
    Jet entry(moments[n], ncoord);
    if (has_derivative) {
      // Every fitted geminal moment family obeys dM_n/dT = -M_{n+1}.
      const double slope = -moments[n + 1];
      for (std::size_t k = 0; k < ncoord; ++k) {
        entry.derivative[k] = slope * t_jet.derivative[k];
      }
    }
    radial.push_back(std::move(entry));
  }
  return fill_coulomb_recurrence(maximum_angular, exponent, product, center, radial);
}

Jet primitive_f12_eri_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b,
                                double gamma, const Vec3& c,
                                const molecule::CartesianComponent& angular_c, double delta,
                                const Vec3& d, const molecule::CartesianComponent& angular_d,
                                GeminalProduct op, const FittedSlater& left,
                                const FittedSlater& right) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3 product_p = product_center(alpha, a, beta, b);
  const Vec3 product_q = product_center(gamma, c, delta, d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], a[2], b[2], alpha, beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], c[0], d[0], gamma, delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], c[1], d[1], gamma, delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], c[2], d[2], gamma, delta)};
  const unsigned maximum = angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] +
                           angular_b[1] + angular_b[2] + angular_c[0] + angular_c[1] +
                           angular_c[2] + angular_d[0] + angular_d[1] + angular_d[2];
  const CoulombAuxiliary auxiliary =
      fill_f12_geminal(maximum, rho, product_p, product_q, op, left, right);

  Jet value(0.0, a[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        const Jet first = first_coefficients[0].at(angular_a[0], angular_b[0], t) *
                          first_coefficients[1].at(angular_a[1], angular_b[1], u) *
                          first_coefficients[2].at(angular_a[2], angular_b[2], v);
        for (unsigned tau = 0; tau <= angular_c[0] + angular_d[0]; ++tau) {
          for (unsigned nu = 0; nu <= angular_c[1] + angular_d[1]; ++nu) {
            for (unsigned phi = 0; phi <= angular_c[2] + angular_d[2]; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              value = value + sign * first *
                                  second_coefficients[0].at(angular_c[0], angular_d[0], tau) *
                                  second_coefficients[1].at(angular_c[1], angular_d[1], nu) *
                                  second_coefficients[2].at(angular_c[2], angular_d[2], phi) *
                                  auxiliary.at(0, t + tau, u + nu, v + phi);
            }
          }
        }
      }
    }
  }
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q * std::sqrt(p + q));
  return prefactor * value;
}

}  // namespace detail

namespace {
CoulombAuxiliary fill_range_coulomb(unsigned maximum_angular, double exponent, const Vec3& product,
                                    const Vec3& center, CoulombRange range, double omega) {
  if (range == CoulombRange::Full)
    throw std::invalid_argument("range ERI helper requires short- or long-range operator");
  if (product[0].derivative.size() != 0 || center[0].derivative.size() != 0)
    throw std::logic_error("value-only range ERI helper cannot publish nuclear derivatives");
  if (maximum_angular > 13)
    throw std::invalid_argument("range ERI angular order exceeds validated radial moments");

  std::array<double, 14> moments{};
  if (!range_moments(maximum_angular, exponent * distance_squared(product, center).value, exponent,
                     range, omega, moments.data()))
    throw std::invalid_argument("invalid range-separated ERI radial inputs");
  std::vector<Jet> radial;
  radial.reserve(static_cast<std::size_t>(maximum_angular) + 1);
  for (unsigned n = 0; n <= maximum_angular; ++n) radial.emplace_back(moments[n], 0);
  return fill_coulomb_recurrence(maximum_angular, exponent, product, center, radial);
}

// Retained as the structurally independent S/T oracle and the explicit g-shell
// CPU fallback. Production s/p/d/f S/T uses the compiler-owned generated DAG.
Jet reference_overlap_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b) {
  const double p = alpha + beta;
  const Vec3 product = product_center(alpha, a, beta, b);
  Jet result(std::pow(std::numbers::pi / p, 1.5), a[0].derivative.size());
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const HermiteCoefficients coefficients = fill_hermite(
        angular_a[axis], angular_b[axis], product[axis], a[axis], b[axis], alpha, beta);
    result = result * coefficients.at(angular_a[axis], angular_b[axis], 0);
  }
  return result;
}

Jet reference_kinetic_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b) {
  const unsigned total_b = angular_b[0] + angular_b[1] + angular_b[2];
  Jet result = beta * (2.0 * static_cast<double>(total_b) + 3.0) *
               reference_overlap_cartesian(alpha, a, angular_a, beta, b, angular_b);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    molecule::CartesianComponent raised = angular_b;
    raised[axis] += 2;
    result = result -
             2.0 * beta * beta * reference_overlap_cartesian(alpha, a, angular_a, beta, b, raised);
    if (angular_b[axis] >= 2) {
      molecule::CartesianComponent lowered = angular_b;
      lowered[axis] -= 2;
      result = result - 0.5 * static_cast<double>(angular_b[axis] * (angular_b[axis] - 1)) *
                            reference_overlap_cartesian(alpha, a, angular_a, beta, b, lowered);
    }
  }
  return result;
}

unsigned generated_component(const molecule::CartesianComponent& angular) {
  return generated_one_electron_cpu::component_index(angular[0], angular[1], angular[2]);
}

}  // namespace

namespace detail {
ProductionST production_overlap_kinetic_cartesian(double alpha, const Vec3& a,
                                                  const molecule::CartesianComponent& angular_a,
                                                  std::size_t atom_a, double beta, const Vec3& b,
                                                  const molecule::CartesianComponent& angular_b,
                                                  std::size_t atom_b) {
  const unsigned first = generated_component(angular_a);
  const unsigned second = generated_component(angular_b);
  const std::size_t ncoord = a[0].derivative.size();
  if (first >= 20 || second >= 20) {
    return {reference_overlap_cartesian(alpha, a, angular_a, beta, b, angular_b),
            reference_kinetic_cartesian(alpha, a, angular_a, beta, b, angular_b)};
  }
  const auto pair = generated_one_electron_cpu::make_pair(
      alpha, beta, a[0].value, a[1].value, a[2].value, b[0].value, b[1].value, b[2].value);
  const auto values = generated_one_electron_cpu::overlap_kinetic(pair, first, second);
  ProductionST result{Jet(values.overlap, ncoord), Jet(values.kinetic, ncoord)};
  if (ncoord == 0) return result;

  const auto gradient = generated_one_electron_cpu::overlap_kinetic_gradient(pair, first, second);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t ca = 3 * atom_a + axis, cb = 3 * atom_b + axis;
    result.overlap.derivative[ca] += gradient.first[axis];
    result.overlap.derivative[cb] -= gradient.first[axis];
    result.kinetic.derivative[ca] += gradient.second[axis];
    result.kinetic.derivative[cb] -= gradient.second[axis];
  }
  return result;
}

}  // namespace detail

namespace {
double production_overlap_value_cartesian(double alpha, const Vec3& a,
                                          const molecule::CartesianComponent& angular_a,
                                          double beta, const Vec3& b,
                                          const molecule::CartesianComponent& angular_b) {
  const unsigned first = generated_component(angular_a);
  const unsigned second = generated_component(angular_b);
  if (first >= 20 || second >= 20)
    return reference_overlap_cartesian(alpha, a, angular_a, beta, b, angular_b).value;
  const auto pair = generated_one_electron_cpu::make_pair(
      alpha, beta, a[0].value, a[1].value, a[2].value, b[0].value, b[1].value, b[2].value);
  return generated_one_electron_cpu::overlap_kinetic(pair, first, second).overlap;
}

Jet primitive_coulomb_potential_cartesian(double alpha, const Vec3& a,
                                          const molecule::CartesianComponent& angular_a,
                                          double beta, const Vec3& b,
                                          const molecule::CartesianComponent& angular_b,
                                          const Vec3& center) {
  const double p = alpha + beta;
  const Vec3 product = product_center(alpha, a, beta, b);
  std::array<HermiteCoefficients, 3> coefficients{
      fill_hermite(angular_a[0], angular_b[0], product[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product[2], a[2], b[2], alpha, beta)};
  const unsigned maximum =
      angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] + angular_b[1] + angular_b[2];
  const CoulombAuxiliary auxiliary = fill_coulomb(maximum, p, product, center);
  Jet value(0.0, a[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        value = value + coefficients[0].at(angular_a[0], angular_b[0], t) *
                            coefficients[1].at(angular_a[1], angular_b[1], u) *
                            coefficients[2].at(angular_a[2], angular_b[2], v) *
                            auxiliary.at(0, t, u, v);
      }
    }
  }
  return (2.0 * std::numbers::pi / p) * value;
}

Jet primitive_nuclear_attraction_cartesian(double alpha, const Vec3& a,
                                           const molecule::CartesianComponent& angular_a,
                                           double beta, const Vec3& b,
                                           const molecule::CartesianComponent& angular_b,
                                           const std::vector<Vec3>& atoms,
                                           const core::System& system) {
  Jet result(0.0, a[0].derivative.size());
  for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
    result = result - static_cast<double>(system.atoms[atom].ionic_charge()) *
                          primitive_coulomb_potential_cartesian(alpha, a, angular_a, beta, b,
                                                                angular_b, atoms[atom]);
  }
  return result;
}

// Production s/p/d/f V reuses the compiler-owned one-electron DAG.  The
// dynamic-Jet implementation above remains the independent oracle and the
// explicit g-shell fallback.

}  // namespace

namespace detail {
Jet production_nuclear_attraction_cartesian(double alpha, const Vec3& a,
                                            const molecule::CartesianComponent& angular_a,
                                            std::size_t atom_a, double beta, const Vec3& b,
                                            const molecule::CartesianComponent& angular_b,
                                            std::size_t atom_b, const std::vector<Vec3>& atoms,
                                            const core::System& system) {
  const unsigned first = generated_component(angular_a);
  const unsigned second = generated_component(angular_b);
  const std::size_t ncoord = a[0].derivative.size();
  if (first >= 20 || second >= 20)
    return primitive_nuclear_attraction_cartesian(alpha, a, angular_a, beta, b, angular_b, atoms,
                                                  system);

  const auto pair = generated_one_electron_cpu::make_pair(
      alpha, beta, a[0].value, a[1].value, a[2].value, b[0].value, b[1].value, b[2].value);
  Jet result(0.0, ncoord);
  for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
    const Vec3& center = atoms[atom];
    const double charge = static_cast<double>(system.atoms[atom].ionic_charge());
    const double value = generated_one_electron_cpu::attraction(
        pair, first, second, center[0].value, center[1].value, center[2].value);
    // The generated unit-charge V and its derivatives already include -1/r.
    result.value += charge * value;
    if (ncoord == 0) continue;

    const auto gradient = generated_one_electron_cpu::attraction_gradient(
        pair, first, second, center[0].value, center[1].value, center[2].value);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double da = charge * gradient.first[axis];
      const double db = charge * gradient.second[axis];
      result.derivative[3 * atom_a + axis] += da;
      result.derivative[3 * atom_b + axis] += db;
      result.derivative[3 * atom + axis] -= da + db;
    }
  }
  return result;
}

Jet primitive_eri_cartesian(double alpha, const Vec3& a,
                            const molecule::CartesianComponent& angular_a, double beta,
                            const Vec3& b, const molecule::CartesianComponent& angular_b,
                            double gamma, const Vec3& c,
                            const molecule::CartesianComponent& angular_c, double delta,
                            const Vec3& d, const molecule::CartesianComponent& angular_d,
                            double omega) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3 product_p = product_center(alpha, a, beta, b);
  const Vec3 product_q = product_center(gamma, c, delta, d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], a[2], b[2], alpha, beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], c[0], d[0], gamma, delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], c[1], d[1], gamma, delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], c[2], d[2], gamma, delta)};
  const unsigned maximum = angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] +
                           angular_b[1] + angular_b[2] + angular_c[0] + angular_c[1] +
                           angular_c[2] + angular_d[0] + angular_d[1] + angular_d[2];
  const CoulombAuxiliary auxiliary = fill_coulomb(maximum, rho, product_p, product_q, omega);

  Jet value(0.0, a[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        const Jet first = first_coefficients[0].at(angular_a[0], angular_b[0], t) *
                          first_coefficients[1].at(angular_a[1], angular_b[1], u) *
                          first_coefficients[2].at(angular_a[2], angular_b[2], v);
        for (unsigned tau = 0; tau <= angular_c[0] + angular_d[0]; ++tau) {
          for (unsigned nu = 0; nu <= angular_c[1] + angular_d[1]; ++nu) {
            for (unsigned phi = 0; phi <= angular_c[2] + angular_d[2]; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              value = value + sign * first *
                                  second_coefficients[0].at(angular_c[0], angular_d[0], tau) *
                                  second_coefficients[1].at(angular_c[1], angular_d[1], nu) *
                                  second_coefficients[2].at(angular_c[2], angular_d[2], phi) *
                                  auxiliary.at(0, t + tau, u + nu, v + phi);
            }
          }
        }
      }
    }
  }
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q * std::sqrt(p + q));
  return prefactor * value;
}

// Values-only ERIs use the same scalar mathematical DAG as the generated
// CUDA shell-class kernels. Keep the dynamic recurrence above independent for
// derivative execution, unsupported angular momenta, and RawSource validation.

}  // namespace detail

namespace {
Jet production_eri_cartesian(double alpha, const Vec3& a,
                             const molecule::CartesianComponent& angular_a, double beta,
                             const Vec3& b, const molecule::CartesianComponent& angular_b,
                             double gamma, const Vec3& c,
                             const molecule::CartesianComponent& angular_c, double delta,
                             const Vec3& d, const molecule::CartesianComponent& angular_d) {
  const unsigned components[4]{
      generated_eri_cpu::component_index(angular_a[0], angular_a[1], angular_a[2]),
      generated_eri_cpu::component_index(angular_b[0], angular_b[1], angular_b[2]),
      generated_eri_cpu::component_index(angular_c[0], angular_c[1], angular_c[2]),
      generated_eri_cpu::component_index(angular_d[0], angular_d[1], angular_d[2])};
  if (a[0].derivative.empty() && components[0] < 10 && components[1] < 10 && components[2] < 10 &&
      components[3] < 10) {
    const double exponents[4]{alpha, beta, gamma, delta};
    const double centers[4][3]{{a[0].value, a[1].value, a[2].value},
                               {b[0].value, b[1].value, b[2].value},
                               {c[0].value, c[1].value, c[2].value},
                               {d[0].value, d[1].value, d[2].value}};
    return Jet(generated_eri_cpu::primitive(exponents, centers, components), 0);
  }
  return primitive_eri_cartesian(alpha, a, angular_a, beta, b, angular_b, gamma, c, angular_c,
                                 delta, d, angular_d);
}

double primitive_range_eri_cartesian(double alpha, const Vec3& a,
                                     const molecule::CartesianComponent& angular_a, double beta,
                                     const Vec3& b, const molecule::CartesianComponent& angular_b,
                                     double gamma, const Vec3& c,
                                     const molecule::CartesianComponent& angular_c, double delta,
                                     const Vec3& d, const molecule::CartesianComponent& angular_d,
                                     CoulombRange range, double omega) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3 product_p = product_center(alpha, a, beta, b);
  const Vec3 product_q = product_center(gamma, c, delta, d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], a[2], b[2], alpha, beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], c[0], d[0], gamma, delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], c[1], d[1], gamma, delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], c[2], d[2], gamma, delta)};
  const unsigned maximum = angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] +
                           angular_b[1] + angular_b[2] + angular_c[0] + angular_c[1] +
                           angular_c[2] + angular_d[0] + angular_d[1] + angular_d[2];
  const CoulombAuxiliary auxiliary =
      fill_range_coulomb(maximum, rho, product_p, product_q, range, omega);

  Jet value(0.0, 0);
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        const Jet first = first_coefficients[0].at(angular_a[0], angular_b[0], t) *
                          first_coefficients[1].at(angular_a[1], angular_b[1], u) *
                          first_coefficients[2].at(angular_a[2], angular_b[2], v);
        for (unsigned tau = 0; tau <= angular_c[0] + angular_d[0]; ++tau) {
          for (unsigned nu = 0; nu <= angular_c[1] + angular_d[1]; ++nu) {
            for (unsigned phi = 0; phi <= angular_c[2] + angular_d[2]; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              value = value + sign * first *
                                  second_coefficients[0].at(angular_c[0], angular_d[0], tau) *
                                  second_coefficients[1].at(angular_c[1], angular_d[1], nu) *
                                  second_coefficients[2].at(angular_c[2], angular_d[2], phi) *
                                  auxiliary.at(0, t + tau, u + nu, v + phi);
            }
          }
        }
      }
    }
  }
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q * std::sqrt(p + q));
  return prefactor * value.value;
}

struct AoView {
  const core::Shell* shell{};
  molecule::CartesianComponent angular{};
  unsigned eri_component_index{};
  double component_normalization{};
};

std::vector<AoView> expand_cartesian_aos(const core::System& system) {
  std::vector<AoView> aos;
  aos.reserve(molecule::cartesian_ao_count(system));
  for (const core::Shell& shell : system.shells) {
    for (const molecule::CartesianComponent& component :
         molecule::cartesian_components(shell.angular_momentum)) {
      aos.push_back({&shell, component,
                     generated_eri_cpu::component_index(component[0], component[1], component[2]),
                     molecule::cartesian_component_normalization(component)});
    }
  }
  return aos;
}

struct GlobalExpansionTerm {
  std::size_t cartesian_ao{};
  double coefficient{};
};

using GlobalAoExpansion = std::vector<GlobalExpansionTerm>;

std::vector<GlobalAoExpansion> spherical_expansions(
    const core::System& system, std::vector<std::size_t>* shell_offsets = nullptr) {
  std::vector<GlobalAoExpansion> expansions;
  expansions.reserve(molecule::ao_count(system));
  if (shell_offsets != nullptr) {
    shell_offsets->clear();
    shell_offsets->reserve(system.shells.size() + 1);
    shell_offsets->push_back(0);
  }
  std::size_t cartesian_offset = 0;
  for (const core::Shell& shell : system.shells) {
    const std::vector<molecule::CartesianComponent> components =
        molecule::cartesian_components(shell.angular_momentum);
    for (const molecule::AoExpansion& shell_expansion :
         molecule::ao_expansions(shell.angular_momentum, GENERATIVEQC_BASIS_SPHERICAL)) {
      GlobalAoExpansion expansion;
      expansion.reserve(shell_expansion.size());
      for (const molecule::CartesianExpansionTerm& term : shell_expansion) {
        const auto component = std::find(components.begin(), components.end(), term.component);
        if (component == components.end()) {
          throw std::logic_error("spherical expansion references an unknown Cartesian AO");
        }
        expansion.push_back(
            {cartesian_offset + static_cast<std::size_t>(component - components.begin()),
             term.coefficient});
      }
      expansions.push_back(std::move(expansion));
    }
    cartesian_offset += components.size();
    if (shell_offsets != nullptr) shell_offsets->push_back(expansions.size());
  }
  return expansions;
}

std::vector<GlobalAoExpansion> public_ao_expansions(const core::System& system) {
  if (system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL) {
    return spherical_expansions(system);
  }
  std::vector<GlobalAoExpansion> expansions;
  const std::size_t count = molecule::cartesian_ao_count(system);
  expansions.reserve(count);
  for (std::size_t ao = 0; ao < count; ++ao) {
    expansions.push_back({{ao, 1.0}});
  }
  return expansions;
}

std::size_t eri_index(std::size_t i, std::size_t j, std::size_t k, std::size_t l, std::size_t n) {
  return ((i * n + j) * n + k) * n + l;
}

template <typename Value>
void store_eri_symmetry(std::vector<Value>& eri, std::size_t n,
                        const std::array<std::size_t, 4>& indices, const Value& value) {
  for (const auto& permutation : eri_permutations(indices))
    eri[eri_index(permutation[0], permutation[1], permutation[2], permutation[3], n)] = value;
}

struct ValueEriComponent {
  std::array<std::size_t, 4> indices{};
  unsigned record{};
  double normalization{};
  double value{};
};

// Only scheduling/storage lives here. Product geometry, Boys values and every
// Cartesian component are lowered from the same compiler-owned scalar DAG.
// A dddd quartet has at most 6^4 components, independent of molecular size.
using ValueEriComponents = std::array<ValueEriComponent, 6 * 6 * 6 * 6>;

template <class Publish>
void for_each_shell_orbit(const std::vector<std::size_t>& offsets,
                          const std::array<std::size_t, 4>& shells, const Publish& publish) {
  const auto [si, sj, sk, sl] = shells;
  const bool same_pair = si == sk && sj == sl;
  for (std::size_t first = offsets[si]; first < offsets[si + 1]; ++first)
    for (std::size_t second = offsets[sj]; second < offsets[sj + 1]; ++second) {
      if (si == sj && second > first) continue;
      for (std::size_t third = offsets[sk]; third < offsets[sk + 1]; ++third)
        for (std::size_t fourth = offsets[sl]; fourth < offsets[sl + 1]; ++fourth) {
          if (sk == sl && fourth > third) continue;
          if (same_pair && (first < third || (first == third && second < fourth))) continue;
          publish(std::array{first, second, third, fourth});
        }
    }
}

std::size_t prepare_value_eri_components(const std::vector<AoView>& aos,
                                         const std::vector<std::size_t>& offsets,
                                         const std::array<std::size_t, 4>& shells,
                                         ValueEriComponents& components) {
  const auto [si, sj, sk, sl] = shells;
  const bool same_pair = si == sk && sj == sl;
  std::size_t count = 0;
  for (std::size_t i = offsets[si]; i < offsets[si + 1]; ++i) {
    for (std::size_t j = offsets[sj]; j < offsets[sj + 1]; ++j) {
      if (si == sj && j > i) continue;
      for (std::size_t k = offsets[sk]; k < offsets[sk + 1]; ++k) {
        for (std::size_t l = offsets[sl]; l < offsets[sl + 1]; ++l) {
          if (sk == sl && l > k) continue;
          if (same_pair && i * (i + 1) / 2 + j < k * (k + 1) / 2 + l) continue;
          const std::array<std::size_t, 4> indices{i, j, k, l};
          unsigned component_indices[4];
          for (unsigned slot = 0; slot < 4; ++slot) {
            component_indices[slot] = aos[indices[slot]].eri_component_index;
          }
          const double normalization =
              aos[i].component_normalization * aos[j].component_normalization *
              aos[k].component_normalization * aos[l].component_normalization;
          components[count++] = {indices, generated_eri_cpu::component_record(component_indices),
                                 normalization, 0.0};
        }
      }
    }
  }
  return count;
}

std::size_t build_value_eri_shell_quartet(const core::System& system,
                                          const std::vector<AoView>& aos,
                                          const std::vector<std::size_t>& offsets,
                                          const std::array<std::size_t, 4>& shell_indices,
                                          ValueEriComponents& components) {
  const std::size_t count = prepare_value_eri_components(aos, offsets, shell_indices, components);
  std::array<const core::Shell*, 4> shells;
  double centers[4][3];
  unsigned maximum_order = 0;
  for (unsigned slot = 0; slot < 4; ++slot) {
    shells[slot] = &system.shells[shell_indices[slot]];
    maximum_order += shells[slot]->angular_momentum;
    const auto& position = system.atoms[shells[slot]->atom_index].position;
    for (unsigned axis = 0; axis < 3; ++axis) centers[slot][axis] = position[axis];
  }
  generated_eri_cpu::CoulombValues coulomb;
  for (const core::Primitive& pi : shells[0]->primitives) {
    for (const core::Primitive& pj : shells[1]->primitives) {
      for (const core::Primitive& pk : shells[2]->primitives) {
        for (const core::Primitive& pl : shells[3]->primitives) {
          const double exponents[4]{pi.exponent, pj.exponent, pk.exponent, pl.exponent};
          const auto geometry = generated_eri_cpu::make_geometry(exponents, centers, maximum_order);
          generated_eri_cpu::prepare_coulomb(geometry, coulomb);
          for (std::size_t item = 0; item < count; ++item) {
            auto& component = components[item];
            const double weight = component.normalization * pi.coefficient * pj.coefficient *
                                  pk.coefficient * pl.coefficient;
            component.value +=
                weight * generated_eri_cpu::prepared_primitive(geometry, coulomb, component.record);
          }
        }
      }
    }
  }
  return count;
}

std::vector<std::size_t> cartesian_shell_offsets(const core::System& system) {
  std::vector<std::size_t> offsets{0};
  offsets.reserve(system.shells.size() + 1);
  for (const auto& shell : system.shells)
    offsets.push_back(offsets.back() + molecule::cartesian_count(shell.angular_momentum));
  return offsets;
}

template <typename Consumer>
void for_each_eri_shell_quartet(const core::System& system, Consumer&& consume) {
  for_each_unique_eri_quartet(system.shells.size(), consume);
}

template <typename Consumer>
void for_each_value_eri_shell_quartet(const core::System& system, const std::vector<AoView>& aos,
                                      const std::vector<std::size_t>& offsets, Consumer&& consume) {
  ValueEriComponents components;
  for_each_eri_shell_quartet(system, [&](const std::array<std::size_t, 4>& shells) {
    // Adding f/g must not make the remaining s/p/d quartets rebuild common
    // geometry and Boys values for every Cartesian component.
    if (std::any_of(shells.begin(), shells.end(),
                    [&](std::size_t shell) { return system.shells[shell].angular_momentum > 2; }))
      return;
    const std::size_t count =
        build_value_eri_shell_quartet(system, aos, offsets, shells, components);
    consume(shells, components, count);
  });
}

// Consume value-only recurrence tables in FP64 without allocating empty Jets.
// Keep the scalar/derivative primitive monolithic: factoring its Jet contraction
// changes compiler specialization and regresses complete force endpoints. Both
// consumers use fill_hermite/fill_coulomb as the sole recurrence owners.
double contract_prepared_eri_value(const std::array<HermiteCoefficients, 3>& first_coefficients,
                                   const std::array<HermiteCoefficients, 3>& second_coefficients,
                                   const CoulombAuxiliary& auxiliary,
                                   const molecule::CartesianComponent& angular_a,
                                   const molecule::CartesianComponent& angular_b,
                                   const molecule::CartesianComponent& angular_c,
                                   const molecule::CartesianComponent& angular_d) {
  double value = 0.0;
  for (unsigned bra_x = 0; bra_x <= angular_a[0] + angular_b[0]; ++bra_x) {
    for (unsigned bra_y = 0; bra_y <= angular_a[1] + angular_b[1]; ++bra_y) {
      for (unsigned bra_z = 0; bra_z <= angular_a[2] + angular_b[2]; ++bra_z) {
        const double first = first_coefficients[0].at(angular_a[0], angular_b[0], bra_x).value *
                             first_coefficients[1].at(angular_a[1], angular_b[1], bra_y).value *
                             first_coefficients[2].at(angular_a[2], angular_b[2], bra_z).value;
        for (unsigned ket_x = 0; ket_x <= angular_c[0] + angular_d[0]; ++ket_x) {
          for (unsigned ket_y = 0; ket_y <= angular_c[1] + angular_d[1]; ++ket_y) {
            for (unsigned ket_z = 0; ket_z <= angular_c[2] + angular_d[2]; ++ket_z) {
              const double sign = ((ket_x + ket_y + ket_z) & 1U) == 0 ? 1.0 : -1.0;
              value =
                  value + sign * first *
                              second_coefficients[0].at(angular_c[0], angular_d[0], ket_x).value *
                              second_coefficients[1].at(angular_c[1], angular_d[1], ket_y).value *
                              second_coefficients[2].at(angular_c[2], angular_d[2], ket_z).value *
                              auxiliary.at(0, bra_x + ket_x, bra_y + ket_y, bra_z + ket_z).value;
            }
          }
        }
      }
    }
  }
  return value;
}

struct PreparedCartesianEri {
  std::array<HermiteCoefficients, 3> first;
  std::array<HermiteCoefficients, 3> second;
  CoulombAuxiliary auxiliary;
  double prefactor{};
};

PreparedCartesianEri prepare_eri_cartesian(
    double alpha, const Vec3& center_a, const molecule::CartesianComponent& angular_a, double beta,
    const Vec3& center_b, const molecule::CartesianComponent& angular_b, double gamma,
    const Vec3& center_c, const molecule::CartesianComponent& angular_c, double delta,
    const Vec3& center_d, const molecule::CartesianComponent& angular_d, unsigned maximum) {
  const double bra_exponent = alpha + beta;
  const double ket_exponent = gamma + delta;
  const double coulomb_exponent = bra_exponent * ket_exponent / (bra_exponent + ket_exponent);
  const Vec3 product_p = product_center(alpha, center_a, beta, center_b);
  const Vec3 product_q = product_center(gamma, center_c, delta, center_d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], center_a[0], center_b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], center_a[1], center_b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], center_a[2], center_b[2], alpha,
                   beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], center_c[0], center_d[0], gamma,
                   delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], center_c[1], center_d[1], gamma,
                   delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], center_c[2], center_d[2], gamma,
                   delta)};
  auto auxiliary = fill_coulomb(maximum, coulomb_exponent, product_p, product_q);
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) /
                           (bra_exponent * ket_exponent * std::sqrt(bra_exponent + ket_exponent));
  return {std::move(first_coefficients), std::move(second_coefficients), std::move(auxiliary),
          prefactor};
}

void build_f_value_eri_shell_quartet(const core::System& system, const std::vector<AoView>& aos,
                                     const std::vector<std::size_t>& offsets,
                                     const std::array<std::size_t, 4>& indices,
                                     std::vector<ValueEriComponent>& components) {
  std::array<const core::Shell*, 4> shells;
  std::array<Vec3, 4> centers;
  std::array<molecule::CartesianComponent, 4> maxima;
  unsigned maximum_order = 0;
  // Axis ceilings cover every component, but the radial order is the sum
  // of shell labels, not the sum of all three independent axis ceilings.
  for (unsigned slot = 0; slot < 4; ++slot) {
    shells[slot] = &system.shells[indices[slot]];
    maximum_order += shells[slot]->angular_momentum;
    maxima[slot].fill(shells[slot]->angular_momentum);
    const auto& position = system.atoms[shells[slot]->atom_index].position;
    for (unsigned axis = 0; axis < 3; ++axis) centers[slot][axis] = Jet(position[axis], 0);
  }
  // This invocation-local buffer holds at most 15^4 Cartesian components (through g).
  // Only values use it; derivatives and h+ retain the scalar oracle schedule.
  components.clear();
  std::size_t component_bound = 1;
  for (unsigned slot = 0; slot < 4; ++slot)
    component_bound *= offsets[indices[slot] + 1] - offsets[indices[slot]];
  components.reserve(component_bound);
  for_each_shell_orbit(offsets, indices, [&](const auto& orbit) {
    const auto [first, second, third, fourth] = orbit;
    components.push_back({orbit, 0,
                          aos[first].component_normalization * aos[second].component_normalization *
                              aos[third].component_normalization *
                              aos[fourth].component_normalization,
                          0.0});
  });
  for (const auto& bra_first : shells[0]->primitives) {
    if (bra_first.coefficient == 0.0) continue;
    for (const auto& bra_second : shells[1]->primitives) {
      if (bra_second.coefficient == 0.0) continue;
      for (const auto& ket_first : shells[2]->primitives) {
        if (ket_first.coefficient == 0.0) continue;
        for (const auto& ket_second : shells[3]->primitives) {
          if (ket_second.coefficient == 0.0) continue;
          // The existing recurrence is the scientific owner. Its full
          // Coulomb box and all Hermite prefixes are component-independent.
          const auto prepared = prepare_eri_cartesian(
              bra_first.exponent, centers[0], maxima[0], bra_second.exponent, centers[1], maxima[1],
              ket_first.exponent, centers[2], maxima[2], ket_second.exponent, centers[3], maxima[3],
              maximum_order);
          for (auto& component : components) {
            const auto& selected = component.indices;
            const double weight = component.normalization * bra_first.coefficient *
                                  bra_second.coefficient * ket_first.coefficient *
                                  ket_second.coefficient;
            component.value += weight * (prepared.prefactor *
                                         contract_prepared_eri_value(
                                             prepared.first, prepared.second, prepared.auxiliary,
                                             aos[selected[0]].angular, aos[selected[1]].angular,
                                             aos[selected[2]].angular, aos[selected[3]].angular));
          }
        }
      }
    }
  }
}

template <typename Consumer>
void for_each_f_value_eri_shell_quartet(const core::System& system, const std::vector<AoView>& aos,
                                        Consumer&& consume) {
  const auto offsets = cartesian_shell_offsets(system);
  std::vector<ValueEriComponent> components;
  for_each_eri_shell_quartet(system, [&](const std::array<std::size_t, 4>& indices) {
    const auto maximum = std::max(
        {system.shells[indices[0]].angular_momentum, system.shells[indices[1]].angular_momentum,
         system.shells[indices[2]].angular_momentum, system.shells[indices[3]].angular_momentum});
    if (maximum < 3 || maximum > 4) return;
    build_f_value_eri_shell_quartet(system, aos, offsets, indices, components);
    consume(indices, std::span<const ValueEriComponent>(components), components.size());
  });
}

void build_f_value_eri_shell_quartets(const core::System& system, const std::vector<AoView>& aos,
                                      std::vector<double>& eri) {
  for_each_f_value_eri_shell_quartet(
      system, aos, [&](const auto&, auto components, std::size_t count) {
        for (std::size_t item = 0; item < count; ++item)
          store_eri_symmetry(eri, aos.size(), components[item].indices, components[item].value);
      });
}

void build_value_eri_shell_quartets(const core::System& system, const std::vector<AoView>& aos,
                                    std::vector<double>& eri) {
  const auto offsets = cartesian_shell_offsets(system);
  for_each_value_eri_shell_quartet(
      system, aos, offsets,
      [&](const auto&, const ValueEriComponents& components, std::size_t count) {
        for (std::size_t item = 0; item < count; ++item)
          store_eri_symmetry(eri, aos.size(), components[item].indices, components[item].value);
      });
}

// Invocation-local scratch, independent of molecular size. The unchanged scalar
// producer still evaluates each canonical Cartesian component exactly once.
using ValueEriCartesianBlock = std::array<double, 10 * 10 * 10 * 10>;
static_assert(sizeof(ValueEriCartesianBlock) == 80000);

std::size_t eri_block_index(const std::array<std::size_t, 4>& indices,
                            const std::array<std::size_t, 4>& begins,
                            const std::array<std::size_t, 4>& extents) {
  return (((indices[0] - begins[0]) * extents[1] + indices[1] - begins[1]) * extents[2] +
          indices[2] - begins[2]) *
             extents[3] +
         indices[3] - begins[3];
}

void assemble_value_eri_cartesian_block(std::span<const ValueEriComponent> components,
                                        std::size_t count, const std::array<std::size_t, 4>& begins,
                                        const std::array<std::size_t, 4>& extents,
                                        std::span<double> block) {
  const std::size_t size = extents[0] * extents[1] * extents[2] * extents[3];
  std::fill_n(block.begin(), size, 0.0);
  for (std::size_t item = 0; item < count; ++item) {
    // Same-shell and identical-pair triangles omit components. Restore only
    // orbit members belonging to THIS ordered shell block, not other blocks.
    for (const auto& permutation : eri_permutations(components[item].indices)) {
      bool belongs = true;
      for (unsigned slot = 0; slot < 4; ++slot)
        belongs = belongs && permutation[slot] >= begins[slot] &&
                  permutation[slot] < begins[slot] + extents[slot];
      if (belongs) block[eri_block_index(permutation, begins, extents)] = components[item].value;
    }
  }
}

template <class Publish>
void project_value_eri_shell_quartet(const std::array<std::size_t, 4>& shells,
                                     const std::vector<std::size_t>& public_offsets,
                                     const std::vector<GlobalAoExpansion>& target_aos,
                                     const std::array<std::size_t, 4>& begins,
                                     const std::array<std::size_t, 4>& extents,
                                     std::span<const double> block, const Publish& publish) {
  const auto [si, sj, sk, sl] = shells;
  const bool same_pair = si == sk && sj == sl;
  for (std::size_t p = public_offsets[si]; p < public_offsets[si + 1]; ++p) {
    for (std::size_t q = public_offsets[sj]; q < public_offsets[sj + 1]; ++q) {
      if (si == sj && q > p) continue;
      for (std::size_t r = public_offsets[sk]; r < public_offsets[sk + 1]; ++r) {
        for (std::size_t s = public_offsets[sl]; s < public_offsets[sl + 1]; ++s) {
          if (sk == sl && s > r) continue;
          // Shell-pair order need not be global AO-pair order. Apply the AO
          // triangle only to two IDENTICAL shell pairs, as the producer does.
          if (same_pair && p * (p + 1) / 2 + q < r * (r + 1) / 2 + s) continue;
          double value = 0.0;
          // Preserve transform_eri's expansion order and coefficient-product
          // association. Scattering one reduction can change the low bits of
          // other orbit members versus eight independently reduced outputs.
          for (const GlobalExpansionTerm& i : target_aos[p]) {
            for (const GlobalExpansionTerm& j : target_aos[q]) {
              for (const GlobalExpansionTerm& k : target_aos[r]) {
                for (const GlobalExpansionTerm& l : target_aos[s]) {
                  value += i.coefficient * j.coefficient * k.coefficient * l.coefficient *
                           block[eri_block_index(
                               {i.cartesian_ao, j.cartesian_ao, k.cartesian_ao, l.cartesian_ao},
                               begins, extents)];
                }
              }
            }
          }
          publish(std::array{p, q, r, s}, value);
        }
      }
    }
  }
}

template <class Publish>
void build_spherical_value_eri_shell_quartets(const core::System& system,
                                              const std::vector<AoView>& aos,
                                              const std::vector<GlobalAoExpansion>& target_aos,
                                              const std::vector<std::size_t>& public_offsets,
                                              const Publish& publish) {
  const auto offsets = cartesian_shell_offsets(system);
  std::vector<double> block(10 * 10 * 10 * 10, 0.0);
  const auto project = [&](const std::array<std::size_t, 4>& shells,
                           std::span<const ValueEriComponent> components, std::size_t count) {
    std::array<std::size_t, 4> begins, extents;
    std::size_t block_size = 1;
    for (unsigned slot = 0; slot < 4; ++slot) {
      begins[slot] = offsets[shells[slot]];
      extents[slot] = offsets[shells[slot] + 1] - begins[slot];
      block_size *= extents[slot];
    }
    if (block.size() < block_size) block.resize(block_size);
    assemble_value_eri_cartesian_block(components, count, begins, extents, block);
    project_value_eri_shell_quartet(shells, public_offsets, target_aos, begins, extents, block,
                                    publish);
  };
  for_each_value_eri_shell_quartet(system, aos, offsets, project);
  for_each_f_value_eri_shell_quartet(system, aos, project);
}

void unpack_jets(const std::vector<Jet>& source, std::vector<double>& values,
                 std::vector<double>& derivatives, std::size_t ncoord) {
  values.resize(source.size());
  derivatives.resize(source.size() * ncoord);
  for (std::size_t item = 0; item < source.size(); ++item) {
    values[item] = source[item].value;
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
      derivatives[coordinate * source.size() + item] = source[item].derivative[coordinate];
    }
  }
}

std::vector<double> transform_matrix(const double* source, std::size_t cartesian_count,
                                     const std::vector<GlobalAoExpansion>& target_aos) {
  const std::size_t target_count = target_aos.size();
  std::vector<double> transformed(target_count * target_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    for (std::size_t q = 0; q < target_count; ++q) {
      double value = 0.0;
      for (const GlobalExpansionTerm& i : target_aos[p]) {
        for (const GlobalExpansionTerm& j : target_aos[q]) {
          value += i.coefficient * j.coefficient *
                   source[matrix_index(i.cartesian_ao, j.cartesian_ao, cartesian_count)];
        }
      }
      transformed[matrix_index(p, q, target_count)] = value;
    }
  }
  return transformed;
}

std::vector<double> transform_eri(const double* source, std::size_t cartesian_count,
                                  const std::vector<GlobalAoExpansion>& target_aos,
                                  bool eightfold_symmetric = false) {
  const std::size_t target_count = target_aos.size();
  std::vector<double> transformed(target_count * target_count * target_count * target_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    const std::size_t second_end = eightfold_symmetric ? p + 1 : target_count;
    for (std::size_t q = 0; q < second_end; ++q) {
      for (std::size_t r = 0; r < second_end; ++r) {
        const std::size_t fourth_end =
            eightfold_symmetric ? (r == p ? q + 1 : r + 1) : target_count;
        for (std::size_t s = 0; s < fourth_end; ++s) {
          double value = 0.0;
          for (const GlobalExpansionTerm& i : target_aos[p]) {
            for (const GlobalExpansionTerm& j : target_aos[q]) {
              for (const GlobalExpansionTerm& k : target_aos[r]) {
                for (const GlobalExpansionTerm& l : target_aos[s]) {
                  value += i.coefficient * j.coefficient * k.coefficient * l.coefficient *
                           source[eri_index(i.cartesian_ao, j.cartesian_ao, k.cartesian_ao,
                                            l.cartesian_ao, cartesian_count)];
                }
              }
            }
          }
          // Only integral producers may assert this invariant. The generic
          // transform_integrals adapter must preserve arbitrary input tensors.
          // Physical-atom nuclear derivatives share the same eightfold orbit.
          if (eightfold_symmetric)
            store_eri_symmetry(transformed, target_count, {p, q, r, s}, value);
          else
            transformed[eri_index(p, q, r, s, target_count)] = value;
        }
      }
    }
  }
  return transformed;
}

[[maybe_unused]] std::vector<double> transform_three_center(
    const double* source, std::size_t cartesian_count, std::size_t cartesian_auxiliary_count,
    const std::vector<GlobalAoExpansion>& target_aos,
    const std::vector<GlobalAoExpansion>& target_auxiliary_aos) {
  const std::size_t target_count = target_aos.size();
  const std::size_t target_auxiliary_count = target_auxiliary_aos.size();
  std::vector<double> transformed(target_count * target_count * target_auxiliary_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    for (std::size_t q = 0; q < target_count; ++q) {
      for (std::size_t auxiliary = 0; auxiliary < target_auxiliary_count; ++auxiliary) {
        double value = 0.0;
        for (const GlobalExpansionTerm& i : target_aos[p]) {
          for (const GlobalExpansionTerm& j : target_aos[q]) {
            for (const GlobalExpansionTerm& item : target_auxiliary_aos[auxiliary]) {
              value += i.coefficient * j.coefficient * item.coefficient *
                       source[three_center_index(i.cartesian_ao, j.cartesian_ao, item.cartesian_ao,
                                                 cartesian_count, cartesian_auxiliary_count)];
            }
          }
        }
        transformed[three_center_index(p, q, auxiliary, target_count, target_auxiliary_count)] =
            value;
      }
    }
  }
  return transformed;
}

std::vector<double> pullback_matrix_weights(std::span<const double> source,
                                            std::size_t cartesian_count,
                                            const std::vector<GlobalAoExpansion>& public_aos) {
  std::vector<double> result(checked_product(cartesian_count, cartesian_count), 0.0);
  const std::size_t public_count = public_aos.size();
  for (std::size_t p = 0; p < public_count; ++p) {
    for (std::size_t q = 0; q < public_count; ++q) {
      const double weight = source[matrix_index(p, q, public_count)];
      if (weight == 0.0) continue;
      for (const GlobalExpansionTerm& i : public_aos[p]) {
        for (const GlobalExpansionTerm& j : public_aos[q]) {
          result[matrix_index(i.cartesian_ao, j.cartesian_ao, cartesian_count)] +=
              weight * i.coefficient * j.coefficient;
        }
      }
    }
  }
  return result;
}

}  // namespace

namespace detail {
void require_matching_density_fitting_geometry(const core::System& orbital_system,
                                               const core::System& auxiliary_system) {
  if (orbital_system.atoms.size() != auxiliary_system.atoms.size()) {
    throw std::invalid_argument("orbital and auxiliary systems must contain the same atoms");
  }
  for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
    const core::Atom& orbital = orbital_system.atoms[atom];
    const core::Atom& auxiliary = auxiliary_system.atoms[atom];
    if (orbital.atomic_number != auxiliary.atomic_number ||
        orbital.position != auxiliary.position) {
      throw std::invalid_argument("orbital and auxiliary systems must share exact geometry");
    }
  }
}

}  // namespace detail

void position_integrals(const core::System& system, std::span<double> output) {
  const auto count = molecule::ao_count(system);
  const auto matrix_size = checked_product(count, count);
  if (!count || output.size() != checked_product(3, matrix_size))
    throw std::invalid_argument("position output must contain three square AO matrices");
  const auto cartesian = expand_cartesian_aos(system);
  const auto public_aos = public_ao_expansions(system);
  std::vector<Vec3> centers;
  for (const auto& atom : system.atoms)
    centers.push_back(
        {Jet(atom.position[0], 0), Jet(atom.position[1], 0), Jet(atom.position[2], 0)});
  for (std::size_t first = 0; first < count; ++first) {
    for (std::size_t second = 0; second <= first; ++second) {
      std::array<double, 3> values{};
      for (const auto& left : public_aos[first]) {
        const auto& bra = cartesian[left.cartesian_ao];
        const auto& bra_center = centers[bra.shell->atom_index];
        for (const auto& right : public_aos[second]) {
          const auto& ket = cartesian[right.cartesian_ao];
          const auto& ket_center = centers[ket.shell->atom_index];
          const auto factor = left.coefficient * right.coefficient * bra.component_normalization *
                              ket.component_normalization;
          for (const auto& bra_primitive : bra.shell->primitives) {
            for (const auto& ket_primitive : ket.shell->primitives) {
              const auto weight = factor * bra_primitive.coefficient * ket_primitive.coefficient;
              const auto overlap = production_overlap_value_cartesian(
                  bra_primitive.exponent, bra_center, bra.angular, ket_primitive.exponent,
                  ket_center, ket.angular);
              for (std::size_t axis = 0; axis < 3; ++axis) {
                auto raised = ket.angular;
                ++raised[axis];
                // r = (r - B) + B: raise the polynomial, not its normalization.
                values[axis] += weight * (production_overlap_value_cartesian(
                                              bra_primitive.exponent, bra_center, bra.angular,
                                              ket_primitive.exponent, ket_center, raised) +
                                          ket_center[axis].value * overlap);
              }
            }
          }
        }
      }
      for (std::size_t axis = 0; axis < 3; ++axis) {
        output[axis * matrix_size + first * count + second] = values[axis];
        output[axis * matrix_size + second * count + first] = values[axis];
      }
    }
  }
}

std::size_t cross_overlap_workspace_bytes(const core::System& target, const core::System& source) {
  struct Side {
    std::size_t payload, build_workspace, maximum_angular;
  };
  const auto describe = [](const core::System& system) {
    Side side{checked_product(system.atoms.size(), sizeof(Vec3)), 0, 0};
    const bool spherical = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
    for (const auto& shell : system.shells) {
      const auto angular = shell.angular_momentum;
      side.maximum_angular = std::max(side.maximum_angular, std::size_t{angular});
      const auto cart = molecule::cartesian_count(angular);
      const auto public_aos = molecule::shell_ao_count(angular, system.basis_representation);
      const auto terms = spherical ? cart : 1;
      side.payload = checked_sum(side.payload, checked_product(cart, sizeof(AoView)));
      const auto expansion_bytes = sizeof(GlobalAoExpansion) + terms * sizeof(GlobalExpansionTerm);
      side.payload = checked_sum(side.payload, checked_product(public_aos, expansion_bytes));
      const auto components = checked_product(cart, sizeof(molecule::CartesianComponent));
      auto build = components;
      // Spherical construction temporarily owns both component lists and the
      // shell-local expansions before packing into the retained global map.
      if (spherical) {
        const auto shell_terms =
            angular > 5   ? std::max(terms, molecule::kMaximumF12AoExpansionTerms)
            : angular > 3 ? std::max(terms, molecule::kMaximumAuxiliaryAoExpansionTerms)
                          : terms;
        const auto local_expansion_bytes =
            sizeof(molecule::AoExpansion) + shell_terms * sizeof(molecule::CartesianExpansionTerm);
        build = checked_sum(checked_product(2, components),
                            checked_product(public_aos, local_expansion_bytes));
        if (angular > 3) build = checked_sum(build, checked_product(cart, sizeof(double)));
      }
      side.build_workspace = std::max(side.build_workspace, build);
    }
    return side;
  };
  const auto left = describe(target), right = describe(source);
  std::size_t recurrence_bytes{};
  if (left.maximum_angular > 3 || right.maximum_angular > 3) {
    // High-angular compatibility evaluates one Cartesian axis at a time.
    // Cross overlap uses value-only Jets, with no derivative arrays.
    const auto idim = checked_sum(left.maximum_angular, 1);
    const auto jdim = checked_sum(right.maximum_angular, 1);
    const auto entries = checked_product(checked_product(idim, jdim), checked_sum(idim, jdim));
    recurrence_bytes = checked_product(entries, sizeof(Jet));
  }
  return checked_sum(checked_sum(left.payload, right.payload),
                     std::max({left.build_workspace, right.build_workspace, recurrence_bytes}));
}

void cross_overlap(const core::System& target, const core::System& source,
                   std::span<double> output) {
  cross_overlap_registered(target, source, output, nullptr);
}

void cross_overlap_registered(const core::System& target, const core::System& source,
                              std::span<double> output,
                              const std::array<double, 3>* subtract_from_target) {
  const auto nt = molecule::ao_count(target), ns = molecule::ao_count(source);
  if (nt == 0 || ns == 0 || nt > std::numeric_limits<std::size_t>::max() / ns ||
      output.size() != nt * ns) {
    throw std::invalid_argument("cross-overlap output must match target/source AO dimensions");
  }
  const auto target_cartesian = expand_cartesian_aos(target);
  const auto source_cartesian = expand_cartesian_aos(source);
  const auto target_public = public_ao_expansions(target);
  const auto source_public = public_ao_expansions(source);
  auto centers = [](const core::System& system, const std::array<double, 3>* shift) {
    std::vector<Vec3> result;
    result.reserve(system.atoms.size());
    for (const auto& atom : system.atoms) {
      auto position = atom.position;
      if (shift) {
        for (std::size_t axis = 0; axis < position.size(); ++axis) {
          position[axis] -= (*shift)[axis];
          if (!std::isfinite(position[axis]))
            throw std::invalid_argument("cross-overlap registration produced nonfinite centres");
        }
      }
      result.push_back({Jet(position[0], 0), Jet(position[1], 0), Jet(position[2], 0)});
    }
    return result;
  };
  const auto target_centers = centers(target, subtract_from_target);
  const auto source_centers = centers(source, nullptr);
  // Expand only the AO pair being written. The bounded sparse spherical terms
  // avoid a second Cartesian rectangular matrix and preserve both AO orders.
  for (std::size_t i = 0; i < nt; ++i) {
    for (std::size_t j = 0; j < ns; ++j) {
      double value = 0;
      for (const auto& t : target_public[i]) {
        const auto& a = target_cartesian[t.cartesian_ao];
        for (const auto& s : source_public[j]) {
          const auto& b = source_cartesian[s.cartesian_ao];
          const double factor =
              t.coefficient * s.coefficient * a.component_normalization * b.component_normalization;
          for (const auto& p : a.shell->primitives) {
            for (const auto& q : b.shell->primitives) {
              value += factor * p.coefficient * q.coefficient *
                       production_overlap_value_cartesian(
                           p.exponent, target_centers[a.shell->atom_index], a.angular, q.exponent,
                           source_centers[b.shell->atom_index], b.angular);
            }
          }
        }
      }
      output[i * ns + j] = value;
    }
  }
}

namespace {

EspProbeDerivativeData build_esp_integrals_impl(const core::System& system,
                                                std::span<const double> points_xyz,
                                                bool include_probe_derivatives) {
  if (points_xyz.size() % 3 != 0) {
    throw std::invalid_argument("ESP probe coordinates must be xyz triples");
  }
  for (double coordinate : points_xyz) {
    if (!std::isfinite(coordinate)) throw std::invalid_argument("nonfinite ESP probe coordinate");
  }

  const auto cartesian_aos = expand_cartesian_aos(system);
  const auto public_aos = public_ao_expansions(system);
  if (cartesian_aos.empty() || public_aos.empty()) {
    throw std::invalid_argument("ESP integrals require a nonempty AO basis");
  }
  const std::size_t cartesian_nbf = cartesian_aos.size();
  const std::size_t nbf = public_aos.size();
  const std::size_t npoint = points_xyz.size() / 3;
  const std::size_t cartesian_matrix_size = checked_product(cartesian_nbf, cartesian_nbf);
  const std::size_t matrix_size = checked_product(nbf, nbf);
  const std::size_t derivative_count = include_probe_derivatives ? 3 : 0;

  std::vector<Vec3> centers;
  centers.reserve(system.atoms.size());
  for (const auto& atom : system.atoms) {
    centers.push_back({Jet(atom.position[0], derivative_count),
                       Jet(atom.position[1], derivative_count),
                       Jet(atom.position[2], derivative_count)});
  }

  EspProbeDerivativeData result;
  result.nbf = nbf;
  result.npoint = npoint;
  result.values.resize(checked_product(npoint, matrix_size));
  if (include_probe_derivatives)
    result.probe_derivative.resize(checked_product(checked_product(3, npoint), matrix_size));

  std::vector<double> cartesian(cartesian_matrix_size);
  std::vector<double> cartesian_derivative;
  if (include_probe_derivatives) cartesian_derivative.resize(3 * cartesian_matrix_size);

  for (std::size_t point = 0; point < npoint; ++point) {
    Vec3 probe;
    for (unsigned axis = 0; axis < 3; ++axis) {
      const double coordinate = points_xyz[3 * point + axis];
      probe[axis] =
          include_probe_derivatives ? Jet::variable(coordinate, 3, axis) : Jet(coordinate, 0);
    }

    for (std::size_t i = 0; i < cartesian_nbf; ++i) {
      const auto& first = cartesian_aos[i];
      const auto& first_center = centers[first.shell->atom_index];
      for (std::size_t j = 0; j <= i; ++j) {
        const auto& second = cartesian_aos[j];
        const auto& second_center = centers[second.shell->atom_index];
        Jet value(0.0, derivative_count);
        const double angular_normalization =
            first.component_normalization * second.component_normalization;
        for (const auto& p : first.shell->primitives) {
          for (const auto& q : second.shell->primitives) {
            value = value + angular_normalization * p.coefficient * q.coefficient *
                                primitive_coulomb_potential_cartesian(
                                    p.exponent, first_center, first.angular, q.exponent,
                                    second_center, second.angular, probe);
          }
        }
        const auto ij = matrix_index(i, j, cartesian_nbf);
        const auto ji = matrix_index(j, i, cartesian_nbf);
        cartesian[ij] = cartesian[ji] = value.value;
        if (include_probe_derivatives) {
          for (unsigned axis = 0; axis < 3; ++axis) {
            const auto offset = axis * cartesian_matrix_size;
            cartesian_derivative[offset + ij] = value.derivative[axis];
            cartesian_derivative[offset + ji] = value.derivative[axis];
          }
        }
      }
    }

    const double* source = cartesian.data();
    std::vector<double> transformed;
    if (nbf != cartesian_nbf) {
      transformed = transform_matrix(cartesian.data(), cartesian_nbf, public_aos);
      source = transformed.data();
    }
    std::copy(source, source + matrix_size, result.values.begin() + point * matrix_size);

    if (include_probe_derivatives) {
      for (unsigned axis = 0; axis < 3; ++axis) {
        const double* derivative_source =
            cartesian_derivative.data() + axis * cartesian_matrix_size;
        std::vector<double> transformed_derivative;
        if (nbf != cartesian_nbf) {
          transformed_derivative = transform_matrix(derivative_source, cartesian_nbf, public_aos);
          derivative_source = transformed_derivative.data();
        }
        std::copy(derivative_source, derivative_source + matrix_size,
                  result.probe_derivative.begin() + (3 * point + axis) * matrix_size);
      }
    }
  }
  return result;
}

}  // namespace

EspIntegralData build_esp_integrals(const core::System& system,
                                    std::span<const double> points_xyz) {
  auto result = build_esp_integrals_impl(system, points_xyz, false);
  return {result.nbf, result.npoint, std::move(result.values)};
}

EspProbeDerivativeData build_esp_integrals_with_probe_derivatives(
    const core::System& system, std::span<const double> points_xyz) {
  return build_esp_integrals_impl(system, points_xyz, true);
}

EspContractedGeometryDerivative contract_weighted_esp_geometry_derivative(
    const core::System& system, std::span<const double> point_xyz,
    std::span<const double> matrix_weights) {
  if (point_xyz.size() != 3 || !std::all_of(point_xyz.begin(), point_xyz.end(),
                                            [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("contracted ESP derivative requires one finite xyz probe");

  const auto cartesian_aos = expand_cartesian_aos(system);
  const auto public_aos = public_ao_expansions(system);
  const std::size_t cartesian_nbf = cartesian_aos.size();
  const std::size_t nbf = public_aos.size();
  if (cartesian_nbf == 0 || nbf == 0 || matrix_weights.size() != checked_product(nbf, nbf) ||
      !std::all_of(matrix_weights.begin(), matrix_weights.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("contracted ESP derivative weights do not match the AO basis");

  const auto cartesian_weights = pullback_matrix_weights(matrix_weights, cartesian_nbf, public_aos);
  const std::size_t ncoord = checked_product(system.atoms.size(), std::size_t{3});
  const std::size_t derivative_count = checked_sum(ncoord, std::size_t{3});
  std::vector<Vec3> centers(system.atoms.size());
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
    for (unsigned axis = 0; axis < 3; ++axis)
      centers[atom][axis] =
          Jet::variable(system.atoms[atom].position[axis], derivative_count, 3 * atom + axis);
  Vec3 probe;
  for (unsigned axis = 0; axis < 3; ++axis)
    probe[axis] = Jet::variable(point_xyz[axis], derivative_count, ncoord + axis);

  Jet contracted(0.0, derivative_count);
  for (std::size_t i = 0; i < cartesian_nbf; ++i) {
    const auto& first = cartesian_aos[i];
    const auto& first_center = centers[first.shell->atom_index];
    for (std::size_t j = 0; j < cartesian_nbf; ++j) {
      const double external = cartesian_weights[matrix_index(i, j, cartesian_nbf)];
      if (external == 0.0) continue;
      const auto& second = cartesian_aos[j];
      const auto& second_center = centers[second.shell->atom_index];
      const double angular_normalization =
          first.component_normalization * second.component_normalization;
      for (const auto& p : first.shell->primitives)
        for (const auto& q : second.shell->primitives)
          contracted = contracted + external * angular_normalization * p.coefficient *
                                        q.coefficient *
                                        primitive_coulomb_potential_cartesian(
                                            p.exponent, first_center, first.angular, q.exponent,
                                            second_center, second.angular, probe);
    }
  }
  if (!std::isfinite(contracted.value) ||
      !std::all_of(contracted.derivative.begin(), contracted.derivative.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("contracted ESP geometry derivative is nonfinite");

  EspContractedGeometryDerivative result;
  result.nuclear_derivative.assign(contracted.derivative.begin(),
                                   contracted.derivative.begin() + ncoord);
  for (unsigned axis = 0; axis < 3; ++axis)
    result.probe_derivative[axis] = contracted.derivative[ncoord + axis];
  return result;
}

IntegralData transform_integrals(const IntegralData& cartesian, const core::System& system) {
  const std::size_t cartesian_nbf = molecule::cartesian_ao_count(system);
  const std::size_t ncoord = system.atoms.size() * 3;
  const std::size_t matrix_size = cartesian_nbf * cartesian_nbf;
  const std::size_t eri_size = matrix_size * matrix_size;
  // A fused derivative consumer needs only transformed values. Both AO
  // derivative arrays may be absent; a partial or malformed pair is invalid.
  const bool one_electron_derivatives =
      !cartesian.overlap_derivative.empty() || !cartesian.hcore_derivative.empty();
  if (cartesian.nbf != cartesian_nbf || cartesian.ncoord != ncoord ||
      cartesian.overlap.size() != matrix_size || cartesian.hcore.size() != matrix_size ||
      (one_electron_derivatives && (cartesian.overlap_derivative.size() != ncoord * matrix_size ||
                                    cartesian.hcore_derivative.size() != ncoord * matrix_size)) ||
      (!cartesian.eri.empty() && cartesian.eri.size() != eri_size) ||
      (!cartesian.eri_derivative.empty() && cartesian.eri_derivative.size() != ncoord * eri_size)) {
    throw std::invalid_argument("Cartesian one-electron tensor dimensions are inconsistent");
  }
  const std::vector<GlobalAoExpansion> target_aos = public_ao_expansions(system);
  if (target_aos.size() == cartesian_nbf) return cartesian;

  IntegralData transformed;
  transformed.nbf = target_aos.size();
  transformed.ncoord = ncoord;
  transformed.overlap = transform_matrix(cartesian.overlap.data(), cartesian_nbf, target_aos);
  transformed.hcore = transform_matrix(cartesian.hcore.data(), cartesian_nbf, target_aos);
  if (!cartesian.eri.empty()) {
    transformed.eri = transform_eri(cartesian.eri.data(), cartesian_nbf, target_aos);
  }
  const std::size_t transformed_matrix_size = transformed.nbf * transformed.nbf;
  const std::size_t transformed_eri_size = transformed_matrix_size * transformed_matrix_size;
  if (one_electron_derivatives) {
    transformed.overlap_derivative.reserve(ncoord * transformed_matrix_size);
    transformed.hcore_derivative.reserve(ncoord * transformed_matrix_size);
  }
  if (!cartesian.eri_derivative.empty()) {
    transformed.eri_derivative.reserve(ncoord * transformed_eri_size);
  }
  for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
    if (one_electron_derivatives) {
      const std::vector<double> overlap_derivative =
          transform_matrix(cartesian.overlap_derivative.data() + coordinate * matrix_size,
                           cartesian_nbf, target_aos);
      const std::vector<double> hcore_derivative = transform_matrix(
          cartesian.hcore_derivative.data() + coordinate * matrix_size, cartesian_nbf, target_aos);
      transformed.overlap_derivative.insert(transformed.overlap_derivative.end(),
                                            overlap_derivative.begin(), overlap_derivative.end());
      transformed.hcore_derivative.insert(transformed.hcore_derivative.end(),
                                          hcore_derivative.begin(), hcore_derivative.end());
    }
    if (!cartesian.eri_derivative.empty()) {
      const std::vector<double> eri_derivative = transform_eri(
          cartesian.eri_derivative.data() + coordinate * eri_size, cartesian_nbf, target_aos);
      transformed.eri_derivative.insert(transformed.eri_derivative.end(), eri_derivative.begin(),
                                        eri_derivative.end());
    }
  }
  transformed.nuclear_repulsion = cartesian.nuclear_repulsion;
  transformed.nuclear_repulsion_derivative = cartesian.nuclear_repulsion_derivative;
  return transformed;
}

PackedSphericalEri build_packed_coulomb_eri(const core::System& system, std::size_t maximum_bytes) {
  const bool spherical_output = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
  if ((!spherical_output && system.basis_representation != GENERATIVEQC_BASIS_CARTESIAN) ||
      std::any_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum > 4; }))
    throw std::invalid_argument("packed Coulomb ERIs require a real s/p/d/f/g basis");
  PackedSphericalEri packed(molecule::ao_count(system), maximum_bytes);
  const auto cartesian = expand_cartesian_aos(system);
  const auto store = [&](const auto& orbit, double value) {
    packed.store(orbit[0], orbit[1], orbit[2], orbit[3], value);
  };
  if (!spherical_output) {
    if (cartesian.size() != packed.basis())
      throw std::logic_error("packed Coulomb ERI basis count mismatch");
    const auto offsets = cartesian_shell_offsets(system);
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    const std::size_t nshells = system.shells.size();
    const std::size_t num_pairs =
        (nshells % 2 == 0) ? (nshells / 2) * (nshells + 1) : nshells * ((nshells + 1) / 2);
    const unsigned nthreads = runtime::web_threads::worker_count(num_pairs);
    if (nthreads > 1U) {
      // Enumerate O(nshells^2) shell pairs instead of materializing all O(nshells^4)
      // quartets so preparation stays memory-bounded and single-threaded runs stream directly.
      std::vector<std::array<std::size_t, 2>> shell_pairs;
      bool pairs_ready = true;
      try {
        shell_pairs.reserve(num_pairs);
        for (std::size_t first = 0; first < nshells; ++first)
          for (std::size_t second = 0; second <= first; ++second)
            shell_pairs.push_back({first, second});
      } catch (const std::bad_alloc&) {
        shell_pairs.clear();
        pairs_ready = false;
      }
      if (pairs_ready) {
        runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned total_workers) {
          ValueEriComponents spd;
          std::vector<ValueEriComponent> f;
          for (std::size_t p = tid; p < num_pairs; p += total_workers) {
            const auto [first, second] = shell_pairs[p];
            for (std::size_t q = 0; q <= p; ++q) {
              const auto [third, fourth] = shell_pairs[q];
              const std::array<std::size_t, 4> shells{first, second, third, fourth};
              if (std::any_of(shells.begin(), shells.end(), [&](auto shell) {
                    return system.shells[shell].angular_momentum >= 3;
                  })) {
                build_f_value_eri_shell_quartet(system, cartesian, offsets, shells, f);
                for (const auto& item : f) store(item.indices, item.value);
              } else {
                const auto count =
                    build_value_eri_shell_quartet(system, cartesian, offsets, shells, spd);
                for (std::size_t item = 0; item < count; ++item)
                  store(spd[item].indices, spd[item].value);
              }
            }
          }
        });
        return packed;
      }
    }
#endif
    const auto publish = [&](const auto&, const auto& components, std::size_t count) {
      for (std::size_t item = 0; item < count; ++item)
        store(components[item].indices, components[item].value);
    };
    // The dense Cartesian sink scatters these same representatives to eight
    // permutations; packing changes only storage, not the integral producer.
    for_each_value_eri_shell_quartet(system, cartesian, offsets, publish);
    for_each_f_value_eri_shell_quartet(system, cartesian, publish);
    return packed;
  }
  std::vector<std::size_t> public_offsets;
  const auto spherical = spherical_expansions(system, &public_offsets);
  if (spherical.size() != packed.basis())
    throw std::logic_error("packed Coulomb ERI basis count mismatch");
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  {
    const std::size_t nshells = system.shells.size();
    const std::size_t num_pairs =
        (nshells % 2 == 0) ? (nshells / 2) * (nshells + 1) : nshells * ((nshells + 1) / 2);
    const unsigned nthreads = runtime::web_threads::worker_count(num_pairs);
    if (nthreads > 1U) {
      const auto cart_offsets = cartesian_shell_offsets(system);
      std::vector<std::array<std::size_t, 2>> shell_pairs;
      bool pairs_ready = true;
      try {
        shell_pairs.reserve(num_pairs);
        for (std::size_t first = 0; first < nshells; ++first)
          for (std::size_t second = 0; second <= first; ++second)
            shell_pairs.push_back({first, second});
      } catch (const std::bad_alloc&) {
        shell_pairs.clear();
        pairs_ready = false;
      }
      if (pairs_ready) {
        runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned total_workers) {
          ValueEriComponents spd;
          std::vector<ValueEriComponent> f;
          std::vector<double> projection(10 * 10 * 10 * 10, 0.0);
          for (std::size_t p = tid; p < num_pairs; p += total_workers) {
            const auto [first, second] = shell_pairs[p];
            for (std::size_t q = 0; q <= p; ++q) {
              const auto [third, fourth] = shell_pairs[q];
              const std::array<std::size_t, 4> shells{first, second, third, fourth};
              std::span<const ValueEriComponent> components;
              if (std::any_of(shells.begin(), shells.end(), [&](auto shell) {
                    return system.shells[shell].angular_momentum >= 3;
                  })) {
                build_f_value_eri_shell_quartet(system, cartesian, cart_offsets, shells, f);
                components = f;
              } else {
                const auto count =
                    build_value_eri_shell_quartet(system, cartesian, cart_offsets, shells, spd);
                components = {spd.data(), count};
              }
              std::array<std::size_t, 4> begins{}, extents{};
              std::size_t block_size = 1;
              for (unsigned slot = 0; slot < 4; ++slot) {
                begins[slot] = cart_offsets[shells[slot]];
                extents[slot] = cart_offsets[shells[slot] + 1] - begins[slot];
                block_size *= extents[slot];
              }
              if (projection.size() < block_size) projection.resize(block_size);
              assemble_value_eri_cartesian_block(components, components.size(), begins, extents,
                                                 projection);
              project_value_eri_shell_quartet(shells, public_offsets, spherical, begins, extents,
                                              projection, store);
            }
          }
        });
        return packed;
      }
    }
  }
#endif
  build_spherical_value_eri_shell_quartets(system, cartesian, spherical, public_offsets, store);
  return packed;
}

struct CoulombShellStream::Impl {
  using Quartet = std::array<std::size_t, 4>;
  constexpr static std::size_t cost_classes = 2 * std::numeric_limits<std::size_t>::digits + 1;
#ifdef __EMSCRIPTEN__
  using CacheWord = std::uint64_t;
  // The cache only accepts finite integrals. A reserved NaN bit pattern can
  // identify sparse blocks without spending an extra word on dense blocks.
  constexpr static std::uint64_t sparse_tag = 0x7ff8000000000001ULL;
  constexpr static std::size_t mask_bits = 64;
  constexpr static std::size_t largest_block = 10 * 10 * 10 * 10;  // Cartesian ffff
#else
  using CacheWord = double;
#endif
  struct Pair {
    std::size_t high, low, ao_pairs, primitive_pairs, cost_class;
    double bound;
  };
  struct Scratch {
    ValueEriComponents spd;
    std::vector<ValueEriComponent> f;
    ValueEriCartesianBlock projection;
  };

  static std::size_t triangle(std::size_t extent) { return extent * (extent + 1) / 2; }

  static core::System validated_system(const core::System& system, double cutoff) {
    if (!(cutoff >= 0.0) || !std::isfinite(cutoff) || system.shells.empty() ||
        (system.basis_representation != GENERATIVEQC_BASIS_CARTESIAN &&
         system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL) ||
        std::any_of(system.shells.begin(), system.shells.end(),
                    [](const auto& shell) { return shell.angular_momentum > 3; }))
      throw std::invalid_argument(
          "direct Coulomb ERIs require a real s/p/d/f basis and finite cutoff");
    return system;
  }

  explicit Impl(const core::System& system, double cutoff, std::size_t maximum_bytes)
      : geometry(validated_system(system, cutoff)),
        aos(expand_cartesian_aos(geometry)),
        cart_offsets(cartesian_shell_offsets(geometry)),
        cutoff(cutoff) {
    if (system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL)
      expansion = spherical_expansions(geometry, &public_offsets);
    else
      public_offsets = cart_offsets;
    const auto shell_count = system.shells.size();
    const auto pair_count = checked_product(shell_count, checked_sum(shell_count, 1)) / 2;
    pairs.resize(pair_count);
    std::vector<std::pair<std::size_t, std::size_t>> pair_indices;
    pair_indices.reserve(pair_count);
    for (std::size_t high = 0; high < shell_count; ++high)
      for (std::size_t low = 0; low <= high; ++low) pair_indices.emplace_back(high, low);
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    const unsigned diag_threads = runtime::web_threads::worker_count(pair_count);
    if (diag_threads > 1U) {
      runtime::web_threads::run_parallel(diag_threads, [&](unsigned tid, unsigned total_workers) {
        Scratch scratch;
        for (std::size_t idx = tid; idx < pair_count; idx += total_workers) {
          const auto [high, low] = pair_indices[idx];
          const auto high_count = public_offsets[high + 1] - public_offsets[high];
          double norm_squared = 0.0;
          if (cutoff > 0.0) {
            evaluate({high, low, high, low}, scratch, [&](const auto& ao, double eri) {
              if (ao[0] == ao[2] && ao[1] == ao[3]) {
                if (!std::isfinite(eri)) throw std::runtime_error("nonfinite Schwarz diagonal");
                norm_squared = std::max(norm_squared, std::abs(eri));
              }
            });
          }
          const auto low_count = public_offsets[low + 1] - public_offsets[low];
          const auto primitive_pairs = checked_product(system.shells[high].primitives.size(),
                                                       system.shells[low].primitives.size());
          pairs[idx] = {high,
                        low,
                        high == low ? triangle(high_count) : high_count * low_count,
                        primitive_pairs,
                        static_cast<std::size_t>(std::bit_width(primitive_pairs)),
                        std::sqrt(norm_squared)};
        }
      });
    } else
#endif
    {
      Scratch scratch;
      for (std::size_t idx = 0; idx < pair_count; ++idx) {
        const auto [high, low] = pair_indices[idx];
        const auto high_count = public_offsets[high + 1] - public_offsets[high];
        double norm_squared = 0.0;
        if (cutoff > 0.0) {
          // The maximum (ab|ab) must be in the PUBLIC AO representation:
          // Cartesian diagonals need not bound a spherical linear combination.
          evaluate({high, low, high, low}, scratch, [&](const auto& ao, double eri) {
            if (ao[0] == ao[2] && ao[1] == ao[3]) {
              if (!std::isfinite(eri)) throw std::runtime_error("nonfinite Schwarz diagonal");
              norm_squared = std::max(norm_squared, std::abs(eri));
            }
          });
        }
        const auto low_count = public_offsets[low + 1] - public_offsets[low];
        const auto primitive_pairs = checked_product(system.shells[high].primitives.size(),
                                                     system.shells[low].primitives.size());
        pairs[idx] = {high,
                      low,
                      high == low ? triangle(high_count) : high_count * low_count,
                      primitive_pairs,
                      static_cast<std::size_t>(std::bit_width(primitive_pairs)),
                      std::sqrt(norm_squared)};
      }
    }
    // In decreasing norm order, a failing bound also excludes the rest of
    // that row. Retained blocks follow a density-independent orbit order.
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const Pair& left, const Pair& right) { return left.bound > right.bound; });
    plan_cache(maximum_bytes / sizeof(CacheWord));
    if (cache_capacity) {
      cache.reset(new (std::nothrow) CacheWord[cache_capacity]);
      if (!cache) cache_capacity = 0;
    }
    if (cache) {
      for (std::size_t rank = 0; rank < cost_classes; ++rank) {
        if (cache_ends[rank] > cache_offsets[rank]) active_ranks.push_back(rank);
      }
    }
  }

  std::size_t basis() const noexcept { return public_offsets.back(); }

  std::size_t live_end(std::size_t row) const {
    if (cutoff == 0.0) return pairs.size();
    const auto first = pairs.begin() + row;
    const auto end = std::partition_point(first, pairs.end(), [&](const Pair& ket) {
      return pairs[row].bound * ket.bound >= cutoff;
    });
    return static_cast<std::size_t>(end - pairs.begin());
  }

  std::size_t quartet_extent(std::size_t row, std::size_t column) const {
    const auto bra = pairs[row].ao_pairs;
    return row == column ? triangle(bra) : bra * pairs[column].ao_pairs;
  }

  std::size_t cache_extent(std::size_t limit) const {
    // Allocate only whole retained blocks, and only for actual live source
    // work. Sparse systems can require far less than the configured budget.
    if (!limit) return 0;
    std::size_t count = 0;
    for (std::size_t row = 0; row < pairs.size(); ++row)
      for (std::size_t column = row, end = live_end(row); column < end; ++column) {
        const auto elements = quartet_extent(row, column);
        if (elements > limit - count) return count;
        count += elements;
      }
    return count;
  }

  /** Keep high primitive-product cost per stored AO value. Buckets need no
   * per-quartet metadata, and traversal and summation order do not change.
   * For a very large live orbit domain, bound planning by retaining a prefix.
   */
  void plan_cache(std::size_t limit) {
    if (!limit) return;
    std::array<std::size_t, cost_classes> sizes{};
    std::size_t planning_work_left = 16U << 20;
    for (std::size_t row = 0; row < pairs.size(); ++row) {
      const auto end = live_end(row);
      if (end - row > planning_work_left) {
        sizes.fill(0);
        sizes[0] = cache_extent(limit);
        break;
      }
      planning_work_left -= end - row;
      for (std::size_t column = row; column < end; ++column) {
        auto& size = sizes[pairs[row].cost_class + pairs[column].cost_class];
        size += std::min(quartet_extent(row, column), limit - size);
      }
    }
    prefix_cache = sizes[0] != 0;
    for (std::size_t rank = cost_classes; rank-- > 0;) {
      const auto length = std::min(sizes[rank], limit - cache_capacity);
      cache_offsets[rank] = cache_capacity;
      cache_capacity += length;
      cache_ends[rank] = cache_capacity;
    }
  }

  template <class Publish>
  void evaluate(const Quartet& shells, Scratch& scratch, const Publish& publish) const {
    std::span<const ValueEriComponent> components;
    if (std::any_of(shells.begin(), shells.end(),
                    [&](auto shell) { return geometry.shells[shell].angular_momentum == 3; })) {
      build_f_value_eri_shell_quartet(geometry, aos, cart_offsets, shells, scratch.f);
      components = scratch.f;
    } else {
      const auto count =
          build_value_eri_shell_quartet(geometry, aos, cart_offsets, shells, scratch.spd);
      components = {scratch.spd.data(), count};
    }
    if (expansion.empty()) {
      for (const auto& component : components) publish(component.indices, component.value);
    } else {
      Quartet begins{}, extents{};
      for (unsigned slot = 0; slot < 4; ++slot) {
        begins[slot] = cart_offsets[shells[slot]];
        extents[slot] = cart_offsets[shells[slot] + 1] - begins[slot];
      }
      assemble_value_eri_cartesian_block(components, components.size(), begins, extents,
                                         scratch.projection);
      project_value_eri_shell_quartet(shells, public_offsets, expansion, begins, extents,
                                      scratch.projection, publish);
    }
  }

#ifdef __EMSCRIPTEN__
  /** Encode only exact +0.0; preserve every other FP64 bit pattern. The cold
   * and warm visits both admit blocks against their worst-case dense extent,
   * so they make identical capacity decisions even after sparse blocks shrink.
   */
  static std::size_t compress_block(std::uint64_t* data, std::size_t count) {
    if (count < 4) return count;
    const auto metadata = 1 + (count + mask_bits - 1) / mask_bits;
    const auto zeros = static_cast<std::size_t>(std::count(data, data + count, 0ULL));
    if (zeros <= metadata) return count;
    std::array<std::uint64_t, (largest_block + mask_bits - 1) / mask_bits> mask;
    std::fill_n(mask.begin(), metadata - 1, 0ULL);
    std::size_t nonzero = 0;
    for (std::size_t item = 0; item < count; ++item) {
      if (data[item] == 0) continue;
      mask[item / mask_bits] |= std::uint64_t{1} << (item % mask_bits);
      data[nonzero++] = data[item];
    }
    std::memmove(data + metadata, data, nonzero * sizeof(*data));
    data[0] = sparse_tag;
    std::copy_n(mask.begin(), metadata - 1, data + 1);
    return metadata + nonzero;
  }
#endif

  struct Chunk {
    std::size_t row_begin{};
    std::size_t col_begin{};
    std::size_t quartet_count{};
    std::size_t cursor_offset{};
    bool has_disk_spill{};
  };

  // Replay one contiguous chunk of live quartets starting from saved cursors.
  // When `allow_disk` is false, this chunk is guaranteed to have no OPFS disk
  // spills and can execute concurrently across worker threads with zero locks.
  void replay_chunk(const Chunk& chunk, unsigned tid, const ParallelSink& sink,
                    Scratch& local_scratch, std::array<std::size_t, cost_classes>& local_cursors,
                    Work& local_work, bool allow_disk, std::uint64_t& spilled_quartets) const {
#ifndef __EMSCRIPTEN__
    (void)allow_disk;
    (void)spilled_quartets;
#endif
    // Initialize every rank cursor to its empty-bucket offset first so ranks
    // absent from `active_ranks` have `cache_ends[rank] - cursor == 0`.
    local_cursors = cache_offsets;
    const std::size_t ar = active_ranks.size();
    for (std::size_t k = 0; k < ar; ++k) {
      local_cursors[active_ranks[k]] = chunk_cursors[chunk.cursor_offset + k];
    }
    std::size_t row = chunk.row_begin;
    std::size_t col = chunk.col_begin;
    std::size_t remaining = chunk.quartet_count;
    while (remaining > 0) {
      const auto& bra = pairs[row];
      const auto end = live_end(row);
      while (col < end && remaining > 0) {
        const auto& ket = pairs[col];
        const Quartet shells{bra.high, bra.low, ket.high, ket.low};
        const auto count = quartet_extent(row, col);
        const auto rank = prefix_cache ? 0 : bra.cost_class + ket.cost_class;
        auto& cursor = local_cursors[rank];
        const bool retained = cache && count <= cache_ends[rank] - cursor;
#ifdef __EMSCRIPTEN__
        if (!retained && allow_disk) {
          const auto values = disk.take(count);
          if (!values.empty()) {
            std::size_t item = 0;
            for_each_shell_orbit(public_offsets, shells,
                                 [&](const auto& ao) { sink(tid, ao, values[item++]); });
            ++spilled_quartets;
            ++col;
            --remaining;
            continue;
          }
        }
        if (retained && cache[cursor] == sparse_tag) {
          const auto* block = cache.get() + cursor;
          const auto* masks = block + 1;
          cursor += 1 + (count + mask_bits - 1) / mask_bits;
          std::size_t item = 0;
          for_each_shell_orbit(public_offsets, shells, [&](const auto& ao) {
            const bool live = (masks[item / mask_bits] >> (item % mask_bits)) & 1U;
            ++item;
            sink(tid, ao, live ? std::bit_cast<double>(cache[cursor++]) : 0.0);
          });
          ++local_work.compressed_quartets;
          ++local_work.cached_quartets;
          ++col;
          --remaining;
          continue;
        }
#endif
        if (retained) {
          for_each_shell_orbit(public_offsets, shells, [&](const auto& ao) {
            sink(tid, ao, std::bit_cast<double>(cache[cursor++]));
          });
          ++local_work.cached_quartets;
        } else {
          evaluate(shells, local_scratch, [&](const auto& ao, double eri) { sink(tid, ao, eri); });
          ++local_work.computed_quartets;
          local_work.computed_primitive_quartets +=
              std::uint64_t{bra.primitive_pairs} * ket.primitive_pairs;
        }
        ++col;
        --remaining;
      }
      if (remaining > 0) {
        ++row;
        col = row;
      }
    }
  }

  Work visit_impl(unsigned sink_threads, const ParallelSink& sink) const {
    const bool parallel_sink = sink_threads > 1U;
    Work work;
#ifdef __EMSCRIPTEN__
    std::uint64_t spilled_quartets = 0;
#endif
    // Fast parallel warm replay using chunk checkpoints recorded on the cold pass.
    if (cache_ready && parallel_sink) {
#ifdef __EMSCRIPTEN__
      disk.rewind_read();
#endif
      work.screened_quartets = cached_screened_quartets;
      if (!chunks.empty()) {
        const bool has_tail_spill = chunks.back().has_disk_spill;
        const std::size_t parallel_count = has_tail_spill ? chunks.size() - 1 : chunks.size();
        if (parallel_count > 0) {
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
          const unsigned warm_workers =
              std::min(sink_threads, runtime::web_threads::worker_count(parallel_count));
#else
          const unsigned warm_workers = 1U;
#endif
          if (warm_workers > 1U) {
            std::vector<Work> worker_work(warm_workers);
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
            runtime::web_threads::run_parallel(
                warm_workers, [&](unsigned tid, unsigned total_workers) {
                  Scratch local_scratch;
                  std::array<std::size_t, cost_classes> local_cursors{};
                  std::uint64_t unused_spilled = 0;
                  auto& local_w = worker_work[tid];
                  for (std::size_t ci = tid; ci < parallel_count; ci += total_workers) {
                    replay_chunk(chunks[ci], tid, sink, local_scratch, local_cursors, local_w,
                                 false, unused_spilled);
                  }
                });
#endif
            for (const auto& lw : worker_work) {
              work.computed_quartets += lw.computed_quartets;
              work.cached_quartets += lw.cached_quartets;
              work.computed_primitive_quartets += lw.computed_primitive_quartets;
#ifdef __EMSCRIPTEN__
              work.compressed_quartets += lw.compressed_quartets;
#endif
            }
          } else {
            Scratch local_scratch;
            std::array<std::size_t, cost_classes> local_cursors{};
            std::uint64_t unused_spilled = 0;
            for (std::size_t ci = 0; ci < parallel_count; ++ci) {
              replay_chunk(chunks[ci], 0U, sink, local_scratch, local_cursors, work, false,
                           unused_spilled);
            }
          }
        }
        if (has_tail_spill) {
          Scratch local_scratch;
          std::array<std::size_t, cost_classes> local_cursors{};
          std::uint64_t tail_spilled = 0;
          replay_chunk(chunks.back(), 0U, sink, local_scratch, local_cursors, work, true,
                       tail_spilled);
#ifdef __EMSCRIPTEN__
          spilled_quartets += tail_spilled;
#endif
        }
      }
#ifdef __EMSCRIPTEN__
      runtime::df_progress::number("disk_replayed_shell_quartets", spilled_quartets);
#endif
      return work;
    }

    Scratch scratch;
    auto cursors = cache_offsets;
    constexpr std::size_t kMaxChunks = 1024;
    std::size_t chunk_stride = 32;
    bool any_disk_spill = false;
    if (!cache_ready) {
      chunks.clear();
      chunk_cursors.clear();
      cached_screened_quartets = 0;
    }
    const auto record_quartet = [&](std::size_t row, std::size_t col, bool spilled,
                                    const std::array<std::size_t, cost_classes>& cursors_before) {
      if (cache_ready) return;
      if (spilled) any_disk_spill = true;
      const bool tail_spill = any_disk_spill;
      const bool need_new_chunk = chunks.empty() || (tail_spill && !chunks.back().has_disk_spill) ||
                                  (!tail_spill && chunks.back().quartet_count >= chunk_stride);
      if (need_new_chunk) {
        if (!tail_spill && chunks.size() >= kMaxChunks) {
          // Pairwise compaction bounds checkpoint metadata to O(kMaxChunks * active_ranks)
          // (~150 KB) even for tens of millions of small quartets.
          std::vector<Chunk> merged;
          std::vector<std::size_t> merged_cursors;
          const std::size_t ar = active_ranks.size();
          merged.reserve((chunks.size() + 1) / 2 + 1);
          merged_cursors.reserve(merged.capacity() * ar);
          for (std::size_t i = 0; i < chunks.size();) {
            Chunk c = chunks[i];
            if (!c.has_disk_spill && i + 1 < chunks.size() && !chunks[i + 1].has_disk_spill) {
              c.quartet_count += chunks[i + 1].quartet_count;
              i += 2;
            } else {
              ++i;
            }
            const std::size_t new_off = merged_cursors.size();
            if (ar) {
              merged_cursors.insert(
                  merged_cursors.end(),
                  chunk_cursors.begin() + static_cast<std::ptrdiff_t>(c.cursor_offset),
                  chunk_cursors.begin() + static_cast<std::ptrdiff_t>(c.cursor_offset + ar));
            }
            c.cursor_offset = new_off;
            merged.push_back(c);
          }
          chunks = std::move(merged);
          chunk_cursors = std::move(merged_cursors);
          chunk_stride *= 2;
        }
        const std::size_t off = chunk_cursors.size();
        for (const auto r : active_ranks) chunk_cursors.push_back(cursors_before[r]);
        chunks.push_back({row, col, 0, off, tail_spill});
      }
      ++chunks.back().quartet_count;
    };
#ifdef __EMSCRIPTEN__
    if (cache_ready)
      disk.rewind_read();
    else
      disk.restart_write();
#endif
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    const unsigned pool_cap = runtime::web_threads::worker_count(pairs.size());
    const unsigned nthreads = parallel_sink ? std::min(sink_threads, pool_cap) : pool_cap;
    struct PendingQuartet {
      std::size_t row, column, count, rank;
      Quartet shells;
    };
    // Bound batch scratch both by quartet count and total ERI elements (~2 MiB)
    // and fall back cleanly to serial streaming if optional batch scratch cannot
    // be allocated, so an admitted shell-direct build never aborts on scratch OOM.
    constexpr std::size_t kMaxPendingElements = std::size_t{262144};
    std::size_t batch_limit = nthreads > 1U ? std::size_t{64} * nthreads : 0;
    std::size_t pending_elements = 0;
    std::vector<PendingQuartet> pending;
    std::vector<std::vector<double>> batch_values;
    if (batch_limit) {
      try {
        pending.reserve(batch_limit);
        batch_values.resize(batch_limit);
      } catch (const std::bad_alloc&) {
        pending.clear();
        batch_values.clear();
        batch_limit = 0;
      }
    }
    const auto flush_pending_serial = [&] {
      for (const auto& item : pending) {
        const auto& bra = pairs[item.row];
        const auto& ket = pairs[item.column];
        auto& cursor = cursors[item.rank];
        const bool retained = !cache_ready && cache && item.count <= cache_ends[item.rank] - cursor;
#ifdef __EMSCRIPTEN__
        std::span<double> spill;
        if (!retained && !cache_ready) spill = disk.append(item.count);
        const bool spilled = !spill.empty();
        const auto begin = cursor;
        std::size_t pos = 0;
#else
        constexpr bool spilled = false;
#endif
        record_quartet(item.row, item.column, spilled, cursors);
        evaluate(item.shells, scratch, [&](const auto& ao, double eri) {
          if (retained) {
            cache[cursor++] = std::bit_cast<CacheWord>(eri);
#ifdef __EMSCRIPTEN__
            if (cache[cursor - 1] == sparse_tag)
              throw std::runtime_error("nonfinite shell direct Coulomb integral");
#endif
          }
#ifdef __EMSCRIPTEN__
          if (!spill.empty()) spill[pos++] = eri;
#endif
          sink(0U, ao, eri);
        });
#ifdef __EMSCRIPTEN__
        if (retained) {
          const auto length = compress_block(cache.get() + begin, item.count);
          cursor = begin + length;
          if (length < item.count) ++work.compressed_quartets;
        }
#endif
        ++work.computed_quartets;
        work.computed_primitive_quartets +=
            std::uint64_t{bra.primitive_pairs} * ket.primitive_pairs;
      }
      pending.clear();
      pending_elements = 0;
    };
    const auto flush_pending = [&] {
      if (pending.empty()) return;
      const std::size_t batch_size = pending.size();
      const unsigned active_workers =
          std::min(nthreads, runtime::web_threads::worker_count(batch_size));
#ifdef __EMSCRIPTEN__
      const bool need_batch_values = !parallel_sink || !cache_ready;
#else
      const bool need_batch_values = !parallel_sink || (!cache_ready && cache != nullptr);
#endif
      if (need_batch_values) {
        try {
          if (batch_values.size() < batch_size) batch_values.resize(batch_size);
          for (std::size_t idx = 0; idx < batch_size; ++idx) {
            batch_values[idx].clear();
            batch_values[idx].reserve(pending[idx].count);
          }
        } catch (const std::bad_alloc&) {
          std::vector<std::vector<double>>().swap(batch_values);
          batch_limit = 0;
          flush_pending_serial();
          return;
        }
      }
      runtime::web_threads::run_parallel(active_workers, [&](unsigned tid, unsigned total_workers) {
        Scratch local_scratch;
        for (std::size_t idx = tid; idx < batch_size; idx += total_workers) {
          if (need_batch_values) {
            auto& out = batch_values[idx];
            if (parallel_sink) {
              evaluate(pending[idx].shells, local_scratch, [&](const auto& ao, double eri) {
                out.push_back(eri);
                sink(tid, ao, eri);
              });
            } else {
              evaluate(pending[idx].shells, local_scratch,
                       [&](const auto&, double eri) { out.push_back(eri); });
            }
          } else {
            evaluate(pending[idx].shells, local_scratch,
                     [&](const auto& ao, double eri) { sink(tid, ao, eri); });
          }
        }
      });
      for (std::size_t idx = 0; idx < batch_size; ++idx) {
        const auto& item = pending[idx];
        const auto& bra = pairs[item.row];
        const auto& ket = pairs[item.column];
        auto& cursor = cursors[item.rank];
        const bool retained = !cache_ready && cache && item.count <= cache_ends[item.rank] - cursor;
#ifdef __EMSCRIPTEN__
        std::span<double> spill;
        if (!retained && !cache_ready) spill = disk.append(item.count);
        const bool spilled = !spill.empty();
#else
        constexpr bool spilled = false;
#endif
        record_quartet(item.row, item.column, spilled, cursors);
        const auto begin = cursor;
        if (need_batch_values) {
          const auto& vals = batch_values[idx];
          if (!parallel_sink) {
            std::size_t pos = 0;
            for_each_shell_orbit(public_offsets, item.shells, [&](const auto& ao) {
              const double eri = vals[pos];
              if (retained) {
                cache[cursor++] = std::bit_cast<CacheWord>(eri);
#ifdef __EMSCRIPTEN__
                if (cache[cursor - 1] == sparse_tag)
                  throw std::runtime_error("nonfinite shell direct Coulomb integral");
#endif
              }
#ifdef __EMSCRIPTEN__
              if (!spill.empty()) spill[pos] = eri;
#endif
              sink(0U, ao, eri);
              ++pos;
            });
          } else {
            // Worker threads already contracted `sink(tid, ao, eri)` in parallel;
            // only commit retained/spilled values on the main thread.
            if (retained) {
              for (std::size_t pos = 0; pos < item.count; ++pos) {
                cache[cursor++] = std::bit_cast<CacheWord>(vals[pos]);
#ifdef __EMSCRIPTEN__
                if (cache[cursor - 1] == sparse_tag)
                  throw std::runtime_error("nonfinite shell direct Coulomb integral");
#endif
              }
            }
#ifdef __EMSCRIPTEN__
            if (!spill.empty()) {
              std::copy_n(vals.data(), item.count, spill.data());
            }
#endif
          }
#ifdef __EMSCRIPTEN__
          if (retained) {
            const auto length = compress_block(cache.get() + begin, item.count);
            cursor = begin + length;
            if (length < item.count) ++work.compressed_quartets;
          }
#else
          (void)begin;
#endif
        }
        ++work.computed_quartets;
        work.computed_primitive_quartets +=
            std::uint64_t{bra.primitive_pairs} * ket.primitive_pairs;
      }
      pending.clear();
      pending_elements = 0;
    };
#endif
    for (std::size_t row = 0; row < pairs.size(); ++row) {
      const auto& bra = pairs[row];
      const auto end = live_end(row);
      work.screened_quartets += pairs.size() - end;
      for (std::size_t column = row; column < end; ++column) {
        const auto& ket = pairs[column];
        const Quartet shells{bra.high, bra.low, ket.high, ket.low};
        const auto count = quartet_extent(row, column);
        const auto rank = prefix_cache ? 0 : bra.cost_class + ket.cost_class;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
        if (batch_limit && !cache_ready) {
          if (!pending.empty() && pending_elements + count > kMaxPendingElements) flush_pending();
          if (batch_limit) {
            pending.push_back({row, column, count, rank, shells});
            pending_elements += count;
            if (pending.size() >= batch_limit || pending_elements >= kMaxPendingElements)
              flush_pending();
            continue;
          }
        }
#endif
        auto& cursor = cursors[rank];
        const bool retained = cache && count <= cache_ends[rank] - cursor;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
        // Preserve exact canonical orbit order on serial warm `visit()` when
        // cached/spilled quartets interleave with recomputed uncached quartets.
        if (cache_ready && batch_limit && !pending.empty() && retained) flush_pending();
#endif
#ifdef __EMSCRIPTEN__
        std::span<double> spill;
        if (!retained) {
          if (cache_ready) {
            const auto values = disk.take(count);
            if (!values.empty()) {
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
              // Flush pending recomputed misses only when disk replay actually
              // returns a block, preserving canonical order without breaking
              // batching when no OPFS disk handle is attached.
              if (batch_limit && !pending.empty()) flush_pending();
#endif
              std::size_t item = 0;
              for_each_shell_orbit(public_offsets, shells,
                                   [&](const auto& ao) { sink(0U, ao, values[item++]); });
              ++spilled_quartets;
              continue;
            }
          } else {
            spill = disk.append(count);
          }
        }
        if (cache_ready && retained && cache[cursor] == sparse_tag) {
          const auto* block = cache.get() + cursor;
          const auto* masks = block + 1;
          cursor += 1 + (count + mask_bits - 1) / mask_bits;
          std::size_t item = 0;
          for_each_shell_orbit(public_offsets, shells, [&](const auto& ao) {
            const bool live = (masks[item / mask_bits] >> (item % mask_bits)) & 1U;
            ++item;
            sink(0U, ao, live ? std::bit_cast<double>(cache[cursor++]) : 0.0);
          });
          ++work.compressed_quartets;
          ++work.cached_quartets;
          continue;
        }
#endif
        if (cache_ready && retained) {
          for_each_shell_orbit(public_offsets, shells, [&](const auto& ao) {
            sink(0U, ao, std::bit_cast<double>(cache[cursor++]));
          });
          ++work.cached_quartets;
        } else {
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
          if (batch_limit) {
            if (!pending.empty() && pending_elements + count > kMaxPendingElements) flush_pending();
            if (batch_limit) {
              pending.push_back({row, column, count, rank, shells});
              pending_elements += count;
              if (pending.size() >= batch_limit || pending_elements >= kMaxPendingElements)
                flush_pending();
              continue;
            }
          }
#endif
#ifdef __EMSCRIPTEN__
          const bool spilled = !spill.empty();
          const auto begin = cursor;
          std::size_t item = 0;
#else
          constexpr bool spilled = false;
#endif
          record_quartet(row, column, spilled, cursors);
          evaluate(shells, scratch, [&](const auto& ao, double eri) {
            if (retained) cache[cursor++] = std::bit_cast<CacheWord>(eri);
#ifdef __EMSCRIPTEN__
            if (retained && cache[cursor - 1] == sparse_tag)
              throw std::runtime_error("nonfinite shell direct Coulomb integral");
            if (!spill.empty()) spill[item++] = eri;
#endif
            sink(0U, ao, eri);
          });
#ifdef __EMSCRIPTEN__
          if (retained) {
            const auto length = compress_block(cache.get() + begin, count);
            cursor = begin + length;
            if (length < count) ++work.compressed_quartets;
          }
#endif
          ++work.computed_quartets;
          work.computed_primitive_quartets +=
              std::uint64_t{bra.primitive_pairs} * ket.primitive_pairs;
        }
      }
    }
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    flush_pending();
#endif
#ifdef __EMSCRIPTEN__
    if (!cache_ready) disk.finish_write();
    runtime::df_progress::number("disk_replayed_shell_quartets", spilled_quartets);
#endif
    if (!cache_ready) cached_screened_quartets = work.screened_quartets;
    cache_ready = true;
    return work;
  }

  Work visit(const Sink& sink) const {
    return visit_impl(1U, [&](unsigned, const auto& ao, double eri) { sink(ao, eri); });
  }

  Work visit_parallel(unsigned max_threads, const ParallelSink& sink) const {
    return visit_impl(max_threads > 0U ? max_threads : 1U, sink);
  }

  core::System geometry;
  std::vector<AoView> aos;
  std::vector<std::size_t> cart_offsets, public_offsets;
  std::vector<GlobalAoExpansion> expansion;
  std::vector<Pair> pairs;
  double cutoff;
  std::size_t cache_capacity{};
  std::array<std::size_t, cost_classes> cache_offsets{}, cache_ends{};
  std::unique_ptr<CacheWord[]> cache;
  bool prefix_cache{};
  std::vector<std::size_t> active_ranks;
  mutable std::vector<Chunk> chunks;
  mutable std::vector<std::size_t> chunk_cursors;
  mutable std::uint64_t cached_screened_quartets{};
  mutable bool cache_ready{};
#ifdef __EMSCRIPTEN__
  mutable web_eri_scratch::Blocks disk;
#endif
};

CoulombShellStream::CoulombShellStream(const core::System& system, double cutoff,
                                       std::size_t cache_bytes)
    : impl_(std::make_unique<Impl>(system, cutoff, cache_bytes)) {}
CoulombShellStream::~CoulombShellStream() = default;
std::size_t CoulombShellStream::basis() const noexcept { return impl_->basis(); }
std::size_t CoulombShellStream::capacity_bytes() const noexcept {
  auto bytes = impl_->cache_capacity * sizeof(Impl::CacheWord) +
               impl_->pairs.capacity() * sizeof(Impl::Pair) +
               impl_->chunks.capacity() * sizeof(Impl::Chunk) +
               impl_->chunk_cursors.capacity() * sizeof(std::size_t);
#ifdef __EMSCRIPTEN__
  bytes += impl_->disk.resident_bytes();
#endif
  return bytes;
}
CoulombShellStream::Work CoulombShellStream::visit(const Sink& sink) const {
  return impl_->visit(sink);
}
CoulombShellStream::Work CoulombShellStream::visit_parallel(unsigned max_threads,
                                                            const ParallelSink& sink) const {
  return impl_->visit_parallel(max_threads, sink);
}

// Pure-double, multi-threaded Helgaker-Taylor shell-pair engine for one-electron S, T, V, optional
// pVp (X2C), and exact analytic nuclear derivatives for all shells up to l <= 6.
// Eliminates per-AO dynamic Jet heap allocations and single-threaded loops while preserving
// full FP64 machine precision (< 1e-13 vs the independent Jet reference).
void build_one_electron_helgaker_cpu(
    const core::System& system, const std::vector<AoView>& aos, bool include_derivatives,
    bool include_pvp, std::vector<double>& overlap, std::vector<double>* kinetic_out,
    std::vector<double>* nuclear_out, std::vector<double>* hcore_out, std::vector<double>* pvp_out,
    std::vector<double>* overlap_deriv, std::vector<double>* kinetic_deriv,
    std::vector<double>* nuclear_deriv, std::vector<double>* hcore_deriv,
    std::vector<double>* pvp_deriv) {
  const std::size_t n = aos.size();
  const std::size_t n2 = n * n;
  const std::size_t natoms = system.atoms.size();
  const std::size_t ncoord = include_derivatives ? natoms * 3 : 0;

  overlap.assign(n2, 0.0);
  if (kinetic_out) kinetic_out->assign(n2, 0.0);
  if (nuclear_out) nuclear_out->assign(n2, 0.0);
  if (hcore_out) hcore_out->assign(n2, 0.0);
  if (pvp_out && include_pvp) pvp_out->assign(n2, 0.0);
  if (include_derivatives) {
    if (overlap_deriv) overlap_deriv->assign(ncoord * n2, 0.0);
    if (kinetic_deriv) kinetic_deriv->assign(ncoord * n2, 0.0);
    if (nuclear_deriv) nuclear_deriv->assign(ncoord * n2, 0.0);
    if (hcore_deriv) hcore_deriv->assign(ncoord * n2, 0.0);
    if (pvp_deriv && include_pvp) pvp_deriv->assign(ncoord * n2, 0.0);
  }

  const auto spans = group_cartesian_shells(system);
  const std::size_t nsh = spans.size();
  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(nsh * (nsh + 1) / 2);
  for (std::size_t si = 0; si < nsh; ++si) {
    for (std::size_t sj = si; sj < nsh; ++sj) shell_pairs.emplace_back(si, sj);
  }

  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    std::array<HermiteVal, 3> h;
    CoulombAuxVal aux;
    std::vector<double> r_sum_data;
    double boys_buf[24];
    std::vector<double> s_blk, t_blk, v_blk, w_blk;
    std::vector<double> ds_blk, dt_blk, dv_blk, dw_blk;

    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const auto [si, sj] = shell_pairs[idx];
      const auto& sp_i = spans[si];
      const auto& sp_j = spans[sj];
      const core::Shell& sh_i = system.shells[si];
      const core::Shell& sh_j = system.shells[sj];
      const std::size_t atom_a = sh_i.atom_index;
      const std::size_t atom_b = sh_j.atom_index;
      const auto& pos_a = system.atoms[atom_a].position;
      const auto& pos_b = system.atoms[atom_b].position;
      const double dx_ab = pos_a[0] - pos_b[0];
      const double dy_ab = pos_a[1] - pos_b[1];
      const double dz_ab = pos_a[2] - pos_b[2];
      const double ab2 = dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab;

      const unsigned la = sp_i.angular_momentum;
      const unsigned lb = sp_j.angular_momentum;
      const unsigned extra_a = (include_pvp ? 1U : 0U) + (include_derivatives ? 1U : 0U);
      const unsigned extra_b = std::max(2U, extra_a);
      const unsigned max_i = la + extra_a;
      const unsigned max_j = lb + extra_b;
      const unsigned value_v_ang = la + lb + (include_pvp ? 2U : 0U);
      const unsigned max_v_ang = value_v_ang + (include_derivatives ? 1U : 0U);
      const unsigned value_dim = value_v_ang + 1;

      const std::size_t ni = sp_i.ao_count;
      const std::size_t nj = sp_j.ao_count;
      const std::size_t nij = ni * nj;
      s_blk.assign(nij, 0.0);
      t_blk.assign(nij, 0.0);
      v_blk.assign(nij, 0.0);
      if (include_pvp) w_blk.assign(nij, 0.0);
      if (include_derivatives) {
        ds_blk.assign(ncoord * nij, 0.0);
        dt_blk.assign(ncoord * nij, 0.0);
        dv_blk.assign(ncoord * nij, 0.0);
        if (include_pvp) dw_blk.assign(ncoord * nij, 0.0);
      }

      for (const core::Primitive& pi : sh_i.primitives) {
        const double alpha = pi.exponent;
        for (const core::Primitive& pj : sh_j.primitives) {
          const double beta = pj.exponent;
          const double p = alpha + beta;
          const double mu = alpha * beta / p;
          if (mu * ab2 > 746.0) continue;
          const double prim_c = pi.coefficient * pj.coefficient;
          if (prim_c == 0.0) continue;

          const double px = (alpha * pos_a[0] + beta * pos_b[0]) / p;
          const double py = (alpha * pos_a[1] + beta * pos_b[1]) / p;
          const double pz = (alpha * pos_a[2] + beta * pos_b[2]) / p;
          h[0].fill(max_i, max_j, px, pos_a[0], pos_b[0], alpha, beta);
          h[1].fill(max_i, max_j, py, pos_a[1], pos_b[1], alpha, beta);
          h[2].fill(max_i, max_j, pz, pos_a[2], pos_b[2], alpha, beta);

          const double st_pref = prim_c * std::pow(std::numbers::pi / p, 1.5);
          const double v_pref_base = prim_c * (2.0 * std::numbers::pi / p);

          auto t_1d = [&](unsigned axis, unsigned ia, unsigned ib) -> double {
            double v = beta * (2.0 * static_cast<double>(ib) + 1.0) * h[axis].at(ia, ib, 0) -
                       2.0 * beta * beta * h[axis].at(ia, ib + 2, 0);
            if (ib >= 2) {
              v -= 0.5 * static_cast<double>(ib * (ib - 1)) * h[axis].at(ia, ib - 2, 0);
            }
            return v;
          };
          auto ds_1d_a = [&](unsigned axis, unsigned ia, unsigned ib) -> double {
            double v = 2.0 * alpha * h[axis].at(ia + 1, ib, 0);
            if (ia > 0) v -= static_cast<double>(ia) * h[axis].at(ia - 1, ib, 0);
            return v;
          };
          auto dt_1d_a = [&](unsigned axis, unsigned ia, unsigned ib) -> double {
            double v = 2.0 * alpha * t_1d(axis, ia + 1, ib);
            if (ia > 0) v -= static_cast<double>(ia) * t_1d(axis, ia - 1, ib);
            return v;
          };

          // Overlap & kinetic values (+ analytic derivatives).
          for (std::size_t li = 0; li < ni; ++li) {
            const auto& ang_a = aos[sp_i.ao_begin + li].angular;
            const unsigned ax = ang_a[0], ay = ang_a[1], az = ang_a[2];
            for (std::size_t lj = 0; lj < nj; ++lj) {
              const auto& ang_b = aos[sp_j.ao_begin + lj].angular;
              const unsigned bx = ang_b[0], by = ang_b[1], bz = ang_b[2];
              const std::size_t loc = li * nj + lj;
              const double sx = h[0].at(ax, bx, 0);
              const double sy = h[1].at(ay, by, 0);
              const double sz = h[2].at(az, bz, 0);
              const double tx = t_1d(0, ax, bx);
              const double ty = t_1d(1, ay, by);
              const double tz = t_1d(2, az, bz);
              s_blk[loc] += st_pref * sx * sy * sz;
              t_blk[loc] += st_pref * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
              if (include_derivatives && atom_a != atom_b) {
                const double dsx = ds_1d_a(0, ax, bx);
                const double dsy = ds_1d_a(1, ay, by);
                const double dsz = ds_1d_a(2, az, bz);
                const double dtx = dt_1d_a(0, ax, bx);
                const double dty = dt_1d_a(1, ay, by);
                const double dtz = dt_1d_a(2, az, bz);
                const double dsa[3] = {st_pref * dsx * sy * sz, st_pref * sx * dsy * sz,
                                       st_pref * sx * sy * dsz};
                const double dta[3] = {
                    st_pref * (dtx * sy * sz + dsx * ty * sz + dsx * sy * tz),
                    st_pref * (tx * dsy * sz + sx * dty * sz + sx * dsy * tz),
                    st_pref * (tx * sy * dsz + sx * ty * dsz + sx * sy * dtz),
                };
                for (std::size_t axis = 0; axis < 3; ++axis) {
                  ds_blk[(3 * atom_a + axis) * nij + loc] += dsa[axis];
                  ds_blk[(3 * atom_b + axis) * nij + loc] -= dsa[axis];
                  dt_blk[(3 * atom_a + axis) * nij + loc] += dta[axis];
                  dt_blk[(3 * atom_b + axis) * nij + loc] -= dta[axis];
                }
              }
            }
          }

          // Helper to evaluate one nuclear attraction scalar <a|1/r_C|b> from R table `r0` (dim).
          auto eval_coul = [&](const double* r0, unsigned dim, unsigned ax, unsigned ay,
                               unsigned az, unsigned bx, unsigned by, unsigned bz) -> double {
            const unsigned tx_max = ax + bx;
            const unsigned uy_max = ay + by;
            const unsigned vz_max = az + bz;
            double total = 0.0;
            for (unsigned t = 0; t <= tx_max; ++t) {
              const double ex = h[0].at(ax, bx, t);
              if (ex == 0.0) continue;
              const double* r_t = r0 + static_cast<std::size_t>(t) * dim * dim;
              double sum_u = 0.0;
              for (unsigned u = 0; u <= uy_max; ++u) {
                const double ey = h[1].at(ay, by, u);
                if (ey == 0.0) continue;
                const double* r_tu = r_t + static_cast<std::size_t>(u) * dim;
                double sum_v = 0.0;
                for (unsigned v = 0; v <= vz_max; ++v) {
                  sum_v += h[2].at(az, bz, v) * r_tu[v];
                }
                sum_u += ey * sum_v;
              }
              total += ex * sum_u;
            }
            return total;
          };

          // Sum the nuclear potentials before contracting them with the AO coefficients.
          auto accumulate_value_radial = [&](double scale) {
            for (unsigned t = 0; t <= value_v_ang; ++t) {
              for (unsigned u = 0; t + u <= value_v_ang; ++u) {
                for (unsigned v = 0; t + u + v <= value_v_ang; ++v) {
                  r_sum_data[(static_cast<std::size_t>(t) * value_dim + u) * value_dim + v] +=
                      scale * aux.at(0, t, u, v);
                }
              }
            }
          };
          auto accumulate_attraction = [&](std::size_t loc, unsigned ax, unsigned ay, unsigned az,
                                           unsigned bx, unsigned by, unsigned bz) {
            v_blk[loc] += eval_coul(r_sum_data.data(), value_dim, ax, ay, az, bx, by, bz);
          };
          // Hcore values must agree between the energy-only SCF and force paths.
          const bool shared_hcore_values = include_derivatives && hcore_out != nullptr;
          if (!include_derivatives || shared_hcore_values) {
            r_sum_data.assign(static_cast<std::size_t>(value_dim) * value_dim * value_dim, 0.0);
          }

          if (!include_derivatives) {
            const unsigned dim = value_dim;
            for (std::size_t atom = 0; atom < natoms; ++atom) {
              const double zc = static_cast<double>(system.atoms[atom].ionic_charge());
              if (zc == 0.0) continue;
              const auto& cpos = system.atoms[atom].position;
              const double pcx = px - cpos[0];
              const double pcy = py - cpos[1];
              const double pcz = pz - cpos[2];
              const double t_arg = p * (pcx * pcx + pcy * pcy + pcz * pcz);
              fill_boys_scalar(max_v_ang, t_arg, boys_buf);
              aux.fill(max_v_ang, p, pcx, pcy, pcz, boys_buf);
              const double scale = -zc * v_pref_base;
              accumulate_value_radial(scale);
            }
            for (std::size_t li = 0; li < ni; ++li) {
              const auto& ang_a = aos[sp_i.ao_begin + li].angular;
              const unsigned ax = ang_a[0], ay = ang_a[1], az = ang_a[2];
              for (std::size_t lj = 0; lj < nj; ++lj) {
                const auto& ang_b = aos[sp_j.ao_begin + lj].angular;
                const unsigned bx = ang_b[0], by = ang_b[1], bz = ang_b[2];
                const std::size_t loc = li * nj + lj;
                accumulate_attraction(loc, ax, ay, az, bx, by, bz);
                if (include_pvp) {
                  double wv = 0.0;
                  for (unsigned axis = 0; axis < 3; ++axis) {
                    unsigned a_arr[3] = {ax, ay, az};
                    unsigned b_arr[3] = {bx, by, bz};
                    const unsigned la_ax = a_arr[axis], lb_ax = b_arr[axis];
                    a_arr[axis] = la_ax + 1;
                    b_arr[axis] = lb_ax + 1;
                    wv +=
                        (4.0 * alpha * beta) * eval_coul(r_sum_data.data(), dim, a_arr[0], a_arr[1],
                                                         a_arr[2], b_arr[0], b_arr[1], b_arr[2]);
                    if (la_ax > 0) {
                      a_arr[axis] = la_ax - 1;
                      b_arr[axis] = lb_ax + 1;
                      wv -= (2.0 * static_cast<double>(la_ax) * beta) *
                            eval_coul(r_sum_data.data(), dim, a_arr[0], a_arr[1], a_arr[2],
                                      b_arr[0], b_arr[1], b_arr[2]);
                    }
                    if (lb_ax > 0) {
                      a_arr[axis] = la_ax + 1;
                      b_arr[axis] = lb_ax - 1;
                      wv -= (2.0 * alpha * static_cast<double>(lb_ax)) *
                            eval_coul(r_sum_data.data(), dim, a_arr[0], a_arr[1], a_arr[2],
                                      b_arr[0], b_arr[1], b_arr[2]);
                    }
                    if (la_ax > 0 && lb_ax > 0) {
                      a_arr[axis] = la_ax - 1;
                      b_arr[axis] = lb_ax - 1;
                      wv += static_cast<double>(la_ax * lb_ax) *
                            eval_coul(r_sum_data.data(), dim, a_arr[0], a_arr[1], a_arr[2],
                                      b_arr[0], b_arr[1], b_arr[2]);
                    }
                  }
                  w_blk[loc] += wv;
                }
              }
            }
          } else {
            // Values + exact analytic nuclear derivatives for each nucleus C.
            const unsigned dim = max_v_ang + 1;
            auto eval_v_and_grad = [&](const double* r0, double scale, unsigned ax, unsigned ay,
                                       unsigned az, unsigned bx, unsigned by, unsigned bz,
                                       double& val_out, double (&da)[3], double (&db)[3]) {
              if (!shared_hcore_values || include_pvp) {
                val_out = scale * eval_coul(r0, dim, ax, ay, az, bx, by, bz);
              }
              const unsigned a0[3] = {ax, ay, az};
              const unsigned b0[3] = {bx, by, bz};
              for (unsigned axis = 0; axis < 3; ++axis) {
                unsigned ap[3] = {ax, ay, az};
                ap[axis] = a0[axis] + 1;
                double d_a = 2.0 * alpha * eval_coul(r0, dim, ap[0], ap[1], ap[2], bx, by, bz);
                if (a0[axis] > 0) {
                  unsigned am[3] = {ax, ay, az};
                  am[axis] = a0[axis] - 1;
                  d_a -= static_cast<double>(a0[axis]) *
                         eval_coul(r0, dim, am[0], am[1], am[2], bx, by, bz);
                }
                da[axis] = scale * d_a;

                unsigned bp[3] = {bx, by, bz};
                bp[axis] = b0[axis] + 1;
                double d_b = 2.0 * beta * eval_coul(r0, dim, ax, ay, az, bp[0], bp[1], bp[2]);
                if (b0[axis] > 0) {
                  unsigned bm[3] = {bx, by, bz};
                  bm[axis] = b0[axis] - 1;
                  d_b -= static_cast<double>(b0[axis]) *
                         eval_coul(r0, dim, ax, ay, az, bm[0], bm[1], bm[2]);
                }
                db[axis] = scale * d_b;
              }
            };

            for (std::size_t atom = 0; atom < natoms; ++atom) {
              const double zc = static_cast<double>(system.atoms[atom].ionic_charge());
              if (zc == 0.0) continue;
              const auto& cpos = system.atoms[atom].position;
              const double pcx = px - cpos[0];
              const double pcy = py - cpos[1];
              const double pcz = pz - cpos[2];
              const double t_arg = p * (pcx * pcx + pcy * pcy + pcz * pcz);
              fill_boys_scalar(max_v_ang, t_arg, boys_buf);
              aux.fill(max_v_ang, p, pcx, pcy, pcz, boys_buf);
              const double scale = -zc * v_pref_base;
              const double* r0 = aux.data.data();

              for (std::size_t li = 0; li < ni; ++li) {
                const auto& ang_a = aos[sp_i.ao_begin + li].angular;
                const unsigned ax = ang_a[0], ay = ang_a[1], az = ang_a[2];
                for (std::size_t lj = 0; lj < nj; ++lj) {
                  const auto& ang_b = aos[sp_j.ao_begin + lj].angular;
                  const unsigned bx = ang_b[0], by = ang_b[1], bz = ang_b[2];
                  const std::size_t loc = li * nj + lj;
                  double v_val = 0.0, da[3]{}, db[3]{};
                  eval_v_and_grad(r0, scale, ax, ay, az, bx, by, bz, v_val, da, db);
                  if (!shared_hcore_values) v_blk[loc] += v_val;
                  for (std::size_t axis = 0; axis < 3; ++axis) {
                    dv_blk[(3 * atom_a + axis) * nij + loc] += da[axis];
                    dv_blk[(3 * atom_b + axis) * nij + loc] += db[axis];
                    dv_blk[(3 * atom + axis) * nij + loc] -= (da[axis] + db[axis]);
                  }

                  if (include_pvp) {
                    auto accum_pvp_term = [&](double coeff, unsigned iax, unsigned iay,
                                              unsigned iaz, unsigned ibx, unsigned iby,
                                              unsigned ibz) {
                      double tv = 0.0, tda[3]{}, tdb[3]{};
                      eval_v_and_grad(r0, scale * coeff, iax, iay, iaz, ibx, iby, ibz, tv, tda,
                                      tdb);
                      w_blk[loc] += tv;
                      for (std::size_t ax_d = 0; ax_d < 3; ++ax_d) {
                        dw_blk[(3 * atom_a + ax_d) * nij + loc] += tda[ax_d];
                        dw_blk[(3 * atom_b + ax_d) * nij + loc] += tdb[ax_d];
                        dw_blk[(3 * atom + ax_d) * nij + loc] -= (tda[ax_d] + tdb[ax_d]);
                      }
                    };
                    for (unsigned axis = 0; axis < 3; ++axis) {
                      unsigned a_arr[3] = {ax, ay, az};
                      unsigned b_arr[3] = {bx, by, bz};
                      const unsigned la_ax = a_arr[axis], lb_ax = b_arr[axis];
                      a_arr[axis] = la_ax + 1;
                      b_arr[axis] = lb_ax + 1;
                      accum_pvp_term(4.0 * alpha * beta, a_arr[0], a_arr[1], a_arr[2], b_arr[0],
                                     b_arr[1], b_arr[2]);
                      if (la_ax > 0) {
                        a_arr[axis] = la_ax - 1;
                        b_arr[axis] = lb_ax + 1;
                        accum_pvp_term(-2.0 * static_cast<double>(la_ax) * beta, a_arr[0], a_arr[1],
                                       a_arr[2], b_arr[0], b_arr[1], b_arr[2]);
                      }
                      if (lb_ax > 0) {
                        a_arr[axis] = la_ax + 1;
                        b_arr[axis] = lb_ax - 1;
                        accum_pvp_term(-2.0 * alpha * static_cast<double>(lb_ax), a_arr[0],
                                       a_arr[1], a_arr[2], b_arr[0], b_arr[1], b_arr[2]);
                      }
                      if (la_ax > 0 && lb_ax > 0) {
                        a_arr[axis] = la_ax - 1;
                        b_arr[axis] = lb_ax - 1;
                        accum_pvp_term(static_cast<double>(la_ax * lb_ax), a_arr[0], a_arr[1],
                                       a_arr[2], b_arr[0], b_arr[1], b_arr[2]);
                      }
                    }
                  }
                }
              }
              if (shared_hcore_values) {
                // Only the Boys branch boundary can change the lower-order value
                // when the derivative recurrence requests one more radial term.
                if (boys_scalar_uses_series(value_v_ang, t_arg) !=
                    boys_scalar_uses_series(max_v_ang, t_arg)) {
                  fill_boys_scalar(value_v_ang, t_arg, boys_buf);
                  aux.fill(value_v_ang, p, pcx, pcy, pcz, boys_buf);
                }
                accumulate_value_radial(scale);
              }
            }
            if (shared_hcore_values) {
              for (std::size_t li = 0; li < ni; ++li) {
                const auto& a = aos[sp_i.ao_begin + li].angular;
                for (std::size_t lj = 0; lj < nj; ++lj) {
                  const auto& b = aos[sp_j.ao_begin + lj].angular;
                  accumulate_attraction(li * nj + lj, a[0], a[1], a[2], b[0], b[1], b[2]);
                }
              }
            }
          }
        }
      }

      // Apply component normalization and scatter symmetrically to global matrices.
      for (std::size_t li = 0; li < ni; ++li) {
        const std::size_t gi = sp_i.ao_begin + li;
        const double ci = aos[gi].component_normalization;
        for (std::size_t lj = 0; lj < nj; ++lj) {
          const std::size_t gj = sp_j.ao_begin + lj;
          const double cf = ci * aos[gj].component_normalization;
          const std::size_t loc = li * nj + lj;
          const std::size_t ij = gi * n + gj;
          const std::size_t ji = gj * n + gi;
          const double sv = cf * s_blk[loc];
          const double tv = cf * t_blk[loc];
          const double vv = cf * v_blk[loc];
          overlap[ij] = sv;
          if (si < sj) overlap[ji] = sv;
          if (kinetic_out) {
            (*kinetic_out)[ij] = tv;
            if (si < sj) (*kinetic_out)[ji] = tv;
          }
          if (nuclear_out) {
            (*nuclear_out)[ij] = vv;
            if (si < sj) (*nuclear_out)[ji] = vv;
          }
          if (hcore_out) {
            (*hcore_out)[ij] = tv + vv;
            if (si < sj) (*hcore_out)[ji] = tv + vv;
          }
          if (pvp_out && include_pvp) {
            const double wv = cf * w_blk[loc];
            (*pvp_out)[ij] = wv;
            if (si < sj) (*pvp_out)[ji] = wv;
          }
          if (include_derivatives) {
            for (std::size_t c = 0; c < ncoord; ++c) {
              const double dsv = cf * ds_blk[c * nij + loc];
              const double dtv = cf * dt_blk[c * nij + loc];
              const double dvv = cf * dv_blk[c * nij + loc];
              if (overlap_deriv) {
                (*overlap_deriv)[c * n2 + ij] = dsv;
                if (si < sj) (*overlap_deriv)[c * n2 + ji] = dsv;
              }
              if (kinetic_deriv) {
                (*kinetic_deriv)[c * n2 + ij] = dtv;
                if (si < sj) (*kinetic_deriv)[c * n2 + ji] = dtv;
              }
              if (nuclear_deriv) {
                (*nuclear_deriv)[c * n2 + ij] = dvv;
                if (si < sj) (*nuclear_deriv)[c * n2 + ji] = dvv;
              }
              if (hcore_deriv) {
                (*hcore_deriv)[c * n2 + ij] = dtv + dvv;
                if (si < sj) (*hcore_deriv)[c * n2 + ji] = dtv + dvv;
              }
              if (pvp_deriv && include_pvp) {
                const double dwv = cf * dw_blk[c * nij + loc];
                (*pvp_deriv)[c * n2 + ij] = dwv;
                if (si < sj) (*pvp_deriv)[c * n2 + ji] = dwv;
              }
            }
          }
        }
      }
    }
  });
}

namespace {

std::atomic<bool> g_force_jet_one_electron_for_test{false};

}  // namespace

void set_one_electron_force_jet_reference_for_test(bool enable) noexcept {
  g_force_jet_one_electron_for_test.store(enable, std::memory_order_relaxed);
}

bool one_electron_force_jet_reference_for_test() noexcept {
  return g_force_jet_one_electron_for_test.load(std::memory_order_relaxed);
}

IntegralData build_integrals(const core::System& system, bool include_derivatives, bool include_eri,
                             int cuda_device_id) {
  auto eval_ecp_checked = [&](const core::System& sys) -> EcpData {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_device_id >= 0) {
      EcpData ecp_gpu;
      std::string ecp_detail;
      if (ecp_integrals_cuda(cuda_device_id, sys, 0U, 0U, include_derivatives, ecp_gpu, ecp_detail,
                             /*convergence=*/true) == GENERATIVEQC_STATUS_SUCCESS) {
        return ecp_gpu;
      }
    }
#else
    (void)cuda_device_id;
#endif
    return checked_ecp_integrals(sys, include_derivatives);
  };
  IntegralData out;
  out.nbf = molecule::cartesian_ao_count(system);
  out.ncoord = include_derivatives ? system.atoms.size() * 3 : 0;
  const std::size_t n = out.nbf;
  const std::size_t n2 = checked_product(n, n);
  const std::size_t n4 = include_eri ? checked_product(n2, n2) : 0;
  if (include_eri) {
    checked_product(n4, include_derivatives ? sizeof(Jet) : sizeof(double));
    checked_product(checked_product(n4, out.ncoord), sizeof(double));
  }
  const std::vector<AoView> aos = expand_cartesian_aos(system);
  const bool shared_value_geometry =
      !include_derivatives &&
      std::all_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 3; });
  const bool spherical_output = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
  const bool shell_local_spherical = include_eri && shared_value_geometry && spherical_output;
  std::vector<std::size_t> target_offsets;
  const std::vector<GlobalAoExpansion> target_aos =
      spherical_output ? spherical_expansions(system, &target_offsets)
                       : std::vector<GlobalAoExpansion>{};
  std::vector<double> spherical_eri;
  if (shell_local_spherical) {
    const std::size_t public_n2 = checked_product(target_aos.size(), target_aos.size());
    const std::size_t public_n4 = checked_product(public_n2, public_n2);
    checked_product(public_n4, sizeof(double));
    spherical_eri.assign(public_n4, 0.0);
  }

  // Requesting an ERI tensor must not change the one-electron recurrence.
  const bool fast_helgaker_1e =
      !one_electron_force_jet_reference_for_test() &&
      std::all_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 6; });

  std::vector<Vec3> atom_coordinates;
  std::vector<Jet> overlap;
  std::vector<Jet> hcore;
  std::vector<Jet> eri;
  if (include_eri) {
    if (include_derivatives)
      eri.assign(n4, Jet(0.0, out.ncoord));
    else if (!shell_local_spherical)
      // Values share the public tensor's scalar storage directly. The
      // independent Jet recurrence remains available for f/g values without
      // retaining an empty derivative-vector object for every tensor entry.
      out.eri.assign(n4, 0.0);
  }
  // High-angular-momentum and differentiated ERIs still use Jet coordinates.
  if (!fast_helgaker_1e || (include_eri && !shared_value_geometry)) {
    atom_coordinates.reserve(system.atoms.size());
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
      Vec3 position;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double coordinate = system.atoms[atom].position[axis];
        position[axis] = include_derivatives
                             ? Jet::variable(coordinate, out.ncoord, atom * 3 + axis)
                             : Jet(coordinate, 0);
      }
      atom_coordinates.push_back(std::move(position));
    }
  }
  if (fast_helgaker_1e) {
    build_one_electron_helgaker_cpu(
        system, aos, include_derivatives, /*include_pvp=*/false, out.overlap, nullptr, nullptr,
        &out.hcore, nullptr, include_derivatives ? &out.overlap_derivative : nullptr, nullptr,
        nullptr, include_derivatives ? &out.hcore_derivative : nullptr, nullptr);
  } else {
    overlap.assign(n * n, Jet(0.0, out.ncoord));
    hcore.assign(n * n, Jet(0.0, out.ncoord));

    for (std::size_t i = 0; i < n; ++i) {
      const AoView& ao_i = aos[i];
      const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
      for (std::size_t j = 0; j < n; ++j) {
        const AoView& ao_j = aos[j];
        const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
        Jet sij(0.0, out.ncoord);
        Jet hij(0.0, out.ncoord);
        const double component_factor = ao_i.component_normalization * ao_j.component_normalization;
        for (const core::Primitive& pi : ao_i.shell->primitives) {
          for (const core::Primitive& pj : ao_j.shell->primitives) {
            const double weight = component_factor * pi.coefficient * pj.coefficient;
            const ProductionST st = production_overlap_kinetic_cartesian(
                pi.exponent, a, ao_i.angular, ao_i.shell->atom_index, pj.exponent, b, ao_j.angular,
                ao_j.shell->atom_index);
            sij = sij + weight * st.overlap;
            hij = hij +
                  weight * (st.kinetic + production_nuclear_attraction_cartesian(
                                             pi.exponent, a, ao_i.angular, ao_i.shell->atom_index,
                                             pj.exponent, b, ao_j.angular, ao_j.shell->atom_index,
                                             atom_coordinates, system));
          }
        }
        overlap[matrix_index(i, j, n)] = std::move(sij);
        hcore[matrix_index(i, j, n)] = std::move(hij);
      }
    }
  }

  if (shell_local_spherical) {
    build_spherical_value_eri_shell_quartets(
        system, aos, target_aos, target_offsets, [&](const auto& orbit, double value) {
          store_eri_symmetry(spherical_eri, target_aos.size(), orbit, value);
        });
  } else if (include_eri && !include_derivatives) {
    build_value_eri_shell_quartets(system, aos, out.eri);
    build_f_value_eri_shell_quartets(system, aos, out.eri);
  }
  if (include_eri && !shared_value_geometry) {
    const auto compute_quartet = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
      const AoView& ao_i = aos[i];
      const AoView& ao_j = aos[j];
      const AoView& ao_k = aos[k];
      const AoView& ao_l = aos[l];
      // The generated shell pass owns these value-only orbits already.
      // Higher-l values and every derivative retain the exact fallback.
      if (!include_derivatives && ao_i.eri_component_index < 10 && ao_j.eri_component_index < 10 &&
          ao_k.eri_component_index < 10 && ao_l.eri_component_index < 10)
        return;
      if (!include_derivatives && ao_i.shell->angular_momentum <= 4 &&
          ao_j.shell->angular_momentum <= 4 && ao_k.shell->angular_momentum <= 4 &&
          ao_l.shell->angular_momentum <= 4)
        return;
      const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
      const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
      const Vec3& c = atom_coordinates[ao_k.shell->atom_index];
      const Vec3& d = atom_coordinates[ao_l.shell->atom_index];
      Jet value(0.0, out.ncoord);
      const double component_factor = ao_i.component_normalization * ao_j.component_normalization *
                                      ao_k.component_normalization * ao_l.component_normalization;
      for (const core::Primitive& pi : ao_i.shell->primitives) {
        for (const core::Primitive& pj : ao_j.shell->primitives) {
          for (const core::Primitive& pk : ao_k.shell->primitives) {
            for (const core::Primitive& pl : ao_l.shell->primitives) {
              const double weight = component_factor * pi.coefficient * pj.coefficient *
                                    pk.coefficient * pl.coefficient;
              value = value + weight * production_eri_cartesian(pi.exponent, a, ao_i.angular,
                                                                pj.exponent, b, ao_j.angular,
                                                                pk.exponent, c, ao_k.angular,
                                                                pl.exponent, d, ao_l.angular);
            }
          }
        }
      }
      // Eightfold ERI symmetry also holds for derivatives with respect
      // to physical atoms. Compute each expensive high-l recurrence once.
      if (include_derivatives)
        store_eri_symmetry(eri, n, {i, j, k, l}, value);
      else
        store_eri_symmetry(out.eri, n, {i, j, k, l}, value.value);
    };
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    std::vector<std::array<std::size_t, 2>> ao_pairs;
    ao_pairs.reserve(n * (n + 1) / 2);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) ao_pairs.push_back({i, j});
    const unsigned web_nthreads = runtime::web_threads::worker_count(ao_pairs.size());
    if (web_nthreads > 1U) {
      // Each unique pair-of-pairs (p, q) with q <= p owns a disjoint 8-fold orbit in `eri`.
      runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
        for (std::size_t p = tid; p < ao_pairs.size(); p += active) {
          const auto [i, j] = ao_pairs[p];
          for (std::size_t q = 0; q <= p; ++q) {
            const auto [k, l] = ao_pairs[q];
            compute_quartet(i, j, k, l);
          }
        }
      });
    } else
#endif
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j)
          for (std::size_t k = 0; k < n; ++k)
            for (std::size_t l = 0; l <= k; ++l) {
              if (i * (i + 1) / 2 + j < k * (k + 1) / 2 + l) continue;
              compute_quartet(i, j, k, l);
            }
  }

  out.nuclear_repulsion = 0.0;
  for (std::size_t a = 0; a < system.atoms.size(); ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      const auto& first = system.atoms[a];
      const auto& second = system.atoms[b];
      out.nuclear_repulsion += ::generativeqc::generated::nuclear_repulsion::energy(
          static_cast<double>(first.ionic_charge()) * second.ionic_charge(),
          first.position[0] - second.position[0], first.position[1] - second.position[1],
          first.position[2] - second.position[2]);
    }
  }
  out.nuclear_repulsion_derivative.assign(out.ncoord, 0.0);
  if (include_derivatives)
    molecule::add_nuclear_repulsion_gradient(system, out.nuclear_repulsion_derivative);

  if (!fast_helgaker_1e) {
    unpack_jets(overlap, out.overlap, out.overlap_derivative, out.ncoord);
    unpack_jets(hcore, out.hcore, out.hcore_derivative, out.ncoord);
  }
  if (include_eri && include_derivatives) unpack_jets(eri, out.eri, out.eri_derivative, out.ncoord);
  if (system.external_electrostatics.has_point_charges()) {
    add_external_point_charge_one_electron_cartesian(system, out.hcore, out.nuclear_repulsion);
  }
  if (!system.ecp_terms.empty() && !spherical_output) {
    add_ecp(eval_ecp_checked(system), out.hcore, out.hcore_derivative);
  }
  if (spherical_output) {
    IntegralData spherical;
    spherical.nbf = target_aos.size();
    spherical.ncoord = out.ncoord;
    spherical.overlap = transform_matrix(out.overlap.data(), out.nbf, target_aos);
    spherical.hcore = transform_matrix(out.hcore.data(), out.nbf, target_aos);
    if (shell_local_spherical)
      spherical.eri = std::move(spherical_eri);
    else if (include_eri)
      spherical.eri = transform_eri(out.eri.data(), out.nbf, target_aos, true);
    const std::size_t cartesian_matrix_size = out.nbf * out.nbf;
    const std::size_t cartesian_eri_size =
        include_eri ? cartesian_matrix_size * cartesian_matrix_size : 0;
    const std::size_t spherical_matrix_size = spherical.nbf * spherical.nbf;
    const std::size_t spherical_eri_size =
        include_eri ? spherical_matrix_size * spherical_matrix_size : 0;
    spherical.overlap_derivative.assign(spherical.ncoord * spherical_matrix_size, 0.0);
    spherical.hcore_derivative.assign(spherical.ncoord * spherical_matrix_size, 0.0);
    if (include_eri) spherical.eri_derivative.assign(spherical.ncoord * spherical_eri_size, 0.0);
    run_df_host_parallel(spherical.ncoord, [&](unsigned tid, unsigned active) {
      for (std::size_t coordinate = tid; coordinate < spherical.ncoord; coordinate += active) {
        const std::vector<double> overlap_derivative =
            transform_matrix(out.overlap_derivative.data() + coordinate * cartesian_matrix_size,
                             out.nbf, target_aos);
        const std::vector<double> hcore_derivative = transform_matrix(
            out.hcore_derivative.data() + coordinate * cartesian_matrix_size, out.nbf, target_aos);
        std::copy(overlap_derivative.begin(), overlap_derivative.end(),
                  spherical.overlap_derivative.begin() +
                      static_cast<std::ptrdiff_t>(coordinate * spherical_matrix_size));
        std::copy(hcore_derivative.begin(), hcore_derivative.end(),
                  spherical.hcore_derivative.begin() +
                      static_cast<std::ptrdiff_t>(coordinate * spherical_matrix_size));
        if (include_eri) {
          const std::vector<double> eri_derivative =
              transform_eri(out.eri_derivative.data() + coordinate * cartesian_eri_size, out.nbf,
                            target_aos, true);
          std::copy(eri_derivative.begin(), eri_derivative.end(),
                    spherical.eri_derivative.begin() +
                        static_cast<std::ptrdiff_t>(coordinate * spherical_eri_size));
        }
      }
    });
    if (!system.ecp_terms.empty()) {
      // Evaluate spherical ECP directly on the public spherical system so qualified Br/I
      // spherical-g MDF ECPs (#3529) stay admitted while Cartesian g ECPs remain fail-closed.
      add_ecp(eval_ecp_checked(system), spherical.hcore, spherical.hcore_derivative);
    }
    spherical.nuclear_repulsion = out.nuclear_repulsion;
    spherical.nuclear_repulsion_derivative = std::move(out.nuclear_repulsion_derivative);
    return spherical;
  }
  return out;
}

RelativisticOneElectronData build_relativistic_one_electron_integrals(const core::System& system,
                                                                      bool include_derivatives,
                                                                      bool include_pvp) {
  const std::vector<AoView> aos = expand_cartesian_aos(system);
  const bool spherical_output = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
  const std::vector<GlobalAoExpansion> target_aos =
      spherical_output ? spherical_expansions(system) : std::vector<GlobalAoExpansion>{};
  const std::size_t n = aos.size();
  const std::size_t n2 = n * n;

  RelativisticOneElectronData out;
  out.nbf = n;
  out.ncoord = include_derivatives ? system.atoms.size() * 3 : 0;

  const bool fast_helgaker_rel =
      !one_electron_force_jet_reference_for_test() &&
      std::all_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 6; });
  if (fast_helgaker_rel) {
    build_one_electron_helgaker_cpu(
        system, aos, include_derivatives, include_pvp, out.overlap, &out.kinetic, &out.nuclear,
        nullptr, include_pvp ? &out.pvp : nullptr,
        include_derivatives ? &out.overlap_derivative : nullptr,
        include_derivatives ? &out.kinetic_derivative : nullptr,
        include_derivatives ? &out.nuclear_derivative : nullptr, nullptr,
        (include_derivatives && include_pvp) ? &out.pvp_derivative : nullptr);
  } else {
    std::vector<Vec3> atom_coordinates;
    atom_coordinates.reserve(system.atoms.size());
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
      Vec3 position;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double coordinate = system.atoms[atom].position[axis];
        position[axis] = include_derivatives
                             ? Jet::variable(coordinate, out.ncoord, atom * 3 + axis)
                             : Jet(coordinate, 0);
      }
      atom_coordinates.push_back(std::move(position));
    }

    // Allocate coordinate-major output buffers directly and scatter each completed AO pair,
    // avoiding four full intermediate Jet matrices alongside the unpacked derivative tensors.
    out.overlap.assign(n2, 0.0);
    out.kinetic.assign(n2, 0.0);
    out.nuclear.assign(n2, 0.0);
    if (include_derivatives) {
      out.overlap_derivative.assign(out.ncoord * n2, 0.0);
      out.kinetic_derivative.assign(out.ncoord * n2, 0.0);
      out.nuclear_derivative.assign(out.ncoord * n2, 0.0);
    }
    if (include_pvp) {
      out.pvp.assign(n2, 0.0);
      if (include_derivatives) {
        out.pvp_derivative.assign(out.ncoord * n2, 0.0);
      }
    }

    auto store_pair = [&](std::size_t i, std::size_t j, const Jet& jet, std::vector<double>& values,
                          std::vector<double>& derivatives) {
      const std::size_t ij = matrix_index(i, j, n);
      values[ij] = jet.value;
      if (i != j) {
        values[matrix_index(j, i, n)] = jet.value;
      }
      if (include_derivatives) {
        for (std::size_t coord = 0; coord < out.ncoord; ++coord) {
          const double d = jet.derivative[coord];
          derivatives[coord * n2 + ij] = d;
          if (i != j) {
            derivatives[coord * n2 + matrix_index(j, i, n)] = d;
          }
        }
      }
    };

    // For a Cartesian Gaussian chi(l, alpha), d/dr_g chi = l_g chi(l-e_g) - 2*alpha chi(l+e_g).
    // Since d/dr_g commutes with nuclear coordinate differentiation d/dR_A, applying
    // Jet-propagated primitive_nuclear_attraction_cartesian to shifted angular momenta yields
    // exact W_{mu,nu} = sum_g <d_g mu | V | d_g nu> and exact dW_{mu,nu}/dR_A.
    auto eval_pvp_primitive = [&](double alpha, const Vec3& a,
                                  const molecule::CartesianComponent& la, double beta,
                                  const Vec3& b, const molecule::CartesianComponent& lb) -> Jet {
      Jet acc(0.0, out.ncoord);
      for (std::size_t axis = 0; axis < 3; ++axis) {
        molecule::CartesianComponent la_plus = la;
        ++la_plus[axis];
        molecule::CartesianComponent lb_plus = lb;
        ++lb_plus[axis];

        // (-2*alpha) * (-2*beta) * <la+1 | V | lb+1>
        acc = acc + (4.0 * alpha * beta) *
                        primitive_nuclear_attraction_cartesian(alpha, a, la_plus, beta, b, lb_plus,
                                                               atom_coordinates, system);
        if (la[axis] > 0) {
          molecule::CartesianComponent la_minus = la;
          --la_minus[axis];
          // (la) * (-2*beta) * <la-1 | V | lb+1>
          acc = acc - (2.0 * static_cast<double>(la[axis]) * beta) *
                          primitive_nuclear_attraction_cartesian(alpha, a, la_minus, beta, b,
                                                                 lb_plus, atom_coordinates, system);
        }
        if (lb[axis] > 0) {
          molecule::CartesianComponent lb_minus = lb;
          --lb_minus[axis];
          // (-2*alpha) * (lb) * <la+1 | V | lb-1>
          acc = acc - (2.0 * alpha * static_cast<double>(lb[axis])) *
                          primitive_nuclear_attraction_cartesian(
                              alpha, a, la_plus, beta, b, lb_minus, atom_coordinates, system);
        }
        if (la[axis] > 0 && lb[axis] > 0) {
          molecule::CartesianComponent la_minus = la;
          --la_minus[axis];
          molecule::CartesianComponent lb_minus = lb;
          --lb_minus[axis];
          // (la * lb) * <la-1 | V | lb-1>
          acc = acc + (static_cast<double>(la[axis] * lb[axis])) *
                          primitive_nuclear_attraction_cartesian(
                              alpha, a, la_minus, beta, b, lb_minus, atom_coordinates, system);
        }
      }
      return acc;
    };

    for (std::size_t i = 0; i < n; ++i) {
      const AoView& ao_i = aos[i];
      const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
      for (std::size_t j = i; j < n; ++j) {
        const AoView& ao_j = aos[j];
        const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
        Jet sij(0.0, out.ncoord);
        Jet tij(0.0, out.ncoord);
        Jet vij(0.0, out.ncoord);
        Jet wij(0.0, out.ncoord);
        const double component_factor = ao_i.component_normalization * ao_j.component_normalization;
        for (const core::Primitive& pi : ao_i.shell->primitives) {
          for (const core::Primitive& pj : ao_j.shell->primitives) {
            const double weight = component_factor * pi.coefficient * pj.coefficient;
            const ProductionST st = production_overlap_kinetic_cartesian(
                pi.exponent, a, ao_i.angular, ao_i.shell->atom_index, pj.exponent, b, ao_j.angular,
                ao_j.shell->atom_index);
            const Jet v_prim = production_nuclear_attraction_cartesian(
                pi.exponent, a, ao_i.angular, ao_i.shell->atom_index, pj.exponent, b, ao_j.angular,
                ao_j.shell->atom_index, atom_coordinates, system);
            sij = sij + weight * st.overlap;
            tij = tij + weight * st.kinetic;
            vij = vij + weight * v_prim;
            if (include_pvp) {
              const Jet w_prim =
                  eval_pvp_primitive(pi.exponent, a, ao_i.angular, pj.exponent, b, ao_j.angular);
              wij = wij + weight * w_prim;
            }
          }
        }
        store_pair(i, j, sij, out.overlap, out.overlap_derivative);
        store_pair(i, j, tij, out.kinetic, out.kinetic_derivative);
        store_pair(i, j, vij, out.nuclear, out.nuclear_derivative);
        if (include_pvp) {
          store_pair(i, j, wij, out.pvp, out.pvp_derivative);
        }
      }
    }
  }

  out.nuclear_repulsion = 0.0;
  for (std::size_t a = 0; a < system.atoms.size(); ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      const auto& first = system.atoms[a];
      const auto& second = system.atoms[b];
      out.nuclear_repulsion += ::generativeqc::generated::nuclear_repulsion::energy(
          static_cast<double>(first.ionic_charge()) * second.ionic_charge(),
          first.position[0] - second.position[0], first.position[1] - second.position[1],
          first.position[2] - second.position[2]);
    }
  }
  out.nuclear_repulsion_derivative.assign(out.ncoord, 0.0);
  if (include_derivatives) {
    molecule::add_nuclear_repulsion_gradient(system, out.nuclear_repulsion_derivative);
  }

  if (!system.ecp_terms.empty() && !spherical_output) {
    out.ecp.assign(n2, 0.0);
    if (include_derivatives) {
      out.ecp_derivative.assign(out.ncoord * n2, 0.0);
    }
    add_ecp(checked_ecp_integrals(system, include_derivatives), out.ecp, out.ecp_derivative);
  }

  if (spherical_output) {
    RelativisticOneElectronData spherical;
    spherical.nbf = target_aos.size();
    spherical.ncoord = out.ncoord;
    spherical.nuclear_repulsion = out.nuclear_repulsion;
    spherical.nuclear_repulsion_derivative = std::move(out.nuclear_repulsion_derivative);
    spherical.overlap = transform_matrix(out.overlap.data(), out.nbf, target_aos);
    spherical.kinetic = transform_matrix(out.kinetic.data(), out.nbf, target_aos);
    spherical.nuclear = transform_matrix(out.nuclear.data(), out.nbf, target_aos);
    if (!out.pvp.empty()) {
      spherical.pvp = transform_matrix(out.pvp.data(), out.nbf, target_aos);
    }
    if (!out.ecp.empty()) {
      spherical.ecp = transform_matrix(out.ecp.data(), out.nbf, target_aos);
    }
    const std::size_t sph_n2 = spherical.nbf * spherical.nbf;
    auto transform_deriv = [&](std::vector<double>& cart_d, std::vector<double>& sph_d) {
      if (cart_d.empty()) return;
      sph_d.assign(spherical.ncoord * sph_n2, 0.0);
      run_df_host_parallel(spherical.ncoord, [&](unsigned tid, unsigned active) {
        for (std::size_t c = tid; c < spherical.ncoord; c += active) {
          const auto mat = transform_matrix(cart_d.data() + c * n2, out.nbf, target_aos);
          std::copy(mat.begin(), mat.end(),
                    sph_d.begin() + static_cast<std::ptrdiff_t>(c * sph_n2));
        }
      });
      // Release each Cartesian derivative tensor immediately after projecting it to spherical.
      std::vector<double>().swap(cart_d);
    };
    transform_deriv(out.overlap_derivative, spherical.overlap_derivative);
    transform_deriv(out.kinetic_derivative, spherical.kinetic_derivative);
    transform_deriv(out.nuclear_derivative, spherical.nuclear_derivative);
    transform_deriv(out.pvp_derivative, spherical.pvp_derivative);
    if (!system.ecp_terms.empty()) {
      spherical.ecp.assign(sph_n2, 0.0);
      if (include_derivatives) {
        spherical.ecp_derivative.assign(spherical.ncoord * sph_n2, 0.0);
      }
      add_ecp(checked_ecp_integrals(system, include_derivatives), spherical.ecp,
              spherical.ecp_derivative);
    }
    return spherical;
  }
  return out;
}

std::vector<double> build_range_eri(const core::System& system, CoulombRange range, double omega) {
  if (range == CoulombRange::Full || !std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("range ERI requires a finite nonnegative short/long omega");

  const std::size_t cartesian_nbf = molecule::cartesian_ao_count(system);
  const std::size_t n2 = checked_product(cartesian_nbf, cartesian_nbf);
  std::vector<double> eri(checked_product(n2, n2), 0.0);
  const std::vector<AoView> aos = expand_cartesian_aos(system);
  std::vector<Vec3> atom_coordinates;
  atom_coordinates.reserve(system.atoms.size());
  for (const auto& atom : system.atoms)
    atom_coordinates.push_back(
        {Jet(atom.position[0], 0), Jet(atom.position[1], 0), Jet(atom.position[2], 0)});

  for (std::size_t i = 0; i < cartesian_nbf; ++i) {
    const AoView& ao_i = aos[i];
    const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
    for (std::size_t j = 0; j <= i; ++j) {
      const AoView& ao_j = aos[j];
      const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
      for (std::size_t k = 0; k < cartesian_nbf; ++k) {
        const AoView& ao_k = aos[k];
        const Vec3& c = atom_coordinates[ao_k.shell->atom_index];
        for (std::size_t l = 0; l <= k; ++l) {
          if (i * (i + 1) / 2 + j < k * (k + 1) / 2 + l) continue;
          const AoView& ao_l = aos[l];
          const Vec3& d = atom_coordinates[ao_l.shell->atom_index];
          double value = 0.0;
          const double component_factor =
              ao_i.component_normalization * ao_j.component_normalization *
              ao_k.component_normalization * ao_l.component_normalization;
          for (const core::Primitive& pi : ao_i.shell->primitives)
            for (const core::Primitive& pj : ao_j.shell->primitives)
              for (const core::Primitive& pk : ao_k.shell->primitives)
                for (const core::Primitive& pl : ao_l.shell->primitives) {
                  const double weight = component_factor * pi.coefficient * pj.coefficient *
                                        pk.coefficient * pl.coefficient;
                  value += weight * primitive_range_eri_cartesian(
                                        pi.exponent, a, ao_i.angular, pj.exponent, b, ao_j.angular,
                                        pk.exponent, c, ao_k.angular, pl.exponent, d, ao_l.angular,
                                        range, omega);
                }
          if (!std::isfinite(value))
            throw std::runtime_error("nonfinite range-separated ERI value");
          store_eri_symmetry(eri, cartesian_nbf, {i, j, k, l}, value);
        }
      }
    }
  }
  if (system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL) return eri;
  return transform_eri(eri.data(), cartesian_nbf, spherical_expansions(system), true);
}

std::array<double, 12> contract_weighted_eri_shell_derivative(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices,
    std::span<const double> weights) {
  const std::array<std::span<const double>, 1> channels{weights};
  return contract_weighted_eri_shell_derivatives(system, shell_indices, channels).front();
}

}  // namespace generativeqc::integrals

// Keep this adapter in the evaluator translation unit so it reuses the exact
// contracted primitive mathematics without exporting recurrence internals.
namespace generativeqc::posthf {
using namespace generativeqc::integrals;

struct RawSource::Impl {
  core::System orbital, auxiliary;
  std::vector<double> ecp_matrix;
  bool has_auxiliary = false;
  std::vector<AoView> aos, aux;
  std::vector<GlobalAoExpansion> public_aos, public_aux;
  std::vector<Vec3> centers;

  double cartesian(Operator op, const std::array<const AoView*, 4>& slots) const {
    const bool one = op == Operator::overlap || op == Operator::hcore;
    const unsigned rank = op == Operator::eri ? 4 : op == Operator::three_center ? 3 : 2;
    std::array<core::Primitive, 4> primitive{};
    double result = 0;
    auto evaluate = [&](auto&& self, unsigned slot, double weight) -> void {
      if (slot < rank) {
        for (const auto& p : slots[slot]->shell->primitives) {
          primitive[slot] = p;
          self(self, slot + 1, weight * p.coefficient * slots[slot]->component_normalization);
        }
        return;
      }
      const auto& a = centers[slots[0]->shell->atom_index];
      const auto& b = centers[slots[1]->shell->atom_index];
      if (one) {
        if (op == Operator::overlap) {
          result +=
              weight * reference_overlap_cartesian(primitive[0].exponent, a, slots[0]->angular,
                                                   primitive[1].exponent, b, slots[1]->angular)
                           .value;
        } else {
          result +=
              weight * (reference_kinetic_cartesian(primitive[0].exponent, a, slots[0]->angular,
                                                    primitive[1].exponent, b, slots[1]->angular) +
                        primitive_nuclear_attraction_cartesian(
                            primitive[0].exponent, a, slots[0]->angular, primitive[1].exponent, b,
                            slots[1]->angular, centers, orbital))
                           .value;
        }
        return;
      }
      const molecule::CartesianComponent zero{0, 0, 0};
      if (op == Operator::metric) {
        result += weight * primitive_eri_cartesian(primitive[0].exponent, a, slots[0]->angular, 0,
                                                   a, zero, primitive[1].exponent, b,
                                                   slots[1]->angular, 0, b, zero)
                               .value;
      } else {
        const auto& c = centers[slots[2]->shell->atom_index];
        const auto& d = rank == 4 ? centers[slots[3]->shell->atom_index] : c;
        result += weight * primitive_eri_cartesian(primitive[0].exponent, a, slots[0]->angular,
                                                   primitive[1].exponent, b, slots[1]->angular,
                                                   primitive[2].exponent, c, slots[2]->angular,
                                                   rank == 4 ? primitive[3].exponent : 0, d,
                                                   rank == 4 ? slots[3]->angular : zero)
                               .value;
      }
    };
    evaluate(evaluate, 0, 1);
    return result;
  }

  double value(Operator op, const std::array<std::size_t, 4>& indices) const {
    const unsigned rank = op == Operator::eri ? 4 : op == Operator::three_center ? 3 : 2;
    std::array<const AoView*, 4> slots{};
    double result = 0;
    auto expand = [&](auto&& self, unsigned slot, double weight) -> void {
      if (slot == rank) {
        result += weight * cartesian(op, slots);
        return;
      }
      const bool auxiliary_slot =
          op == Operator::metric || (op == Operator::three_center && slot == 2);
      const auto& expansion = (auxiliary_slot ? public_aux : public_aos)[indices[slot]];
      const auto& source = auxiliary_slot ? aux : aos;
      for (const auto& term : expansion) {
        slots[slot] = &source[term.cartesian_ao];
        self(self, slot + 1, weight * term.coefficient);
      }
    };
    expand(expand, 0, 1);
    if (op == Operator::hcore && !ecp_matrix.empty())
      result += ecp_matrix[indices[0] * public_aos.size() + indices[1]];
    return result;
  }
};

RawSource::RawSource(core::System orbital, const core::System* auxiliary)
    : impl_(std::make_unique<Impl>()) {
  impl_->orbital = std::move(orbital);
  if (impl_->orbital.external_electrostatics.active() ||
      (auxiliary && auxiliary->external_electrostatics.active()))
    throw std::invalid_argument("raw post-HF source does not support external electrostatics");
  for (const auto& shell : impl_->orbital.shells)
    if (shell.angular_momentum > 4)
      throw std::invalid_argument("raw post-HF source supports through g");
  impl_->aos = expand_cartesian_aos(impl_->orbital);
  impl_->public_aos = public_ao_expansions(impl_->orbital);
  if (!impl_->orbital.ecp_terms.empty()) {
    const auto ecp = checked_ecp_integrals(impl_->orbital, false);
    impl_->ecp_matrix = ecp.local;
    for (std::size_t i = 0; i < impl_->ecp_matrix.size(); ++i)
      impl_->ecp_matrix[i] += ecp.nonlocal[i];
  }
  for (const auto& atom : impl_->orbital.atoms) {
    Vec3 position;
    for (unsigned axis = 0; axis < 3; ++axis) position[axis] = Jet(atom.position[axis], 0);
    impl_->centers.push_back(std::move(position));
  }
  if (auxiliary) {
    require_matching_density_fitting_geometry(impl_->orbital, *auxiliary);
    for (const auto& shell : auxiliary->shells)
      if (shell.angular_momentum > 4)
        throw std::invalid_argument("raw auxiliary source supports through g");
    impl_->auxiliary = *auxiliary;
    impl_->has_auxiliary = true;
    impl_->aux = expand_cartesian_aos(impl_->auxiliary);
    impl_->public_aux = public_ao_expansions(impl_->auxiliary);
  }
}
RawSource::~RawSource() = default;
const core::System& RawSource::orbital() const { return impl_->orbital; }
const core::System& RawSource::auxiliary() const {
  if (!impl_->has_auxiliary) throw std::invalid_argument("auxiliary basis required");
  return impl_->auxiliary;
}
std::size_t RawSource::retained_numeric_bytes() const {
  auto bytes = source_capacity(impl_->orbital);
  if (impl_->has_auxiliary) bytes = checked_add(bytes, source_capacity(impl_->auxiliary));
  return checked_add(bytes, checked_mul(sizeof(double), impl_->ecp_matrix.capacity()));
}
std::size_t RawSource::nbf() const { return impl_->public_aos.size(); }
std::size_t RawSource::naux() const { return impl_->public_aux.size(); }
void RawSource::read(Operator op, const std::array<std::size_t, 4>& begin,
                     const std::array<std::size_t, 4>& count, double* out,
                     std::size_t elements) const {
  if (op < Operator::overlap || op > Operator::three_center)
    throw std::invalid_argument("unknown raw operator");
  const unsigned rank = op == Operator::eri ? 4 : op == Operator::three_center ? 3 : 2;
  if ((op == Operator::metric || op == Operator::three_center) && !impl_->has_auxiliary)
    throw std::invalid_argument("auxiliary basis required");
  std::size_t size = 1;
  for (unsigned slot = 0; slot < 4; ++slot) {
    const std::size_t dimension =
        slot >= rank
            ? 1
            : (op == Operator::metric || (op == Operator::three_center && slot == 2) ? naux()
                                                                                     : nbf());
    if (begin[slot] > dimension || count[slot] > dimension - begin[slot])
      throw std::invalid_argument("raw tile exceeds source bounds");
    if (count[slot] && size > SIZE_MAX / count[slot])
      throw std::overflow_error("raw tile size overflow");
    size *= count[slot];
  }
  if (size != elements || (size && !out)) throw std::invalid_argument("raw output size mismatch");
  std::size_t cursor = 0;
  // Explicit 4-slot loops avoid GCC -Warray-bounds false positives from
  // recursive-lambda unrolling past slot == 4 while preserving traversal order.
  for (std::size_t i0 = 0; i0 < count[0]; ++i0) {
    for (std::size_t i1 = 0; i1 < count[1]; ++i1) {
      for (std::size_t i2 = 0; i2 < count[2]; ++i2) {
        for (std::size_t i3 = 0; i3 < count[3]; ++i3) {
          out[cursor++] =
              impl_->value(op, {begin[0] + i0, begin[1] + i1, begin[2] + i2, begin[3] + i3});
        }
      }
    }
  }
}
}  // namespace generativeqc::posthf
