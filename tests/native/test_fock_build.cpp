#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.hpp"
#include "integrals/packed_spherical_eri.hpp"
#include "molecule/basis.hpp"
#include "scf/fleet.hpp"
#include "scf/fock_build.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/mean_field.hpp"
#include "tensor/cpu_linalg.hpp"

namespace {
using namespace generativeqc::scf;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void require_close(double actual, double expected, const std::string& message) {
  require(std::isfinite(actual) && std::abs(actual - expected) < 2.0e-13,
          message + ": actual=" + std::to_string(actual) + " expected=" + std::to_string(expected));
}

void require_matrix(std::span<const double> actual, std::span<const double> expected,
                    const std::string& message) {
  require(actual.size() == expected.size(), message + ": wrong matrix size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    require_close(actual[i], expected[i], message + " at element " + std::to_string(i));
  }
}

template <typename Function>
void require_rejected(Function&& function, const std::string& message) {
  try {
    function();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(message);
}

// Six independent values fix all eightfold ERI permutations. Expected J/K and
// derivative results below are pinned hand contractions, not another call to
// the production contraction or a duplicate of its optimized loop ordering.
std::array<double, 16> eri_fixture(bool derivative = false) {
  const std::array<double, 9> pairs =
      derivative ? std::array<double, 9>{0.11, -0.03, 0.07, -0.03, 0.05, 0.02, 0.07, 0.02, -0.04}
                 : std::array<double, 9>{1.3, 0.2, 0.4, 0.2, 0.6, -0.1, 0.4, -0.1, 0.9};
  const std::array<std::size_t, 4> pair_index{0, 1, 1, 2};
  std::array<double, 16> values{};
  for (std::size_t ij = 0; ij < 4; ++ij) {
    for (std::size_t kl = 0; kl < 4; ++kl) {
      values[ij * 4 + kl] = pairs[pair_index[ij] * 3 + pair_index[kl]];
    }
  }
  return values;
}

const std::array<double, 4> hcore{-1.0, 0.12, 0.12, -0.8};
const std::array<double, 4> density{1.2, 0.3, 0.3, 0.7};
const std::array<double, 4> alpha_density{0.7, 0.2, 0.2, 0.1};
const std::array<double, 4> beta_density{0.1, -0.05, -0.05, 0.4};
const std::array<double, 4> zero_density{};

void verify_compensated_energy_components() {
  const auto restricted =
      resolve_fock_build(make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu);
  DirectJkMatrices jk;
  jk.nbf = 2;
  jk.coulomb = {2.0e16, 2.0, -2.0e16, 0.0};
  jk.exchange_alpha = {4.0e16, 4.0, -4.0e16, 0.0};
  const std::array<double, 4> positive{1.0, 1.0, 1.0, 0.0};
  const auto result = contract_fock_energy_components(restricted, jk, positive);
  require(result.coulomb == 1.0 && result.exchange == -1.0,
          "signed Fock energy cancellation lost the exact unit remainder");

  const std::array<double, 4> signed_density{-1.0, -1.0, -1.0, 0.0};
  const auto negative = contract_fock_energy_components(restricted, jk, signed_density);
  require(negative.coulomb == -1.0 && negative.exchange == 1.0,
          "Fock energy silently changed indefinite density semantics");
  jk.coulomb[0] = std::numeric_limits<double>::infinity();
  const auto nonfinite = contract_fock_energy_components(restricted, jk, positive);
  require(!std::isfinite(nonfinite.coulomb), "Fock energy hid nonfinite source data");
  auto invalid_density = positive;
  invalid_density[0] = std::numeric_limits<double>::infinity();
  require_rejected([&] { (void)contract_fock_energy_components(restricted, jk, invalid_density); },
                   "Fock energy accepted nonfinite density");

  // Wider reduction controls exercise both spin terms, scaled J/K, negative
  // density entries, and thousands of non-exact FP64 products. Keep product
  // arithmetic/order distinct from the wider summation oracle.
  auto spec = make_hf_fock_spec(FockSpin::Unrestricted);
  spec.coulomb.coefficient = 0.7;
  spec.exchange.coefficient = -0.3;
  const auto unrestricted = resolve_fock_build(spec, FockBackend::Cpu);
  jk.nbf = 96;
  jk.coulomb.resize(9216);
  jk.exchange_alpha.resize(9216);
  jk.exchange_beta.resize(9216);
  std::vector<double> alpha(9216), beta(9216);
  long double expected_j = 0.0L, expected_k = 0.0L, absolute_j = 0.0L, absolute_k = 0.0L;
  for (std::size_t i = 0; i < alpha.size(); ++i) {
    const double sign = i % 3 == 0 ? -1.0 : 1.0;
    alpha[i] =
        sign * std::ldexp(1.0 + static_cast<double>(i % 991) / 991.0, -static_cast<int>(i % 30));
    beta[i] = -0.5 * alpha[i];
    jk.coulomb[i] =
        std::ldexp(1.0 + static_cast<double>(i % 997) / 997.0, static_cast<int>(i % 12));
    jk.exchange_alpha[i] = -0.8 * jk.coulomb[i];
    jk.exchange_beta[i] = 0.3 * jk.coulomb[i];
    const double j = 0.5 * (alpha[i] + beta[i]) * spec.coulomb.coefficient * jk.coulomb[i];
    const double ka = 0.5 * alpha[i] * spec.exchange.coefficient * jk.exchange_alpha[i];
    const double kb = 0.5 * beta[i] * spec.exchange.coefficient * jk.exchange_beta[i];
    expected_j += static_cast<long double>(j);
    expected_k += static_cast<long double>(ka);
    expected_k += static_cast<long double>(kb);
    absolute_j += std::abs(static_cast<long double>(j));
    absolute_k += std::abs(static_cast<long double>(ka)) + std::abs(static_cast<long double>(kb));
  }
  const auto spin_result = contract_fock_energy_components(unrestricted, jk, alpha, beta);
  if (std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits) {
    require(std::abs(static_cast<long double>(spin_result.coulomb) - expected_j) <=
                2.0L * std::numeric_limits<double>::epsilon() * absolute_j,
            "Fock J reduction differs from the wider sum");
    require(std::abs(static_cast<long double>(spin_result.exchange) - expected_k) <=
                2.0L * std::numeric_limits<double>::epsilon() * absolute_k,
            "Fock K reduction differs from the wider sum");
  }
}

void verify_restricted_raw_and_assembly() {
  const auto strategy =
      resolve_fock_build(make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu);
  const auto eri = eri_fixture();
  const auto jk = build_exact_direct_jk(strategy, 2, eri, density);
  require(jk.nbf == 2 && jk.exchange_beta.empty(), "RHF raw result spin/shape is wrong");
  require_matrix(jk.coulomb, std::array{1.96, 0.53, 0.53, 1.05}, "RHF raw J");
  require_matrix(jk.exchange_alpha, std::array{2.10, 0.47, 0.47, 1.29}, "RHF raw K");
  const auto fock = assemble_fock(strategy, hcore, jk);
  require_matrix(fock.alpha, std::array{-0.09, 0.415, 0.415, -0.395}, "RHF Fock");
  require(fock.beta.empty(), "RHF assembly emitted an unrequested beta Fock");
  double two_electron_energy = 0.0;
  for (std::size_t i = 0; i < density.size(); ++i) {
    two_electron_energy += 0.5 * density[i] * (fock.alpha[i] - hcore[i]);
  }
  require_close(two_electron_energy, 0.77625, "RHF density convention or double counting");
  require_close(contract_exact_direct_energy_derivative(strategy, 2, eri_fixture(true), density),
                0.0695, "RHF derivative weights");

  // A nonsymmetric density exposes exchange index/layout errors that a
  // physical symmetric SCF density cannot distinguish.
  const std::array<double, 4> nonsymmetric{1.2, 0.31, -0.07, 0.7};
  const auto nonsymmetric_jk = build_exact_direct_jk(strategy, 2, eri, nonsymmetric);
  require_matrix(nonsymmetric_jk.coulomb, std::array{1.888, 0.314, 0.314, 1.086},
                 "nonsymmetric-density J");
  require_matrix(nonsymmetric_jk.exchange_alpha, std::array{2.028, 0.252, 0.328, 1.326},
                 "nonsymmetric-density K must retain its orientation");
}

void verify_unrestricted_and_closed_shell_limit() {
  const auto strategy =
      resolve_fock_build(make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu);
  const auto eri = eri_fixture();
  const auto jk = build_exact_direct_jk(strategy, 2, eri, alpha_density, beta_density);
  require_matrix(jk.coulomb, std::array{1.30, 0.29, 0.29, 0.74}, "UHF total-density J");
  require_matrix(jk.exchange_alpha, std::array{1.05, 0.33, 0.33, 0.47}, "UHF alpha K");
  require_matrix(jk.exchange_beta, std::array{0.35, -0.07, -0.07, 0.43}, "UHF beta K");
  const auto fock = assemble_fock(strategy, hcore, jk);
  require_matrix(fock.alpha, std::array{-0.75, 0.08, 0.08, -0.53}, "UHF alpha Fock");
  require_matrix(fock.beta, std::array{-0.05, 0.48, 0.48, -0.49}, "UHF beta Fock");
  require_close(contract_exact_direct_energy_derivative(strategy, 2, eri_fixture(true),
                                                        alpha_density, beta_density),
                0.02965, "UHF derivative must use total J and separate spin K");

  const std::array<double, 4> half_density{0.6, 0.15, 0.15, 0.35};
  const auto closed_jk = build_exact_direct_jk(strategy, 2, eri, half_density, half_density);
  const auto closed_fock = assemble_fock(strategy, hcore, closed_jk);
  const auto rhf_strategy =
      resolve_fock_build(make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu);
  const auto rhf_fock =
      assemble_fock(rhf_strategy, hcore, build_exact_direct_jk(rhf_strategy, 2, eri, density));
  require_matrix(closed_fock.alpha, rhf_fock.alpha, "closed-shell UHF alpha/RHF limit");
  require_matrix(closed_fock.beta, rhf_fock.alpha, "closed-shell UHF beta/RHF limit");
  require_close(contract_exact_direct_energy_derivative(strategy, 2, eri_fixture(true),
                                                        half_density, half_density),
                0.0695, "closed-shell UHF/RHF derivative limit");

  const auto polarized = build_exact_direct_jk(strategy, 2, eri, alpha_density, zero_density);
  require_matrix(polarized.coulomb, std::array{1.03, 0.37, 0.37, 0.33}, "polarized J");
  require_matrix(polarized.exchange_beta, zero_density, "empty beta occupation produced exchange");
}

// Freeze the output-major scalar reduction that preceded source-major reuse.
// This is an arithmetic-order regression oracle, not a second mathematical
// oracle: the independent pinned hand contractions above remain mandatory.
DirectJkMatrices legacy_output_major_jk(const ResolvedFockBuild& strategy, std::size_t nbf,
                                        std::span<const double> eri,
                                        std::span<const double> density,
                                        std::span<const double> beta) {
  DirectJkMatrices result;
  result.nbf = nbf;
  const std::size_t count = nbf * nbf;
  const bool unrestricted = strategy.spec.spin == FockSpin::Unrestricted;
  if (strategy.spec.coulomb.present) result.coulomb.resize(count);
  if (strategy.spec.exchange.present) {
    result.exchange_alpha.resize(count);
    if (unrestricted) result.exchange_beta.resize(count);
  }
  if (!strategy.spec.coulomb.present && !strategy.spec.exchange.present) return result;
  if (strategy.spec.coulomb.present && !strategy.spec.exchange.present && !unrestricted) {
    generativeqc::tensor::cpu_gemv('N', count, count, eri.data(), density.data(),
                                   result.coulomb.data());
    return result;
  }
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      double coulomb = 0.0, exchange_alpha = 0.0, exchange_beta = 0.0;
      for (std::size_t k = 0; k < nbf; ++k) {
        for (std::size_t l = 0; l < nbf; ++l) {
          const std::size_t kl = k * nbf + l;
          const double alpha = density[kl];
          const double beta_value = unrestricted ? beta[kl] : 0.0;
          if (strategy.spec.coulomb.present)
            coulomb += (unrestricted ? alpha + beta_value : alpha) *
                       eri[((i * nbf + j) * nbf + k) * nbf + l];
          if (strategy.spec.exchange.present) {
            const double value = eri[((i * nbf + k) * nbf + j) * nbf + l];
            exchange_alpha += alpha * value;
            if (unrestricted) exchange_beta += beta_value * value;
          }
        }
      }
      const std::size_t ij = i * nbf + j;
      if (strategy.spec.coulomb.present) result.coulomb[ij] = coulomb;
      if (strategy.spec.exchange.present) {
        result.exchange_alpha[ij] = exchange_alpha;
        if (unrestricted) result.exchange_beta[ij] = exchange_beta;
      }
    }
  }
  return result;
}

void require_identical(double actual, double expected, const std::string& message) {
  require(std::isfinite(actual) &&
              std::bit_cast<std::uint64_t>(actual) == std::bit_cast<std::uint64_t>(expected),
          message);
}

void require_identical_jk(const DirectJkMatrices& actual, const DirectJkMatrices& expected,
                          const std::string& message) {
  require(actual.nbf == expected.nbf, message + ": wrong AO dimension");
  const std::array actual_terms{std::span(actual.coulomb), std::span(actual.exchange_alpha),
                                std::span(actual.exchange_beta)};
  const std::array expected_terms{std::span(expected.coulomb), std::span(expected.exchange_alpha),
                                  std::span(expected.exchange_beta)};
  for (std::size_t term = 0; term < actual_terms.size(); ++term) {
    require(actual_terms[term].size() == expected_terms[term].size(),
            message + ": wrong term shape");
    for (std::size_t index = 0; index < actual_terms[term].size(); ++index)
      require_identical(
          actual_terms[term][index], expected_terms[term][index],
          message + ": term " + std::to_string(term) + " element " + std::to_string(index));
  }
}

void verify_source_major_arithmetic_order() {
  for (const std::size_t nbf : {1U, 2U, 3U, 5U, 7U, 17U}) {
    const std::size_t count = nbf * nbf;
    // Deliberately nonsymmetric ERIs and densities expose index permutations
    // hidden by physical eightfold symmetry. Wide signed scales test that no
    // partial sums, reassociation, screening, or density-zero skips were added.
    auto values = [](std::size_t size, std::size_t phase, int exponent_step) {
      std::vector<double> result(size);
      for (std::size_t i = 0; i < size; ++i) {
        const int numerator = static_cast<int>((37 * i + 13 * phase) % 97) - 48;
        const int exponent = (static_cast<int>((i + phase) % 9) - 4) * exponent_step;
        result[i] = std::ldexp(static_cast<double>(numerator) / 49.0, exponent);
        if ((i + phase) % 19 == 0) result[i] = (i % 2 == 0) ? 0.0 : -0.0;
      }
      return result;
    };
    for (const int exponent_step : {1, 10}) {
      const auto eri = values(count * count, 1, exponent_step);
      const auto derivative = values(count * count, 7, exponent_step);
      const auto alpha = values(count, 3, exponent_step);
      const auto beta = values(count, 5, exponent_step);
      for (const auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
        const std::span<const double> second =
            spin == FockSpin::Unrestricted ? std::span(beta) : std::span<const double>();
        for (const unsigned requested : {0U, 1U, 2U, 3U}) {
          auto spec = make_hf_fock_spec(spin);
          spec.coulomb.present = (requested & 1U) != 0;
          spec.exchange.present = (requested & 2U) != 0;
          spec.coulomb.coefficient = 0.7;
          spec.exchange.coefficient = -0.3;
          const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
          const auto expected = legacy_output_major_jk(strategy, nbf, eri, alpha, second);
          const auto actual = build_exact_direct_jk(strategy, nbf, eri, alpha, second);
          const std::string label = "source-major n=" + std::to_string(nbf) +
                                    " spin=" + std::to_string(static_cast<int>(spin)) +
                                    " terms=" + std::to_string(requested) +
                                    " scale=" + std::to_string(exponent_step);
          require_identical_jk(actual, expected, label);

          const auto expected_derivative =
              legacy_output_major_jk(strategy, nbf, derivative, alpha, second);
          require_identical_jk(build_exact_direct_jk(strategy, nbf, derivative, alpha, second),
                               expected_derivative, label + " materialized derivative");
          require_identical(
              contract_exact_direct_energy_derivative(strategy, nbf, derivative, alpha, second),
              contract_fock_energy(strategy, expected_derivative, alpha, second),
              label + " materialized derivative energy");
        }
      }
    }
  }
}

void verify_independent_terms_and_coefficients() {
  const auto eri = eri_fixture();
  for (const auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
    const auto initial = make_hf_fock_spec(spin);
    const std::span<const double> first =
        spin == FockSpin::Restricted ? std::span<const double>(density) : alpha_density;
    const std::span<const double> second =
        spin == FockSpin::Restricted ? std::span<const double>() : beta_density;
    for (const unsigned requested : {0U, 1U, 2U}) {
      auto spec = initial;
      spec.coulomb.present = (requested & 1U) != 0;
      spec.exchange.present = (requested & 2U) != 0;
      const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
      const auto jk = build_exact_direct_jk(
          strategy, 2, requested == 0 ? std::span<const double>() : eri, first, second);
      require(jk.coulomb.empty() == !spec.coulomb.present, "absent J was allocated");
      require(jk.exchange_alpha.empty() == !spec.exchange.present, "absent alpha K was allocated");
      require(jk.exchange_beta.empty() == (!spec.exchange.present || spin == FockSpin::Restricted),
              "absent beta K was allocated");
      const auto fock = assemble_fock(strategy, hcore, jk);
      const std::array<double, 3> derivative_rhf{0.0, 0.124, -0.0545};
      const std::array<double, 3> derivative_uhf{0.0, 0.05625, -0.0266};
      require_close(
          contract_exact_direct_energy_derivative(
              strategy, 2, requested == 0 ? std::span<const double>() : eri_fixture(true), first,
              second),
          spin == FockSpin::Restricted ? derivative_rhf[requested] : derivative_uhf[requested],
          "independently absent J/K derivative");
      if (requested == 1) {
        const std::array<double, 4> expected = spin == FockSpin::Restricted
                                                   ? std::array{0.96, 0.65, 0.65, 0.25}
                                                   : std::array{0.30, 0.41, 0.41, -0.06};
        require_matrix(fock.alpha, expected, "J-only Fock");
        if (spin == FockSpin::Unrestricted) require_matrix(fock.beta, expected, "UHF J-only beta");
        if (spin == FockSpin::Restricted) {
          // A nonsymmetric ERI matrix and density distinguish the two AO-pair
          // axes, including an accidental transposed matrix-vector product.
          const std::array asymmetric_eri{1., 2.,  3.,  4.,  5.,  6.,  7.,  8.,
                                          9., 10., 11., 12., 13., 14., 15., 16.};
          const auto asymmetric =
              build_exact_direct_jk(strategy, 2, asymmetric_eri, std::array{2., -1., 3., 4.});
          require_matrix(asymmetric.coulomb, std::array{25., 57., 89., 121.},
                         "restricted J-only AO-pair order");
          require(asymmetric.exchange_alpha.empty() && asymmetric.exchange_beta.empty(),
                  "restricted J-only requested an exchange matrix");
        }
      } else if (requested == 2) {
        require_matrix(fock.alpha,
                       spin == FockSpin::Restricted ? std::array{-2.05, -0.115, -0.115, -1.445}
                                                    : std::array{-2.05, -0.21, -0.21, -1.27},
                       "K-only Fock");
        if (spin == FockSpin::Unrestricted) {
          require_matrix(fock.beta, std::array{-1.35, 0.19, 0.19, -1.23}, "UHF K-only beta");
        }
      }
      if (requested == 0) {
        require_matrix(fock.alpha, hcore, "both terms absent must return hcore");
        if (spin == FockSpin::Unrestricted) {
          require_matrix(fock.beta, hcore, "both terms absent UHF beta must return hcore");
        }
      }
    }
  }
  auto spec = make_hf_fock_spec(FockSpin::Restricted);
  spec.coulomb.coefficient = 1.7;
  spec.exchange.coefficient = 0.23;
  const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
  const auto jk = build_exact_direct_jk(strategy, 2, eri, density);
  require_matrix(jk.coulomb, std::array{1.96, 0.53, 0.53, 1.05}, "coefficients leaked into raw J");
  require_matrix(jk.exchange_alpha, std::array{2.10, 0.47, 0.47, 1.29},
                 "coefficients leaked into raw K");
  require_matrix(assemble_fock(strategy, hcore, jk).alpha,
                 std::array{2.815, 1.1291, 1.1291, 1.2817}, "general coefficients applied twice");
  require_close(contract_exact_direct_energy_derivative(strategy, 2, eri_fixture(true), density),
                0.23587, "general coefficients not shared with derivative dispatch");
  require_rejected(
      [&] { require_exact_direct_strategy(strategy, FockSpin::Restricted, FockBackend::Cpu); },
      "HF entry accepted a different mathematical method");
}

void verify_unrestricted_coefficients_and_capabilities() {
  auto spec = make_hf_fock_spec(FockSpin::Unrestricted);
  spec.coulomb.coefficient = 0.4;
  spec.exchange.coefficient = -0.7;
  const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
  const auto jk = build_exact_direct_jk(strategy, 2, eri_fixture(), alpha_density, beta_density);
  const auto fock = assemble_fock(strategy, hcore, jk);
  require_matrix(fock.alpha, std::array{-1.215, 0.005, 0.005, -0.833},
                 "general UHF alpha coefficients");
  require_matrix(fock.beta, std::array{-0.725, 0.285, 0.285, -0.805},
                 "general UHF beta coefficients");
  require_close(contract_exact_direct_energy_derivative(strategy, 2, eri_fixture(true),
                                                        alpha_density, beta_density),
                0.00388, "general UHF derivative coefficients");

  spec.coulomb.coefficient = 0.0;
  spec.exchange.coefficient = 0.0;
  const auto zero_weight = resolve_fock_build(spec, FockBackend::Cpu);
  const auto zero_jk =
      build_exact_direct_jk(zero_weight, 2, eri_fixture(), alpha_density, beta_density);
  require(
      !zero_jk.coulomb.empty() && !zero_jk.exchange_alpha.empty() && !zero_jk.exchange_beta.empty(),
      "a requested zero-coefficient raw term was confused with an absent term");
  const auto zero_fock = assemble_fock(zero_weight, hcore, zero_jk);
  require_matrix(zero_fock.alpha, hcore, "zero-weight UHF alpha Fock");
  require_matrix(zero_fock.beta, hcore, "zero-weight UHF beta Fock");

  const auto cpu = fock_provider_capabilities(FockApproximation::Exact, FockBackend::Cpu);
  const auto cuda = fock_provider_capabilities(FockApproximation::Exact, FockBackend::Cuda);
  const auto fitted =
      fock_provider_capabilities(FockApproximation::DensityFitted, FockBackend::Cuda);
  const auto& cpu_registration =
      fock_provider_registration(FockApproximation::Exact, FockBackend::Cpu);
  require(cpu.available && cpu.restricted && cpu.unrestricted && cpu.full_range &&
              cpu.short_range && cpu.long_range && cpu.maximum_derivative_order == 1 &&
              cpu.maximum_angular_momentum == 3 && cpu.cartesian && cpu.spherical &&
              cpu.independent_terms && cpu.arbitrary_coefficients && !cpu.legacy_adapter_only &&
              cpu.provider_version == cpu_registration.identity.version &&
              generativeqc::runtime::provider_executable(cpu_registration) &&
              generativeqc::runtime::has_requirement(
                  cpu_registration.requirements,
                  generativeqc::runtime::ProviderRequirement::PreparedState),
          "CPU exact capabilities misrepresent the executable registration");
#if GENERATIVEQC_HAS_CUDA
  require(cuda.available && cuda.independent_terms && cuda.arbitrary_coefficients &&
              !cuda.legacy_adapter_only && fitted.available && fitted.independent_terms &&
              fitted.arbitrary_coefficients,
          "CUDA capabilities omit registered independent providers");
#else
  require(!cuda.available && !cuda.restricted && !cuda.independent_terms && !fitted.available &&
              !fitted.arbitrary_coefficients,
          "CPU-only capability query claimed an unregistered CUDA provider");
  const auto& cuda_registration =
      fock_provider_registration(FockApproximation::Exact, FockBackend::Cuda);
  require(cuda_registration.availability == generativeqc::runtime::ProviderAvailability::NotBuilt &&
              !generativeqc::runtime::provider_executable(cuda_registration),
          "CPU-only CUDA registration lost its not-built state");
  std::string unavailable_detail;
  try {
    require_fock_provider_executable(FockApproximation::Exact, FockBackend::Cuda);
  } catch (const generativeqc::Error& error) {
    require(error.status() == GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "not-built CUDA provider lost its public status");
    unavailable_detail = error.what();
  }
  require(unavailable_detail.find("cuda.exact") != std::string::npos &&
              unavailable_detail.find("not built") != std::string::npos,
          "not-built CUDA provider did not fail with provider-specific diagnostics");
  const auto semantic_cuda = resolve_fock_build(
      make_hf_fock_spec(FockSpin::Restricted, FockApproximation::Exact), FockBackend::Cuda);
  require(semantic_cuda.backend == FockBackend::Cuda,
          "not-built CUDA request silently fell back to another backend");
#endif
  require_rejected(
      [&] {
        (void)fock_provider_capabilities(static_cast<FockApproximation>(99), FockBackend::Cpu);
      },
      "capability query accepted an unknown approximation");
  auto forged_precision = strategy;
  forged_precision.precision = static_cast<FockPrecision>(99);
  require(forged_precision != strategy, "precision missing from execution identity");
  require_rejected(
      [&] {
        (void)build_exact_direct_jk(forged_precision, 2, eri_fixture(), alpha_density,
                                    beta_density);
      },
      "exact provider accepted an unimplemented precision");
}

void verify_preflight_and_approximation_identity() {
  const auto exact_spec = make_hf_fock_spec(FockSpin::Restricted);
  const auto exact = resolve_fock_build(exact_spec, FockBackend::Cpu);
  require_exact_direct_strategy(exact, FockSpin::Restricted, FockBackend::Cpu);
  for (const auto op : {FockOperator::ShortRange, FockOperator::LongRange}) {
    auto range_coulomb = exact_spec;
    range_coulomb.coulomb.op = op;
    range_coulomb.coulomb.omega = 0.4;
    require_rejected([&] { (void)resolve_fock_build(range_coulomb, FockBackend::Cpu); },
                     "unsupported range Coulomb survived preflight");

    auto range_exchange = exact_spec;
    range_exchange.derivative_order = 0;
    range_exchange.exchange.op = op;
    range_exchange.exchange.omega = 0.4;
    const auto range_value = resolve_fock_build(range_exchange, FockBackend::Cpu);
    require(range_value.spec.exchange.op == op && range_value.spec.exchange.omega == 0.4,
            "value-only range exchange lost its operator identity");
    const auto cuda_range_value = resolve_fock_build(range_exchange, FockBackend::Cuda, 0.0);
    require(cuda_range_value.spec.exchange.op == op &&
                cuda_range_value.spec.exchange.omega == 0.4 &&
                cuda_range_value.schedule == FockSchedule::CudaIndependent,
            "CUDA value-only range exchange lost its operator identity");
    range_exchange.derivative_order = 1;
    require_rejected([&] { (void)resolve_fock_build(range_exchange, FockBackend::Cpu); },
                     "range exchange incorrectly advertised common Fock derivatives");
    const auto cuda_derivative = resolve_fock_build(range_exchange, FockBackend::Cuda, 0.0);
    require(cuda_derivative.spec.derivative_order == 1 && cuda_derivative.spec.exchange.op == op,
            "CUDA range-exchange derivative lost its radial identity");
  }
  auto second_derivative = exact_spec;
  second_derivative.derivative_order = 2;
  require_rejected([&] { (void)resolve_fock_build(second_derivative, FockBackend::Cpu); },
                   "unsupported derivative order survived preflight");
  auto energy_only = exact_spec;
  energy_only.derivative_order = 0;
  const auto energy_strategy = resolve_fock_build(energy_only, FockBackend::Cpu);
  (void)build_exact_direct_jk(energy_strategy, 2, eri_fixture(), density);
  require_rejected(
      [&] {
        (void)contract_exact_direct_energy_derivative(energy_strategy, 2, eri_fixture(true),
                                                      density);
      },
      "energy-only strategy silently supplied derivatives");
  require_rejected(
      [&] {
        require_exact_direct_strategy(energy_strategy, FockSpin::Restricted, FockBackend::Cpu);
      },
      "HF entry accepted an incomplete energy/force strategy");

  for (const bool exchange : {false, true}) {
    auto mixed = exact_spec;
    (exchange ? mixed.exchange : mixed.coulomb).approximation = FockApproximation::DensityFitted;
    const auto resolved = resolve_fock_build(mixed, FockBackend::Cuda);
    require(resolved.spec == mixed && resolved.schedule == FockSchedule::CudaIndependent,
            "independent CUDA selection changed the requested Hamiltonian");
  }
  const auto fitted = resolve_fock_build(
      make_hf_fock_spec(FockSpin::Restricted, FockApproximation::DensityFitted), FockBackend::Cuda);
  require(fitted.schedule == FockSchedule::CudaDfResident &&
              fitted.spec.coulomb.approximation == FockApproximation::DensityFitted &&
              fitted.spec.exchange.approximation == FockApproximation::DensityFitted,
          "resolved fitted provider lost approximation identity");
  const auto cpu_fitted = resolve_fock_build(
      make_hf_fock_spec(FockSpin::Restricted, FockApproximation::DensityFitted), FockBackend::Cpu);
  require(cpu_fitted.schedule == FockSchedule::CpuIndependent,
          "CPU DF-HF retained a CUDA-specific SCF schedule");
  const auto cuda_uhf_fitted = resolve_fock_build(
      make_hf_fock_spec(FockSpin::Unrestricted, FockApproximation::DensityFitted),
      FockBackend::Cuda);
  require(cuda_uhf_fitted.schedule == FockSchedule::CudaDfResident,
          "CUDA DF-UHF lost its resident SCF schedule");

  ScfOptions guess_controls;
  guess_controls.resolved_fock_build = fitted;
  guess_controls.preliminary_guess.emplace();
  require_rejected([&] { (void)fock_strategy_for_execution(guess_controls); },
                   "CUDA DF-HF accepted a silently ignored explicit initial guess");
  require_rejected([&] { reject_cuda_df_preliminary_guess(guess_controls); },
                   "direct CUDA DF entry accepted an explicit initial guess");
  guess_controls.compute_forces = false;
  require_rejected([&] { (void)fock_strategy_for_execution(guess_controls); },
                   "energy-only CUDA DF-HF accepted an explicit initial guess");
  guess_controls.preliminary_guess->kind = initial_guess::PreliminaryKind::Huckel;
  require(fock_strategy_for_execution(guess_controls).schedule == FockSchedule::CudaDfResident,
          "native Huckel changed the CUDA DF target schedule");
  reject_cuda_df_preliminary_guess(guess_controls);
  guess_controls.preliminary_guess.reset();
  require(fock_strategy_for_execution(guess_controls).schedule == FockSchedule::CudaDfResident,
          "energy-only CUDA DF-HF lost its existing execution schedule");

  guess_controls.resolved_fock_build = exact;
  guess_controls.compute_forces = true;
  guess_controls.preliminary_guess.emplace();
  (void)fock_strategy_for_execution(guess_controls);

  require_rejected([&] { (void)build_exact_direct_jk(fitted, 2, eri_fixture(), density); },
                   "exact provider consumed a fitted energy strategy");
  require_rejected(
      [&] { (void)contract_exact_direct_energy_derivative(fitted, 2, eri_fixture(true), density); },
      "fitted energy silently received an exact derivative");
  require_rejected(
      [&] { require_exact_direct_strategy(fitted, FockSpin::Restricted, FockBackend::Cuda); },
      "exact HF entry accepted a fitted provider");
  require(exact.spec.coulomb.approximation == FockApproximation::Exact &&
              exact.spec.exchange.approximation == FockApproximation::Exact,
          "default provider resolution changed the declared approximation");

  auto custom_cuda = exact_spec;
  custom_cuda.exchange.coefficient = -0.2;
  require(
      resolve_fock_build(custom_cuda, FockBackend::Cuda).schedule == FockSchedule::CudaIndependent,
      "custom CUDA coefficients did not select independent execution");
  custom_cuda = exact_spec;
  custom_cuda.exchange.present = false;
  require(
      resolve_fock_build(custom_cuda, FockBackend::Cuda).schedule == FockSchedule::CudaIndependent,
      "absent CUDA K did not select independent execution");
}

generativeqc::core::System hydrogen_molecule() {
  generativeqc::core::System system;
  system.atoms = {{1, {0.0, 0.0, -0.7}}, {1, {0.0, 0.0, 0.7}}};
  system.shells = {
      {0, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {1, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
  };
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "SCF preflight H2 fixture normalization failed: " + detail);
  return system;
}

template <typename Function>
void verify_entry_rejects_mismatched_strategies(FockSpin spin, FockBackend backend,
                                                Function&& evaluate, const std::string& entry) {
  ScfOptions options;
  const auto spec = make_hf_fock_spec(spin);
  const auto other_backend = backend == FockBackend::Cpu ? FockBackend::Cuda : FockBackend::Cpu;
  options.resolved_fock_build =
      resolve_fock_build(spec, other_backend, options.screening_tolerance);
  require_rejected([&] { evaluate(options); }, entry + " accepted the wrong resolved backend");

  const auto other_spin =
      spin == FockSpin::Restricted ? FockSpin::Unrestricted : FockSpin::Restricted;
  options.resolved_fock_build =
      resolve_fock_build(make_hf_fock_spec(other_spin), backend, options.screening_tolerance);
  require_rejected([&] { evaluate(options); }, entry + " accepted the wrong resolved spin");

  options.resolved_fock_build = resolve_fock_build(spec, backend, 1.0e-8);
  require_rejected([&] { evaluate(options); }, entry + " accepted mismatched resolved screening");
}

void verify_scf_entry_preflight() {
  // A valid normalized molecule ensures that an unrelated input failure cannot
  // satisfy the invalid_argument assertion for a mismatched resolved strategy.
  const auto system = hydrogen_molecule();
  verify_entry_rejects_mismatched_strategies(
      FockSpin::Restricted, FockBackend::Cpu,
      [&](const ScfOptions& options) { (void)run_rhf(system, options); }, "CPU RHF");
  verify_entry_rejects_mismatched_strategies(
      FockSpin::Unrestricted, FockBackend::Cpu,
      [&](const ScfOptions& options) { (void)run_uhf(system, options); }, "CPU UHF");

#if GENERATIVEQC_HAS_CUDA
  // Strategy preflight must reject before CUDA initialization. These cases run
  // even on a CUDA-enabled build without a usable GPU, and must not be skipped.
  verify_entry_rejects_mismatched_strategies(
      FockSpin::Restricted, FockBackend::Cuda,
      [&](const ScfOptions& options) { (void)run_rhf_cuda(system, options, 0); }, "CUDA RHF");
  verify_entry_rejects_mismatched_strategies(
      FockSpin::Unrestricted, FockBackend::Cuda,
      [&](const ScfOptions& options) { (void)run_uhf_cuda(system, options, 0); }, "CUDA UHF");
#endif

  verify_entry_rejects_mismatched_strategies(
      FockSpin::Restricted, FockBackend::Cpu,
      [&](const ScfOptions& options) {
        FleetPlan plan({system}, GENERATIVEQC_METHOD_RHF, options, false, false, false, false, 0);
      },
      "CPU RHF fleet");
}

void verify_cosx_provider_semantics() {
  auto spec = make_hf_fock_spec(FockSpin::Restricted);
  spec.derivative_order = 0;
  spec.coulomb.approximation = FockApproximation::DensityFitted;
  spec.exchange.approximation = FockApproximation::SeminumericalCosx;
  spec.exchange.cosx = make_cosx_v1_spec(12, 8, 16, 3, 1.0e-12);

  const auto resolved = resolve_fock_build(spec, FockBackend::Cuda, 1.0e-12, 1.0e-10);
  require(resolved.spec == spec && resolved.schedule == FockSchedule::CudaIndependent &&
              resolved.metric_relative_threshold == 1.0e-10,
          "RI-J/COSX-K semantics were not preserved by resolution");

  const auto& registration =
      fock_provider_registration(FockApproximation::SeminumericalCosx, FockBackend::Cuda);
  const auto& capability = registration.domain.capabilities;
  require(capability.restricted && capability.unrestricted && capability.full_range &&
              capability.maximum_derivative_order == 1 &&
              capability.maximum_angular_momentum == 3 && capability.cartesian &&
              capability.spherical && !capability.batching && !capability.coulomb &&
              capability.exchange && capability.independent_terms &&
              capability.arbitrary_coefficients,
          "COSX registration overclaims or loses its exchange-only domain");
#if GENERATIVEQC_HAS_CUDA
  require(generativeqc::runtime::provider_executable(registration),
          "prepared CUDA COSX registration was not promoted");
  require_fock_provider_executable(FockApproximation::SeminumericalCosx, FockBackend::Cuda);
  const auto executable =
      fock_provider_capabilities(FockApproximation::SeminumericalCosx, FockBackend::Cuda);
  require(executable.available && executable.exchange && !executable.coulomb &&
              executable.maximum_derivative_order == 1,
          "executable COSX capability query differs from its registration");
#else
  require(!generativeqc::runtime::provider_executable(registration),
          "CPU-only build advertised CUDA COSX execution");
  std::string unavailable;
  try {
    require_fock_provider_executable(FockApproximation::SeminumericalCosx, FockBackend::Cuda);
  } catch (const generativeqc::Error& error) {
    require(error.status() == GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "not-built CUDA COSX provider lost its public status");
    unavailable = error.what();
  }
  require(unavailable.find("cuda.cosx") != std::string::npos &&
              unavailable.find("not built") != std::string::npos,
          "CPU-only COSX execution did not report a not-built provider");
#endif

  auto derivative = spec;
  derivative.derivative_order = 1;
  const auto resolved_derivative = resolve_fock_build(derivative, FockBackend::Cuda);
  require(resolved_derivative.spec == derivative &&
              resolved_derivative.schedule == FockSchedule::CudaIndependent,
          "COSX first-derivative capability was not preserved by resolution");
  auto second_derivative = spec;
  second_derivative.derivative_order = 2;
  require_rejected([&] { (void)resolve_fock_build(second_derivative, FockBackend::Cuda); },
                   "COSX silently inherited unsupported second-derivative capability");

  auto coulomb_cosx = spec;
  coulomb_cosx.coulomb.approximation = FockApproximation::SeminumericalCosx;
  coulomb_cosx.coulomb.cosx = spec.exchange.cosx;
  coulomb_cosx.exchange.approximation = FockApproximation::Exact;
  coulomb_cosx.exchange.cosx = {};
  require_rejected([&] { (void)resolve_fock_build(coulomb_cosx, FockBackend::Cuda); },
                   "exchange-only COSX was accepted as a Coulomb provider");

  auto malformed = spec;
  malformed.exchange.cosx = {};
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cuda); },
                   "COSX without a versioned grid identity was accepted");
  malformed = spec;
  malformed.exchange.cosx.symmetrize = false;
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cuda); },
                   "COSX v1 without explicit symmetrization was accepted");
  malformed = spec;
  malformed.exchange.cosx.overlap_fitting = true;
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cuda); },
                   "unversioned COSX overlap fitting was accepted");
  malformed = spec;
  malformed.exchange.cosx.screening = true;
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cuda); },
                   "unversioned COSX screening was accepted");
  malformed = spec;
  malformed.exchange.cosx.element_radii[1] = -1.0;
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cuda); },
                   "invalid COSX element radius was accepted");

  auto changed_grid = spec;
  ++changed_grid.exchange.cosx.angular_azimuth;
  require(resolve_fock_build(changed_grid, FockBackend::Cuda) != resolved,
          "COSX grid change did not invalidate the resolved mathematical identity");

  auto exact = make_hf_fock_spec(FockSpin::Restricted);
  exact.exchange.cosx = spec.exchange.cosx;
  const auto canonical_exact = resolve_fock_build(exact, FockBackend::Cpu);
  require(canonical_exact.spec.exchange.cosx == FockCosxSpec{},
          "irrelevant COSX metadata changed an exact-exchange identity");

  require_rejected(
      [&] { (void)make_hf_fock_spec(FockSpin::Restricted, FockApproximation::SeminumericalCosx); },
      "HF helper incorrectly requested COSX for both J and K");
}

void verify_identity_and_invalid_inputs() {
  auto spec = make_hf_fock_spec(FockSpin::Restricted);
  const auto cpu = resolve_fock_build(spec, FockBackend::Cpu, 1.0e-12, 1.0e-10);
  const auto other_unused_metric = resolve_fock_build(spec, FockBackend::Cpu, 1.0e-12, 1.0e-7);
  require(cpu == other_unused_metric && cpu.metric_relative_threshold == 0.0,
          "unused DF threshold changed exact-provider identity");
  const auto cuda = resolve_fock_build(spec, FockBackend::Cuda, 1.0e-12, 1.0e-10);
  require(cpu.spec == cuda.spec && cpu != cuda && cpu.backend != cuda.backend &&
              cpu.schedule != cuda.schedule,
          "mathematical semantics and backend schedule identities were conflated");
  // Existing post-HF density export uses zero to disable screening.
  for (const auto backend : {FockBackend::Cpu, FockBackend::Cuda}) {
    const auto unscreened = resolve_fock_build(spec, backend, 0.0);
    require_exact_direct_strategy(unscreened, FockSpin::Restricted, backend);
    require(unscreened.screening_tolerance == 0.0,
            "zero screening must preserve the unscreened reference request");
  }
  const auto screened = resolve_fock_build(spec, FockBackend::Cpu, 1.0e-8, 1.0e-10);
  require(cpu.spec == screened.spec && cpu != screened, "screening change retained stale identity");
  auto scaled = spec;
  scaled.exchange.coefficient = -0.3;
  require(cpu.spec != resolve_fock_build(scaled, FockBackend::Cpu).spec,
          "exchange coefficient missing from mathematical identity");
  auto absent = spec;
  absent.exchange.present = false;
  auto irrelevant = absent;
  irrelevant.exchange.op = FockOperator::ShortRange;
  irrelevant.exchange.omega = 0.4;
  irrelevant.exchange.approximation = FockApproximation::DensityFitted;
  irrelevant.exchange.coefficient = 0.8;
  require(resolve_fock_build(absent, FockBackend::Cpu) ==
              resolve_fock_build(irrelevant, FockBackend::Cpu),
          "absent operator metadata did not normalize to one identity");

  auto malformed = spec;
  malformed.version = 2;
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                   "unknown schema accepted");
  malformed = spec;
  malformed.spin = static_cast<FockSpin>(99);
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                   "unknown spin accepted");
  malformed = spec;
  malformed.exchange.op = static_cast<FockOperator>(99);
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                   "unknown operator accepted");
  malformed = spec;
  malformed.exchange.approximation = static_cast<FockApproximation>(99);
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                   "unknown approximation accepted");
  require_rejected([&] { (void)resolve_fock_build(spec, static_cast<FockBackend>(99)); },
                   "unknown backend accepted");
  for (double invalid :
       {-0.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    malformed = spec;
    malformed.exchange.omega = invalid;
    require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                     "invalid range parameter accepted");
    require_rejected([&] { (void)resolve_fock_build(spec, FockBackend::Cpu, invalid); },
                     "invalid screening accepted");
    require(cpu == resolve_fock_build(spec, FockBackend::Cpu, 1.0e-12, invalid),
            "unused metric threshold changed or rejected an exact strategy");
    require_rejected(
        [&] {
          (void)resolve_fock_build(
              make_hf_fock_spec(FockSpin::Restricted, FockApproximation::DensityFitted),
              FockBackend::Cuda, 1.0e-12, invalid);
        },
        "invalid fitted metric threshold accepted");
  }
  malformed = spec;
  malformed.exchange.omega = 0.4;
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                   "full-range operator accepted a nonzero range parameter");
  malformed = absent;
  malformed.exchange.coefficient = std::numeric_limits<double>::quiet_NaN();
  require_rejected([&] { (void)resolve_fock_build(malformed, FockBackend::Cpu); },
                   "absent term hid a nonfinite coefficient");

  require_rejected([&] { (void)build_exact_direct_jk(cpu, 2, eri_fixture(), std::array{1.0}); },
                   "raw direct provider accepted a truncated density");
  require_rejected([&] { (void)build_exact_direct_jk(cpu, 2, std::array{1.0}, density); },
                   "raw direct provider accepted a truncated ERI tensor");
  require_rejected([&] { (void)build_exact_direct_jk(cpu, 2, eri_fixture(), density, density); },
                   "restricted raw provider accepted a beta density");
  const auto unrestricted =
      resolve_fock_build(make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu);
  require_rejected([&] { (void)build_exact_direct_jk(unrestricted, 2, eri_fixture(), density); },
                   "unrestricted raw provider accepted a missing beta density");
  auto nonfinite = density;
  nonfinite[1] = std::numeric_limits<double>::quiet_NaN();
  require_rejected([&] { (void)build_exact_direct_jk(cpu, 2, eri_fixture(), nonfinite); },
                   "raw direct provider accepted a nonfinite density");
  const auto valid_jk = build_exact_direct_jk(cpu, 2, eri_fixture(), density);
  require_rejected([&] { (void)assemble_fock(cpu, std::array{1.0}, valid_jk); },
                   "Fock assembly accepted a truncated hcore");
  require_rejected(
      [&] { require_exact_direct_strategy(cpu, FockSpin::Unrestricted, FockBackend::Cpu); },
      "HF entry accepted the wrong spin strategy");
  require_rejected(
      [&] { require_exact_direct_strategy(cpu, FockSpin::Restricted, FockBackend::Cuda); },
      "HF entry accepted the wrong backend strategy");
}
void verify_packed_unrestricted_grouping_and_cpu_df_plan_contract() {
  // Regression (PR #3713): unrestricted packed Coulomb must sum each spin-total
  // density entry (alpha + beta) before combining forward and reverse pairs.
  generativeqc::integrals::PackedSphericalEri eri(
      2, generativeqc::integrals::PackedSphericalEri::required_bytes(2));
  eri.store(1, 0, 0, 0, 1.0);
  FockBuildSpec spec{};
  spec.spin = FockSpin::Unrestricted;
  spec.derivative_order = 0;
  spec.coulomb = {true, 1.0, FockOperator::FullRange, 0.0, FockApproximation::Exact};
  spec.exchange = {false, 0.0, FockOperator::FullRange, 0.0, FockApproximation::Exact};
  const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
  const std::array<double, 4> alpha{0.0, 1.0e16, -1.0e16, 0.0};
  const std::array<double, 4> beta{0.0, 1.0, -1.0, 0.0};
  const auto jk =
      build_packed_spherical_jk(strategy, eri, alpha, beta, PackedEriContraction::Streamed);
  require(jk.coulomb.size() == 4 && jk.coulomb[0] == 0.0,
          "unrestricted packed Coulomb lost cancellation by misgrouping spin totals");

  // Regression (PR #3730): CPU pure-J PreparedFockPlan must preserve explicit
  // screening_tolerance == 0.0 for streamed J and record the supplied budget
  // so PreparedFockPlan::matches honors budget identity.
  generativeqc::core::System system;
  system.atoms = {{1, {0.0, 0.0, 0.0}}, {1, {0.0, 0.0, 1.4}}};
  system.shells = {{0, 0, {{1.2, 1.0}}}, {1, 0, {{1.2, 1.0}}}};
  generativeqc::core::System aux = system;
  std::string detail;
  require(generativeqc::molecule::validate_and_normalize(system, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              generativeqc::molecule::validate_and_normalize(aux, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS,
          "failed to normalize minimal H2 DF fixture");
  FockBuildSpec df_j_spec{};
  df_j_spec.spin = FockSpin::Restricted;
  df_j_spec.derivative_order = 0;
  df_j_spec.coulomb = {true, 1.0, FockOperator::FullRange, 0.0, FockApproximation::DensityFitted};
  df_j_spec.exchange = {false, 0.0, FockOperator::FullRange, 0.0, FockApproximation::DensityFitted};
  const auto df_j_strategy = resolve_fock_build(df_j_spec, FockBackend::Cpu, 0.0, 1.0e-10);
  const PreparedFockPlan plan(system, &aux, df_j_strategy, -1, 1);
  require(plan.matches(system, &aux, df_j_strategy, -1, 1),
          "CPU DF PreparedFockPlan failed to match its own preparation budget");
  require(!plan.matches(system, &aux, df_j_strategy, -1, 0),
          "CPU DF PreparedFockPlan accepted a mismatched budget");
  const auto* fitted = plan.cpu_fitted_data();
  require(fitted && fitted->streamed_coulomb.has_value(),
          "budget=1 CPU pure-J plan did not select streamed Coulomb");
  require(fitted->streamed_coulomb->integrals.screening_tolerance == 0.0,
          "streamed CPU DF J replaced explicit zero screening_tolerance with nonzero cutoff");
}
}  // namespace

int main() {
  try {
    verify_compensated_energy_components();
    verify_restricted_raw_and_assembly();
    verify_unrestricted_and_closed_shell_limit();
    verify_source_major_arithmetic_order();
    verify_independent_terms_and_coefficients();
    verify_unrestricted_coefficients_and_capabilities();
    verify_preflight_and_approximation_identity();
    verify_cosx_provider_semantics();
    verify_scf_entry_preflight();
    verify_identity_and_invalid_inputs();
    verify_packed_unrestricted_grouping_and_cpu_df_plan_contract();
    std::cout
        << "exact Fock providers: raw J/K, spin, terms, derivatives, preflight, identity PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
