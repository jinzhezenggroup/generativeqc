#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/grid.hpp"
#include "dft/host_range_program.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "molecule/basis.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/mean_field.hpp"
#include "xc_cpu_generated.hpp"

#if GENERATIVEQC_HAS_CUDA
extern "C" void grid_cuda_fail_next_allocation_for_test_v1();
extern "C" void grid_cuda_fail_next_host_allocation_for_test_v1();
extern "C" int grid_cuda_create_v1(int, int, int, const std::size_t*, const double*, std::size_t,
                                   unsigned, std::size_t, void**, char*, std::size_t);
#endif

namespace {
// Canonical graph features include tau even for GGA. Lowering must preserve
// the five-derivative GGA ABI while MGGA exposes all seven active derivatives.
using namespace generativeqc::dft::generated;
static_assert(std::extent_v<decltype(B3lypPolarizedValue::feature_derivative)> == 5);
static_assert(std::extent_v<decltype(CamB3lypPolarizedValue::feature_derivative)> == 5);
static_assert(std::extent_v<decltype(Pw91PolarizedValue::feature_derivative)> == 5);
static_assert(std::extent_v<decltype(ScanPolarizedValue::feature_derivative)> == 7);
static_assert(std::extent_v<decltype(R2scanPolarizedValue::feature_derivative)> == 7);
static_assert(std::extent_v<decltype(Wb97mvPolarizedValue::feature_derivative)> == 7);

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void host_vv10_tau_transition() {
  using namespace std::literals;
  for (const auto name : {"MGGA_XC_B97M_V"sv, "HYB_MGGA_XC_GAS22"sv}) {
    const auto points = host_range_points();
    const auto entry = std::find_if(points.begin(), points.end(), [name](const auto& candidate) {
      return candidate.components.size() == 1 && candidate.components.front().component_id == name;
    });
    require(entry != points.end(), "missing host VV10 point");
    const auto evaluate = entry->program->evaluate;
    for (unsigned spin : {0U, 1U}) {
      const double vacant_gradient[2][3]{};
      double rho[2]{4e-12, 4e-12};
      double tau[2]{3e-20, 3e-20};
      rho[spin] = 0;
      tau[spin] = 0;
      const auto vacant = evaluate(rho, vacant_gradient, tau);
      require(std::isfinite(vacant.energy) && vacant.kinetic[spin] == 0.0,
              "vacant spin must have zero kinetic response");
      // Low but active density keeps the tiny tau increments resolvable in E.
      // Sample both sides of the work threshold; a hard clamp would pass at
      // zero and normal tau but give no response in the lower transition.
      rho[spin] = 1e-12;
      const double gradient[2][3]{{1e-17, 0, 0}, {0, 1e-17, 0}};
      for (const double center : {0.75e-20, 1.25e-20, 2e-20}) {
        constexpr double step = 1e-24;
        tau[spin] = center;
        const double derivative = 2 * evaluate(rho, gradient, tau).kinetic[spin];
        tau[spin] = center + step;
        const double plus = evaluate(rho, gradient, tau).energy;
        tau[spin] = center - step;
        const double minus = evaluate(rho, gradient, tau).energy;
        const double fd = (plus - minus) / (2 * step);
        require(std::abs(fd) > 0.0 && std::abs(fd - derivative) <= 2e-6 * std::abs(fd),
                "host meta-GGA kinetic coefficient is flat or inconsistent with continued energy");
      }
    }
  }
}

generativeqc::core::System h2() {
  generativeqc::core::System system;
  system.atoms = {{1, {0.0, 0.0, 0.0}}, {1, {0.1, 0.2, 1.4}}};
  system.shells = {
      {0,
       0,
       {{3.425250914, 0.1543289673}, {0.6239137298, 0.5353281423}, {0.168855404, 0.4446345422}}},
      {1,
       0,
       {{3.425250914, 0.1543289673}, {0.6239137298, 0.5353281423}, {0.168855404, 0.4446345422}}},
  };
  std::string detail;
  if (generativeqc::molecule::validate_and_normalize(system, detail) != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail);
  return system;
}

void check_ao_grid_low_order_jets() {
  using generativeqc::dft::AoBasis;
  using generativeqc::molecule::validate_and_normalize;
  constexpr std::array<double, 12> points{0.1,  -0.2, 0.3,  0.7,     0.4,      -0.6,
                                          -1.2, 0.8,  0.25, 1.0e100, -1.0e100, 1.0e100};
  constexpr std::size_t point_count = points.size() / 3;
  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    generativeqc::core::System system;
    system.atoms = {{6, {points[0], points[1], points[2]}}};
    system.basis_representation = representation;
    for (unsigned angular = 0; angular <= 3; ++angular)
      system.shells.push_back({0, angular, {{5.0, 0.25}, {0.31, -0.12}, {0.07, 0.85}}});
    std::string detail;
    if (validate_and_normalize(system, detail) != GENERATIVEQC_STATUS_SUCCESS)
      throw std::runtime_error(detail);
    const AoBasis basis(system);
    const std::size_t stride = point_count * basis.nao;
    std::vector<double> values(stride), first(4 * stride), reference(10 * stride);
    basis.evaluate(points.data(), point_count, 0, 0, basis.nao, values.data(), values.size());
    basis.evaluate(points.data(), point_count, 1, 0, basis.nao, first.data(), first.size());
    basis.evaluate(points.data(), point_count, 2, 0, basis.nao, reference.data(), reference.size());
    const auto same = [](double actual, double expected) {
      return std::abs(actual - expected) <= 4.0e-15 * (1.0 + std::abs(expected));
    };
    require(std::equal(values.begin(), values.end(), reference.begin(), same),
            "value-only AO tile disagrees with the general jet evaluator");
    require(std::equal(first.begin(), first.end(), reference.begin(), same),
            "first-order AO tile disagrees with the general jet evaluator");

    const std::array<std::size_t, 5> selected{0, 2, 3, basis.nao - 2, basis.nao - 1};
    std::array<double, 4 * point_count * selected.size()> indexed{};
    basis.evaluate(points.data(), point_count, 1, 0, selected.size(), indexed.data(),
                   indexed.size(), selected.data());
    for (std::size_t row = 0; row < 4 * point_count; ++row)
      for (std::size_t ao = 0; ao < selected.size(); ++ao)
        require(
            same(indexed[row * selected.size() + ao], reference[row * basis.nao + selected[ao]]),
            "selected AO jet differs from its dense tile entry");

    // Differentiate value-only replay at the two off-center points as an
    // independent check on x/y/z slots and signs, including spherical mixtures.
    for (std::size_t point : {1U, 2U})
      for (std::size_t axis = 0; axis < 3; ++axis) {
        constexpr double step = 1.0e-5;
        auto shifted = points;
        std::vector<double> plus(basis.nao), minus(basis.nao);
        shifted[3 * point + axis] += step;
        basis.evaluate(shifted.data() + 3 * point, 1, 0, 0, basis.nao, plus.data(), plus.size());
        shifted[3 * point + axis] -= 2 * step;
        basis.evaluate(shifted.data() + 3 * point, 1, 0, 0, basis.nao, minus.data(), minus.size());
        for (std::size_t ao = 0; ao < basis.nao; ++ao) {
          const double derivative = first[(axis + 1) * stride + point * basis.nao + ao];
          require(std::abs((plus[ao] - minus[ao]) / (2 * step) - derivative) < 2.0e-9,
                  "first-order AO jet disagrees with the finite difference");
        }
      }
    for (std::size_t jet = 0; jet < 4; ++jet)
      for (std::size_t ao = 0; ao < basis.nao; ++ao)
        require(first[jet * stride + (point_count - 1) * basis.nao + ao] == 0.0,
                "underflowed AO tail must be zero");
  }
}

void stationary_pbe_xc_nuclear_finite_difference() {
  const auto reference = h2();
  const generativeqc::dft::GridSpec grid_spec{1, 8, 6, 12, 3, 1e-12};
  const std::vector<double> restricted{0.9, 0.18, 0.18, 0.7};
  const std::vector<double> alpha{0.52, 0.11, 0.11, 0.32};
  const std::vector<double> beta{0.31, 0.035, 0.035, 0.39};
  for (const auto& blocks : {std::vector<std::vector<double>>{restricted},
                             std::vector<std::vector<double>>{alpha, beta}}) {
    for (double exchange_scale : {1.0, 0.75}) {
      const generativeqc::dft::AoBasis basis(reference);
      const generativeqc::dft::MolecularGrid grid(reference, grid_spec);
      const auto response =
          generativeqc::dft::stationary_pbe_xc_derivative(basis, grid, blocks, 17, exchange_scale);
      const auto bound = generativeqc::dft::stationary_curated_xc_derivative(
          basis, grid, blocks, 17, generativeqc::dft::SemilocalFamily::Pbe, exchange_scale, 1.0);
      require(bound.energy == response.energy && bound.gradient == response.gradient,
              "curated PBE XC registry changed the exact stationary energy/gradient");
      const auto energy = [&](const generativeqc::core::System& system) {
        const generativeqc::dft::AoBasis displaced_basis(system);
        const generativeqc::dft::MolecularGrid displaced_grid(system, grid_spec);
        if (blocks.size() == 1)
          return generativeqc::dft::integrate_pbe_rks_with_tail_scaled(
                     displaced_basis, displaced_grid, blocks[0], 13, {}, exchange_scale, 1.0)
              .energy;
        return generativeqc::dft::integrate_pbe_uks_scaled(
                   displaced_basis, displaced_grid, blocks[0], blocks[1], 13, exchange_scale, 1.0)
            .energy;
      };
      require(std::abs(response.energy - energy(reference)) < 1e-9,
              "stationary PBE XC value disagrees with SCF energy quadrature");
      for (unsigned axis = 0; axis < 3; ++axis)
        require(std::abs(response.gradient[axis] + response.gradient[3 + axis]) < 5e-9,
                "stationary PBE XC violates rigid-translation invariance");
      const double step = 2e-4;
      for (std::size_t atom = 0; atom < 2; ++atom)
        for (unsigned axis = 0; axis < 3; ++axis) {
          auto plus = reference;
          auto minus = reference;
          plus.atoms[atom].position[axis] += step;
          minus.atoms[atom].position[axis] -= step;
          const double fd = (energy(plus) - energy(minus)) / (2.0 * step);
          if (!std::isfinite(fd) || std::abs(fd - response.gradient[3 * atom + axis]) > 4e-5) {
            std::ostringstream message;
            message << "stationary PBE XC AO/grid/Becke nuclear finite difference mismatch"
                    << " spin=" << blocks.size() << " exchange=" << exchange_scale
                    << " atom=" << atom << " axis=" << axis << " FD=" << fd
                    << " analytic=" << response.gradient[3 * atom + axis];
            throw std::runtime_error(message.str());
          }
        }
    }
  }
}

/** Fixed-density controls exercise AO jets and the short last tile for both
 * spins. Check both schedules and differentiate the discretized energy. */
void tiled_b3lyp_potential() {
  auto system = h2();
  for (unsigned center = 0; center < system.atoms.size(); ++center)
    for (unsigned angular : {0u, 1u, 2u})
      for (double exponent : {0.43, 1.1})
        system.shells.push_back({center, angular, {{exponent, 1.0}}});
  std::string detail;
  if (generativeqc::molecule::validate_and_normalize(system, detail) != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail);
  const generativeqc::dft::AoBasis basis(system);
  const generativeqc::dft::MolecularGrid grid(system, {1, 4, 4, 8, 3, 1e-12});
  const auto nao = basis.nao;
  std::vector<double> alpha(nao * nao), beta(nao * nao);
  for (std::size_t mu = 0; mu < nao; ++mu) {
    alpha[mu * nao + mu] = 0.19 + 0.003 * mu;
    beta[mu * nao + mu] = 0.07 + 0.001 * mu;
    if (mu > 0) alpha[mu * nao + mu - 1] = alpha[(mu - 1) * nao + mu] = 0.014;
  }
  using generativeqc::dft::integrate_b3lyp_rks;
  for (const auto* density : {&alpha, &beta}) {
    const auto scalar_rks = integrate_b3lyp_rks(basis, grid, *density, 11);
    const auto tiled_rks = integrate_b3lyp_rks(basis, grid, *density, 63);
    require(std::abs(tiled_rks.energy - scalar_rks.energy) < 5e-13,
            "tiled RKS changed the discretized fixed-density energy");
    require(std::abs(tiled_rks.electrons - scalar_rks.electrons) < 5e-13,
            "tiled RKS changed the density integral");
    for (std::size_t mu = 0; mu < nao; ++mu)
      for (std::size_t nu = 0; nu < nao; ++nu) {
        const auto index = mu * nao + nu;
        require(std::abs(tiled_rks.potential[index] - scalar_rks.potential[index]) < 5e-13,
                "tiled RKS potential differs from the point-wise scalar quadrature");
        require(std::abs(tiled_rks.potential[index] - tiled_rks.potential[nu * nao + mu]) < 5e-13,
                "tiled RKS potential is not symmetric");
      }
    const auto energy = [&](double displacement) {
      auto displaced = *density;
      displaced[1] += displacement;
      displaced[nao] += displacement;
      return integrate_b3lyp_rks(basis, grid, displaced, 63).energy;
    };
    constexpr double step = 1e-5;
    require(std::abs((energy(step) - energy(-step)) / (2.0 * step) - 2.0 * tiled_rks.potential[1]) <
                5e-8,
            "tiled RKS potential is not the discrete density derivative");
  }
  // Match the existing tolerance-based admission for the beta density even
  // though only the exactly symmetric alpha density can use the field panel.
  beta[1] = 3e-13;
  using generativeqc::dft::integrate_b3lyp_uks;
  const auto scalar = integrate_b3lyp_uks(basis, grid, alpha, beta, 11);
  const auto tiled = integrate_b3lyp_uks(basis, grid, alpha, beta, 63);
  require(std::abs(tiled.energy - scalar.energy) < 5e-13,
          "tiled UKS changed the discretized fixed-density energy");
  for (unsigned spin = 0; spin < 2; ++spin) {
    require(std::abs(tiled.electrons[spin] - scalar.electrons[spin]) < 5e-13,
            "tiled UKS changed a spin density integral");
    for (std::size_t mu = 0; mu < nao; ++mu)
      for (std::size_t nu = 0; nu < nao; ++nu) {
        const auto index = mu * nao + nu;
        require(std::abs(tiled.potential[spin][index] - scalar.potential[spin][index]) < 5e-13,
                "tiled UKS potential differs from the point-wise scalar quadrature");
        require(
            std::abs(tiled.potential[spin][index] - tiled.potential[spin][nu * nao + mu]) < 5e-13,
            "tiled UKS potential is not symmetric");
      }
    const auto energy = [&](double displacement) {
      auto alpha_displaced = alpha;
      auto beta_displaced = beta;
      auto& density = spin == 0 ? alpha_displaced : beta_displaced;
      density[1] += displacement;
      density[nao] += displacement;
      return integrate_b3lyp_uks(basis, grid, alpha_displaced, beta_displaced, 63).energy;
    };
    constexpr double step = 1e-5;
    const double finite_difference = (energy(step) - energy(-step)) / (2.0 * step);
    require(std::abs(finite_difference - 2.0 * tiled.potential[spin][1]) < 5e-8,
            "tiled UKS potential is not the discrete spin-density derivative");
  }
}

/** Verify GEMM-panel vs scalar parity for mGGA (r2SCAN, wB97M-V), LDA, PBE
 * RKS/UKS potentials and stationary nuclear XC gradients on nao >= 32. */
void tiled_mgga_and_stationary_panels() {
  auto system = h2();
  for (unsigned center = 0; center < system.atoms.size(); ++center)
    for (unsigned angular : {0u, 1u, 2u})
      for (double exponent : {0.43, 1.1})
        system.shells.push_back({center, angular, {{exponent, 1.0}}});
  std::string detail;
  if (generativeqc::molecule::validate_and_normalize(system, detail) != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail);
  const generativeqc::dft::AoBasis basis(system);
  const generativeqc::dft::MolecularGrid grid(system, {1, 8, 4, 8, 3, 1e-12});
  const auto nao = basis.nao;
  require(nao >= 32, "panel parity fixture requires nao >= 32");
  std::vector<double> alpha(nao * nao), beta(nao * nao);
  for (std::size_t mu = 0; mu < nao; ++mu) {
    alpha[mu * nao + mu] = 0.19 + 0.003 * mu;
    beta[mu * nao + mu] = 0.07 + 0.001 * mu;
    if (mu > 0) {
      alpha[mu * nao + mu - 1] = alpha[(mu - 1) * nao + mu] = 0.014;
      beta[mu * nao + mu - 1] = beta[(mu - 1) * nao + mu] = -0.006;
    }
  }
  const auto check_rks_parity = [&](const char* label, const auto& fn) {
    const auto scalar = fn(basis, grid, alpha, 11);
    const auto tiled = fn(basis, grid, alpha, 63);
    require(std::abs(tiled.energy - scalar.energy) < 5e-12 &&
                std::abs(tiled.electrons - scalar.electrons) < 5e-12,
            label);
    for (std::size_t mu = 0; mu < nao; ++mu)
      for (std::size_t nu = 0; nu < nao; ++nu) {
        const auto idx = mu * nao + nu;
        require(std::abs(tiled.potential[idx] - scalar.potential[idx]) < 5e-12 &&
                    std::abs(tiled.potential[idx] - tiled.potential[nu * nao + mu]) < 5e-12,
                label);
      }
  };
  check_rks_parity("tiled LDA RKS panel parity failed",
                   [](const auto& b, const auto& g, const auto& d, std::size_t t) {
                     return generativeqc::dft::integrate_lda_xc_pw_rks(b, g, d, t);
                   });
  check_rks_parity("tiled PBE RKS panel parity failed",
                   [](const auto& b, const auto& g, const auto& d, std::size_t t) {
                     return generativeqc::dft::integrate_pbe_rks_with_tail(b, g, d, t);
                   });
  check_rks_parity("tiled r2SCAN RKS panel parity failed",
                   [](const auto& b, const auto& g, const auto& d, std::size_t t) {
                     return generativeqc::dft::integrate_r2scan_rks(b, g, d, t);
                   });
  check_rks_parity("tiled wB97M-V RKS panel parity failed",
                   [](const auto& b, const auto& g, const auto& d, std::size_t t) {
                     return generativeqc::dft::integrate_wb97mv_rks(b, g, d, t);
                   });

  // Discrete density derivative check on tiled r2SCAN RKS (exercises tau GEMM panel).
  {
    const auto tiled = generativeqc::dft::integrate_r2scan_rks(basis, grid, alpha, 63);
    constexpr double step = 1e-5;
    auto plus = alpha, minus = alpha;
    plus[1] += step;
    plus[nao] += step;
    minus[1] -= step;
    minus[nao] -= step;
    const double fd = (generativeqc::dft::integrate_r2scan_rks(basis, grid, plus, 63).energy -
                       generativeqc::dft::integrate_r2scan_rks(basis, grid, minus, 63).energy) /
                      (2.0 * step);
    require(std::abs(fd - 2.0 * tiled.potential[1]) < 5e-8,
            "tiled r2SCAN RKS potential violates discrete density derivative");
  }

  // Test both exact-symmetric UKS and mixed exact/near-symmetric fallback UKS.
  std::vector<double> near_beta = beta;
  near_beta[1] += 3e-13;
  const auto check_uks_parity = [&](const char* label, const auto& fn,
                                    const std::vector<double>& b_density) {
    const auto scalar = fn(basis, grid, alpha, b_density, 11);
    const auto tiled = fn(basis, grid, alpha, b_density, 63);
    require(std::abs(tiled.energy - scalar.energy) < 5e-12, label);
    for (unsigned spin = 0; spin < 2; ++spin) {
      require(std::abs(tiled.electrons[spin] - scalar.electrons[spin]) < 5e-12, label);
      for (std::size_t mu = 0; mu < nao; ++mu)
        for (std::size_t nu = 0; nu < nao; ++nu) {
          const auto idx = mu * nao + nu;
          require(std::abs(tiled.potential[spin][idx] - scalar.potential[spin][idx]) < 5e-12 &&
                      std::abs(tiled.potential[spin][idx] - tiled.potential[spin][nu * nao + mu]) <
                          5e-12,
                  label);
        }
    }
  };
  for (const auto* b_ptr : {&beta, &near_beta}) {
    check_uks_parity("tiled LDA UKS panel parity failed",
                     generativeqc::dft::integrate_lda_xc_pw_uks, *b_ptr);
    check_uks_parity("tiled PBE UKS panel parity failed",
                     generativeqc::dft::integrate_pbe_uks_with_tail, *b_ptr);
    check_uks_parity("tiled r2SCAN UKS panel parity failed",
                     generativeqc::dft::integrate_r2scan_uks, *b_ptr);
    check_uks_parity("tiled wB97M-V UKS panel parity failed",
                     generativeqc::dft::integrate_wb97mv_uks, *b_ptr);
  }

  // Discrete spin-density derivative check on tiled r2SCAN UKS.
  {
    const auto tiled = generativeqc::dft::integrate_r2scan_uks(basis, grid, alpha, beta, 63);
    constexpr double step = 1e-5;
    for (unsigned spin = 0; spin < 2; ++spin) {
      auto ap = alpha, am = alpha, bp = beta, bm = beta;
      auto& p = spin == 0 ? ap : bp;
      auto& m = spin == 0 ? am : bm;
      p[1] += step;
      p[nao] += step;
      m[1] -= step;
      m[nao] -= step;
      const double fd = (generativeqc::dft::integrate_r2scan_uks(basis, grid, ap, bp, 63).energy -
                         generativeqc::dft::integrate_r2scan_uks(basis, grid, am, bm, 63).energy) /
                        (2.0 * step);
      require(std::abs(fd - 2.0 * tiled.potential[spin][1]) < 5e-8,
              "tiled r2SCAN UKS potential violates discrete spin-density derivative");
    }
  }

  // Stationary nuclear XC gradient panel-vs-scalar parity (RKS & UKS, split & unsplit).
  for (const auto family :
       {generativeqc::dft::SemilocalFamily::Pbe, generativeqc::dft::SemilocalFamily::B3lyp,
        generativeqc::dft::SemilocalFamily::R2scan}) {
    for (const auto& blocks :
         {std::vector<std::vector<double>>{alpha}, std::vector<std::vector<double>>{alpha, beta},
          std::vector<std::vector<double>>{alpha, near_beta}}) {
      for (bool split : {false, true}) {
        const auto scalar = generativeqc::dft::stationary_curated_xc_derivative(
            basis, grid, blocks, 11, family, 1.0, 1.0, split);
        const auto tiled = generativeqc::dft::stationary_curated_xc_derivative(
            basis, grid, blocks, 63, family, 1.0, 1.0, split);
        require(std::abs(tiled.energy - scalar.energy) < 5e-12 &&
                    tiled.gradient.size() == scalar.gradient.size() &&
                    tiled.components.size() == scalar.components.size(),
                "tiled stationary XC gradient energy/shape parity failed");
        for (std::size_t i = 0; i < scalar.gradient.size(); ++i)
          require(std::abs(tiled.gradient[i] - scalar.gradient[i]) < 5e-12,
                  "tiled stationary XC gradient value parity failed");
        for (std::size_t i = 0; i < scalar.components.size(); ++i)
          require(std::abs(tiled.components[i] - scalar.components[i]) < 5e-12,
                  "tiled stationary XC gradient split component parity failed");
      }
    }
  }
}
void active_ao_and_fp32_panel_parity() {
  // Verify default FP32 proposal state is false and RAII nesting restores cleanly.
  require(!generativeqc::dft::xc_fp32_proposal_enabled(), "FP32 XC proposal must default to false");
  {
    generativeqc::dft::ScopedXcFp32Proposal outer(true);
    require(generativeqc::dft::xc_fp32_proposal_enabled(),
            "ScopedXcFp32Proposal(true) failed to enable");
    {
      generativeqc::dft::ScopedXcFp32Proposal inner(false);
      require(!generativeqc::dft::xc_fp32_proposal_enabled(),
              "nested ScopedXcFp32Proposal(false) failed to disable");
    }
    require(generativeqc::dft::xc_fp32_proposal_enabled(),
            "nested ScopedXcFp32Proposal failed to restore outer true state");
  }
  require(!generativeqc::dft::xc_fp32_proposal_enabled(),
          "ScopedXcFp32Proposal failed to restore default false state");

  // Spatially extended 12-atom H2 chain (nao = 60, spanning ~34 Bohr) so
  // spatially localized grid tiles trigger both AABB pre-screening and
  // post-eval active-AO compression (m << nao).
  generativeqc::core::System chain;
  chain.charge = 0;
  chain.multiplicity = 1;
  chain.electron_count = 12;
  for (std::size_t pair = 0; pair < 6; ++pair) {
    const double base_x = static_cast<double>(pair) * 6.5;
    for (std::size_t local = 0; local < 2; ++local) {
      const auto atom = static_cast<std::uint32_t>(2 * pair + local);
      chain.atoms.push_back(
          {1, {base_x + (local == 0 ? 0.0 : 1.45), 0.15 * static_cast<double>(local), 0.0}});
      chain.shells.push_back({atom, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}});
      chain.shells.push_back({atom, 0, {{0.1220, 1.0}}});
      chain.shells.push_back({atom, 1, {{0.727, 1.0}}});
    }
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(chain, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "invalid extended chain fixture");

  const generativeqc::dft::AoBasis basis(chain);
  require(basis.nao == 60, "expected nao == 60 for extended H2 chain");
  const generativeqc::dft::MolecularGrid grid(chain, {1, 14, 6, 12, 3, 1e-12});

  // Positive-definite symmetric RKS/UKS densities with realistic local + off-diagonal structure.
  const std::size_t n = basis.nao;
  std::vector<double> alpha(n * n, 0.0), beta(n * n, 0.0), rks_density(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    alpha[i * n + i] = 0.28 + 0.01 * static_cast<double>(i % 5);
    beta[i * n + i] = 0.21 + 0.01 * static_cast<double>((i + 2) % 5);
    for (std::size_t j = i + 1; j < std::min(n, i + 6); ++j) {
      const double off_a = 0.018 / static_cast<double>(j - i);
      const double off_b = -0.011 / static_cast<double>(j - i);
      alpha[i * n + j] = alpha[j * n + i] = off_a;
      beta[i * n + j] = beta[j * n + i] = off_b;
    }
  }
  for (std::size_t idx = 0; idx < n * n; ++idx) rks_density[idx] = alpha[idx] + beta[idx];

  // Perturbing (0,1) by +1e-14 and (1,0) by -1e-14 preserves D_uv + D_vu
  // identically while disabling gga_projection_norm, forcing the uncompressed
  // exact FP64 scalar reference path.
  auto make_scalar_oracle_density = [&](const std::vector<double>& d) {
    auto out = d;
    out[1] += 1.0e-14;
    out[n] -= 1.0e-14;
    return out;
  };
  const auto rks_ref_d = make_scalar_oracle_density(rks_density);
  const auto beta_ref_d = make_scalar_oracle_density(beta);

  // 1) Active-AO compressed FP64 vs uncompressed exact FP64 reference (< 1e-12).
  // 2) FP32-proposal XC vs exact FP64 XC (< 5e-6 relative).
  const auto check_rks = [&](const char* label, const auto& fn) {
    const auto exact_scalar = fn(basis, grid, rks_ref_d, 64, {});
    const auto active_fp64 = fn(basis, grid, rks_density, 64, {});
    require(std::abs(active_fp64.energy - exact_scalar.energy) < 1.0e-12 &&
                std::abs(active_fp64.electrons - exact_scalar.electrons) < 1.0e-12,
            label);
    double max_v = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const double v = active_fp64.potential[i * n + j];
        max_v = std::max(max_v, std::abs(v));
        require(std::abs(v - exact_scalar.potential[i * n + j]) < 1.0e-12 &&
                    std::abs(v - active_fp64.potential[j * n + i]) < 1.0e-12,
                label);
      }
    }
    generativeqc::dft::XcIntegral fp32_val;
    {
      generativeqc::dft::ScopedXcFp32Proposal fp32_scope(true);
      fp32_val = fn(basis, grid, rks_density, 64, {});
    }
    const double e_tol = 5.0e-6 * (1.0 + std::abs(active_fp64.energy));
    const double v_tol = 5.0e-6 * (1.0 + max_v);
    require(std::abs(fp32_val.energy - active_fp64.energy) < e_tol &&
                std::abs(fp32_val.electrons - active_fp64.electrons) <
                    5.0e-6 * (1.0 + std::abs(active_fp64.electrons)),
            "FP32-proposal RKS energy/electron parity exceeded 5e-6");
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const double v = fp32_val.potential[i * n + j];
        require(std::abs(v - active_fp64.potential[i * n + j]) < v_tol &&
                    std::abs(v - fp32_val.potential[j * n + i]) < 1.0e-12,
                "FP32-proposal RKS potential parity or symmetry failed");
      }
    }
  };
  check_rks("Active-AO PBE RKS FP64 parity failed", generativeqc::dft::integrate_pbe_rks_with_tail);
  check_rks("Active-AO r2SCAN RKS FP64 parity failed", generativeqc::dft::integrate_r2scan_rks);

  // Verify cached RKS AO path also matches Active-AO FP64 (< 1e-12) and FP32 (< 5e-6).
  {
    const auto ao_cache = generativeqc::dft::prepare_rks_ao_cache(basis, grid, 1);
    const auto uncached =
        generativeqc::dft::integrate_pbe_rks_with_tail(basis, grid, rks_density, 64, {});
    const auto cached_fp64 = generativeqc::dft::integrate_pbe_rks_with_tail_scaled_cached(
        basis, grid, rks_density, 64, {}, 1.0, 1.0, ao_cache);
    require(std::abs(cached_fp64.energy - uncached.energy) < 1.0e-12,
            "cached Active-AO PBE RKS energy parity failed");
    for (std::size_t idx = 0; idx < n * n; ++idx)
      require(std::abs(cached_fp64.potential[idx] - uncached.potential[idx]) < 1.0e-12,
              "cached Active-AO PBE RKS potential parity failed");
    generativeqc::dft::XcIntegral cached_fp32;
    {
      generativeqc::dft::ScopedXcFp32Proposal fp32_scope(true);
      cached_fp32 = generativeqc::dft::integrate_pbe_rks_with_tail_scaled_cached(
          basis, grid, rks_density, 64, {}, 1.0, 1.0, ao_cache);
    }
    require(std::abs(cached_fp32.energy - cached_fp64.energy) <
                5.0e-6 * (1.0 + std::abs(cached_fp64.energy)),
            "cached FP32-proposal PBE RKS energy parity failed");
  }

  // UKS Active-AO FP64 (< 1e-12) and FP32-proposal (< 5e-6) parity on PBE and r2SCAN.
  const auto check_uks = [&](const char* label, const auto& fn) {
    const auto exact_scalar = fn(basis, grid, alpha, beta_ref_d, 64);
    const auto active_fp64 = fn(basis, grid, alpha, beta, 64);
    require(std::abs(active_fp64.energy - exact_scalar.energy) < 1.0e-12, label);
    double max_v = 0.0;
    for (unsigned spin = 0; spin < 2; ++spin) {
      require(std::abs(active_fp64.electrons[spin] - exact_scalar.electrons[spin]) < 1.0e-12,
              label);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          const double v = active_fp64.potential[spin][i * n + j];
          max_v = std::max(max_v, std::abs(v));
          require(std::abs(v - exact_scalar.potential[spin][i * n + j]) < 1.0e-12 &&
                      std::abs(v - active_fp64.potential[spin][j * n + i]) < 1.0e-12,
                  label);
        }
    }
    generativeqc::dft::SpinXcIntegral fp32_val;
    {
      generativeqc::dft::ScopedXcFp32Proposal fp32_scope(true);
      fp32_val = fn(basis, grid, alpha, beta, 64);
    }
    const double e_tol = 5.0e-6 * (1.0 + std::abs(active_fp64.energy));
    const double v_tol = 5.0e-6 * (1.0 + max_v);
    require(std::abs(fp32_val.energy - active_fp64.energy) < e_tol,
            "FP32-proposal UKS energy parity exceeded 5e-6");
    for (unsigned spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          const double v = fp32_val.potential[spin][i * n + j];
          require(std::abs(v - active_fp64.potential[spin][i * n + j]) < v_tol &&
                      std::abs(v - fp32_val.potential[spin][j * n + i]) < 1.0e-12,
                  "FP32-proposal UKS potential parity or symmetry failed");
        }
  };
  check_uks("Active-AO PBE UKS FP64 parity failed", generativeqc::dft::integrate_pbe_uks_with_tail);
  check_uks("Active-AO r2SCAN UKS FP64 parity failed", generativeqc::dft::integrate_r2scan_uks);

  // Regression (PR #3734): FP32 vacuum shortcut must not zero nonzero meta-GGA
  // kinetic density tau when ||phi||^2 <= 1e-30 (e.g. near p-shell nodal center).
  {
    generativeqc::core::System p_only;
    p_only.atoms = {{6, {0.0, 0.0, 0.0}}};
    for (int k = 0; k < 11; ++k) {
      p_only.shells.push_back({0, 1, {{0.3 + 0.25 * static_cast<double>(k), 1.0}}});
    }
    std::string p_detail;
    require(generativeqc::molecule::validate_and_normalize(p_only, p_detail) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "p-only meta-GGA fixture failed validation");
    const generativeqc::dft::AoBasis p_basis(p_only);
    require(p_basis.nao == 33, "expected 33 AOs for 11 p-shells");
    // Fine radial grid includes near-nucleus points where p-orbital phi is tiny
    // while its gradient (and therefore kinetic density tau) is O(1).
    const generativeqc::dft::MolecularGrid p_grid(p_only, {1, 48, 4, 8, 3, 1.0e-12});
    std::vector<double> p_density(p_basis.nao * p_basis.nao, 0.0);
    for (std::size_t i = 0; i < p_basis.nao; ++i) p_density[i * p_basis.nao + i] = 0.05;
    const auto fp64_mgga = generativeqc::dft::integrate_r2scan_rks(p_basis, p_grid, p_density, 64);
    generativeqc::dft::XcIntegral fp32_mgga;
    {
      generativeqc::dft::ScopedXcFp32Proposal fp32_scope(true);
      fp32_mgga = generativeqc::dft::integrate_r2scan_rks(p_basis, p_grid, p_density, 64);
    }
    require(
        std::abs(fp32_mgga.energy - fp64_mgga.energy) < 5.0e-6 * (1.0 + std::abs(fp64_mgga.energy)),
        "FP32-proposal r2SCAN RKS energy drifted on p-shell nodal kinetic density");
  }

#if !defined(_WIN32)
  // 3) End-to-end SCF FP32-proposal -> Exact-FP64-polish vs pure FP64 SCF (< 1e-10 Ha).
  // Use a compact 8-atom H2-cluster (nao = 40 >= 32 forced via env toggle).
  generativeqc::core::System scf_sys;
  scf_sys.charge = 0;
  scf_sys.multiplicity = 1;
  scf_sys.electron_count = 8;
  for (std::size_t pair = 0; pair < 4; ++pair) {
    const double base_x = static_cast<double>(pair) * 5.0;
    for (std::size_t local = 0; local < 2; ++local) {
      const auto atom = static_cast<std::uint32_t>(2 * pair + local);
      scf_sys.atoms.push_back(
          {1, {base_x + (local == 0 ? 0.0 : 1.4), 0.1 * static_cast<double>(pair), 0.0}});
      scf_sys.shells.push_back(
          {atom, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}});
      scf_sys.shells.push_back({atom, 0, {{0.1220, 1.0}}});
      scf_sys.shells.push_back({atom, 1, {{0.727, 1.0}}});
    }
  }
  require(generativeqc::molecule::validate_and_normalize(scf_sys, detail) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "invalid SCF FP32 polish fixture");
  generativeqc::scf::FockBuildSpec spec;
  spec.spin = generativeqc::scf::FockSpin::Restricted;
  spec.exchange.present = false;
  spec.derivative_order = 0;
  const auto strategy =
      generativeqc::scf::resolve_fock_build(spec, generativeqc::scf::FockBackend::Cpu);
  const generativeqc::scf::PreparedFockPlan plan(scf_sys, nullptr, strategy);
  const generativeqc::dft::AoBasis scf_basis(scf_sys);
  const generativeqc::dft::MolecularGrid scf_grid(scf_sys, {1, 14, 6, 12, 3, 1e-12});
  generativeqc::scf::ScfOptions scf_opts;
  scf_opts.compute_forces = false;
  scf_opts.max_iterations = 80;
  scf_opts.energy_tolerance = 1.0e-11;
  scf_opts.density_tolerance = 1.0e-9;

  const char* prev_env = std::getenv("GENERATIVEQC_CPU_XC_FP32_PROPOSAL");
  const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
  const bool had_env = prev_env != nullptr;
  auto restore_env = [&] {
    if (had_env)
      setenv("GENERATIVEQC_CPU_XC_FP32_PROPOSAL", saved_env.c_str(), 1);
    else
      unsetenv("GENERATIVEQC_CPU_XC_FP32_PROPOSAL");
  };
  try {
    setenv("GENERATIVEQC_CPU_XC_FP32_PROPOSAL", "0", 1);
    const auto pbe_fp64 = generativeqc::scf::run_pbe_rks(plan, scf_basis, scf_grid, scf_opts);
    const auto r2s_fp64 = generativeqc::scf::run_r2scan_rks(plan, scf_basis, scf_grid, scf_opts);
    setenv("GENERATIVEQC_CPU_XC_FP32_PROPOSAL", "1", 1);
    const auto pbe_mixed = generativeqc::scf::run_pbe_rks(plan, scf_basis, scf_grid, scf_opts);
    const auto r2s_mixed = generativeqc::scf::run_r2scan_rks(plan, scf_basis, scf_grid, scf_opts);
    restore_env();
    require(pbe_fp64.converged && pbe_mixed.converged &&
                std::abs(pbe_mixed.energy - pbe_fp64.energy) < 1.0e-10,
            "FP32-proposal -> FP64-polish PBE RKS SCF energy parity exceeded 1e-10 Ha");
    require(r2s_fp64.converged && r2s_mixed.converged &&
                std::abs(r2s_mixed.energy - r2s_fp64.energy) < 1.0e-10,
            "FP32-proposal -> FP64-polish r2SCAN RKS SCF energy parity exceeded 1e-10 Ha");
  } catch (...) {
    restore_env();
    throw;
  }
#endif
}

/** B3LYP reuses the exact GGA geometry pullback with its generated
 * B88/LYP point derivatives, never the PBE XC scientific expression. */
void stationary_b3lyp_xc_nuclear_finite_difference() {
  const auto reference = h2();
  const generativeqc::dft::GridSpec grid_spec{1, 8, 6, 12, 3, 1e-12};
  const std::vector<double> restricted{0.9, 0.18, 0.18, 0.7};
  const std::vector<double> alpha{0.52, 0.11, 0.11, 0.32};
  const std::vector<double> beta{0.31, 0.035, 0.035, 0.39};
  for (const auto& blocks : {std::vector<std::vector<double>>{restricted},
                             std::vector<std::vector<double>>{alpha, beta}}) {
    const generativeqc::dft::AoBasis basis(reference);
    const generativeqc::dft::MolecularGrid grid(reference, grid_spec);
    const auto response =
        generativeqc::dft::stationary_b3lyp_xc_derivative(basis, grid, blocks, 17);
    const auto bound = generativeqc::dft::stationary_curated_xc_derivative(
        basis, grid, blocks, 17, generativeqc::dft::SemilocalFamily::B3lyp, 1.0, 1.0);
    require(bound.energy == response.energy && bound.gradient == response.gradient,
            "curated B3LYP XC registry changed the exact stationary energy/gradient");
    const auto energy = [&](const generativeqc::core::System& system) {
      const generativeqc::dft::AoBasis displaced_basis(system);
      const generativeqc::dft::MolecularGrid displaced_grid(system, grid_spec);
      if (blocks.size() == 1)
        return generativeqc::dft::integrate_b3lyp_rks(displaced_basis, displaced_grid, blocks[0],
                                                      13)
            .energy;
      return generativeqc::dft::integrate_b3lyp_uks(displaced_basis, displaced_grid, blocks[0],
                                                    blocks[1], 13)
          .energy;
    };
    require(std::abs(response.energy - energy(reference)) < 1e-9,
            "stationary B3LYP XC value disagrees with the SCF quadrature");
    for (unsigned axis = 0; axis < 3; ++axis)
      require(std::abs(response.gradient[axis] + response.gradient[3 + axis]) < 5e-9,
              "stationary B3LYP XC violates rigid translation invariance");
    const double step = 2e-4;
    for (std::size_t atom = 0; atom < 2; ++atom)
      for (unsigned axis = 0; axis < 3; ++axis) {
        auto plus = reference;
        auto minus = reference;
        plus.atoms[atom].position[axis] += step;
        minus.atoms[atom].position[axis] -= step;
        const double fd = (energy(plus) - energy(minus)) / (2.0 * step);
        if (!std::isfinite(fd) || std::abs(fd - response.gradient[3 * atom + axis]) > 4e-5) {
          std::ostringstream message;
          message << "stationary B3LYP AO/grid/Becke derivative mismatch"
                  << " spin=" << blocks.size() << " atom=" << atom << " axis=" << axis
                  << " FD=" << fd << " analytic=" << response.gradient[3 * atom + axis];
          throw std::runtime_error(message.str());
        }
      }
  }
}
void check_ao_grid_screening_and_factorization() {
  using generativeqc::dft::AoBasis;
  using generativeqc::molecule::validate_and_normalize;
  // Build a multi-tile grid (600 points > 512 parallel threshold) with near,
  // intermediate, far-screened (60 Bohr), and overflow-tail (1e100) tiles.
  constexpr std::size_t n_near = 300;
  constexpr std::size_t n_far = 300;
  constexpr std::size_t npoint = n_near + n_far;
  std::vector<double> points(3 * npoint);
  for (std::size_t i = 0; i < n_near; ++i) {
    const double t = static_cast<double>(i) * 0.13;
    points[3 * i] = 0.8 * std::sin(t);
    points[3 * i + 1] = 0.7 * std::cos(1.7 * t);
    points[3 * i + 2] = 0.9 * std::sin(0.6 * t) - 0.2;
  }
  for (std::size_t i = 0; i < n_far; ++i) {
    points[3 * (n_near + i)] = 60.0 + 0.01 * static_cast<double>(i);
    points[3 * (n_near + i) + 1] = -55.0;
    points[3 * (n_near + i) + 2] = 50.0;
  }
  points[3 * (npoint - 1)] = 1.0e100;
  points[3 * (npoint - 1) + 1] = -1.0e100;
  points[3 * (npoint - 1) + 2] = 1.0e100;

  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    generativeqc::core::System system;
    system.atoms = {{6, {0.1, -0.2, 0.3}}, {8, {-0.6, 0.5, -0.4}}};
    system.basis_representation = representation;
    for (std::uint32_t atom = 0; atom < 2; ++atom) {
      system.shells.push_back({atom, 0, {{18.0, 0.3}, {2.4, 0.5}, {0.35, 0.4}}});
      system.shells.push_back({atom, 1, {{5.2, 0.25}, {0.9, 0.65}, {0.22, 0.3}}});
      system.shells.push_back({atom, 2, {{1.7, 0.45}, {0.42, 0.6}}});
      system.shells.push_back({atom, 3, {{0.85, 0.7}, {0.28, 0.35}}});
    }
    std::string detail;
    if (validate_and_normalize(system, detail) != GENERATIVEQC_STATUS_SUCCESS)
      throw std::runtime_error(detail);
    const AoBasis basis(system);
    const std::size_t stride = npoint * basis.nao;
    std::vector<double> o0(stride), o1(4 * stride), o2(10 * stride), o3(20 * stride);
    basis.evaluate(points.data(), npoint, 0, 0, basis.nao, o0.data(), o0.size());
    basis.evaluate(points.data(), npoint, 1, 0, basis.nao, o1.data(), o1.size());
    basis.evaluate(points.data(), npoint, 2, 0, basis.nao, o2.data(), o2.size());
    // Order 3 uses the independent generated_ao::axis_nonzero + accumulate_spatial_jets path.
    basis.evaluate(points.data(), npoint, 3, 0, basis.nao, o3.data(), o3.size());
    const auto check_match = [&](const std::vector<double>& actual, std::size_t jets,
                                 const char* msg) {
      for (std::size_t i = 0; i < jets * stride; ++i) {
        const double diff = std::abs(actual[i] - o3[i]);
        if (!std::isfinite(actual[i]) || diff > 1.0e-13 * (1.0 + std::abs(o3[i])))
          throw std::runtime_error(std::string(msg) + ": error=" + std::to_string(diff));
      }
    };
    check_match(o0, 1, "factored AO order 0 disagrees with order 3 oracle");
    check_match(o1, 4, "factored AO order 1 disagrees with order 3 oracle");
    check_match(o2, 10, "factored AO order 2 disagrees with order 3 oracle");
    // Far-field tile (points >= 512, all at distance ~95 Bohr) must screen cleanly to 0.
    for (std::size_t j = 0; j < 10; ++j)
      for (std::size_t pt = 512; pt < npoint; ++pt)
        for (std::size_t ao = 0; ao < basis.nao; ++ao)
          require(o2[(j * npoint + pt) * basis.nao + ao] == 0.0,
                  "far-field screened AO tile did not evaluate to exact zero");
  }

  // Regression (PR #3713): very diffuse primitive whose factored g2 = 4*alpha^2*radial
  // underflows must fall back to the generated axis-power evaluator and keep the
  // positive xx second derivative at x = sqrt(1 / alpha).
  {
    generativeqc::core::System diffuse;
    diffuse.atoms = {{1, {0.0, 0.0, 0.0}}};
    diffuse.shells = {{0, 0, {{1.0e-125, 1.0}}}};
    std::string detail;
    require(validate_and_normalize(diffuse, detail) == GENERATIVEQC_STATUS_SUCCESS,
            "diffuse s primitive fixture failed validation");
    const AoBasis basis(diffuse);
    const double x = std::sqrt(1.0 / 1.0e-125);
    const std::array<double, 3> pt{x, 0.0, 0.0};
    std::vector<double> o2(10, 0.0), o3(20, 0.0);
    basis.evaluate(pt.data(), 1, 2, 0, 1, o2.data(), o2.size());
    basis.evaluate(pt.data(), 1, 3, 0, 1, o3.data(), o3.size());
    // Jet index 4 is d^2/dx^2 (after val, dx, dy, dz).
    require(o3[4] > 0.0 && o2[4] > 0.0 && std::abs(o2[4] - o3[4]) <= 1.0e-12 * std::abs(o3[4]),
            "diffuse primitive order-2 xx derivative underflowed or flipped sign");
  }
}

}  // namespace

int main() {
  try {
    const auto b3_point =
        generativeqc::dft::generated::b3lyp_polarized(0.3, 0.2, 0.015, 0.003, 0.01);
    // Pinned independently with PySCF 2.14.0 / Libxc 7.0.0 B3LYP.
    const std::array<double, 6> b3_oracle{-0.26232290280116083,  -0.7122471845474007,
                                          -0.647404446702975,    -0.014654598299102754,
                                          0.0016566689256405436, -0.022748740576278376};
    require(std::abs(b3_point.energy_density - b3_oracle[0]) < 2e-13,
            "B3LYP semilocal scalar differs from pinned Libxc oracle");
    for (std::size_t i = 0; i < 5; ++i)
      require(std::abs(b3_point.feature_derivative[i] - b3_oracle[i + 1]) < 2e-13,
              "B3LYP semilocal derivative differs from pinned Libxc oracle");
    require(std::abs(generativeqc::dft::generated::kB3lypExactExchange - 0.2) < 1e-16,
            "B3LYP generated exact-exchange fraction disagrees with MethodIR");

    const auto wb_point =
        generativeqc::dft::generated::wb97mv_polarized(0.3, 0.2, 0.015, 0.003, 0.01, 0.08, 0.05);
    const std::array<double, 8> wb_oracle{
        -0.20814586702136345, -0.5948515352856814,  -0.5697576268765359, -0.01082457361721382, 0.0,
        -0.01425699937015483, -0.05540206273456351, -0.05804981432341172};
    require(std::abs(wb_point.energy_density - wb_oracle[0]) < 3e-12,
            "omegaB97M-V semilocal scalar differs from pinned Libxc oracle");
    for (std::size_t i = 0; i < 7; ++i)
      require(std::abs(wb_point.feature_derivative[i] - wb_oracle[i + 1]) < 3e-11,
              "omegaB97M-V semilocal derivative differs from pinned Libxc oracle");

    const auto wb_tail = generativeqc::dft::generated::wb97mv_polarized(
        5e-11, 5e-11, 2.5e-31, 2.5e-31, 2.5e-31, 5e-13, 5e-13);
    require(std::isfinite(wb_tail.energy_density),
            "omegaB97M-V large-a production energy is nonfinite");
    for (double derivative : wb_tail.feature_derivative)
      require(std::isfinite(derivative), "omegaB97M-V large-a production derivative is nonfinite");

    require(std::abs(generativeqc::dft::generated::kWb97mvDensityThreshold - 1.0e-13) < 1e-30 &&
                std::abs(generativeqc::dft::generated::kWb97mvTauThreshold - 1.0e-20) < 1e-37 &&
                std::abs(generativeqc::dft::generated::kWb97mvSmoothLrCutoff - 1.35) < 1e-15 &&
                generativeqc::dft::generated::kWb97mvSmoothLrOrder == 16,
            "omegaB97M-V generated work_mgga/smooth-LR policy changed");

    const double wb_screened_rho[2]{4.0e-14, 5.0e-14};
    const double wb_screened_gradient[2][3]{{1.0e-20, 0.0, 0.0}, {0.0, 1.0e-20, 0.0}};
    const double wb_screened_tau[2]{1.0e-21, 2.0e-21};
    const auto wb_screened = generativeqc::dft::evaluate_wb97mv_point(
        wb_screened_rho, wb_screened_gradient, wb_screened_tau);
    require(wb_screened.energy == 0.0 && wb_screened.rho[0] == 0.0 && wb_screened.rho[1] == 0.0,
            "omegaB97M-V work_mgga total-density screen is not exact zero");

    const double wb_minority_rho[2]{0.0, 1.0e-4};
    const double wb_minority_gradient[2][3]{};
    const double wb_minority_tau[2]{0.0, 1.0e-5};
    const auto wb_minority = generativeqc::dft::evaluate_wb97mv_point(
        wb_minority_rho, wb_minority_gradient, wb_minority_tau);
    require(std::isfinite(wb_minority.energy) && std::isfinite(wb_minority.rho[0]) &&
                std::isfinite(wb_minority.rho[1]),
            "omegaB97M-V work_mgga spin-feature floors are nonfinite");

    const double wb_vacuum_rho[2]{};
    const double wb_vacuum_gradient[2][3]{};
    const double wb_vacuum_tau[2]{};
    const auto wb_vacuum =
        generativeqc::dft::evaluate_wb97mv_point(wb_vacuum_rho, wb_vacuum_gradient, wb_vacuum_tau);
    require(wb_vacuum.energy == 0.0 && wb_vacuum.rho[0] == 0.0 && wb_vacuum.rho[1] == 0.0 &&
                wb_vacuum.kinetic[0] == 0.0 && wb_vacuum.kinetic[1] == 0.0,
            "omegaB97M-V exact vacuum is not canonical zero");
    const auto pw91_point =
        generativeqc::dft::generated::pw91_polarized(0.3, 0.2, 0.015, 0.003, 0.01);
    // Pinned independently with PySCF 2.14.0 / Libxc 7.0.0 PW91.
    const std::array<double, 6> pw91_oracle{-0.3282121838488419, -0.8954942661475697,
                                            -0.8067117696168564, -0.007339659490082176,
                                            0.02173376863067051, -0.02517931481430781};
    require(std::abs(pw91_point.energy_density - pw91_oracle[0]) < 2e-13,
            "PW91 generic-GGA scalar differs from pinned Libxc oracle");
    for (std::size_t i = 0; i < 5; ++i)
      require(std::abs(pw91_point.feature_derivative[i] - pw91_oracle[i + 1]) < 2e-13,
              "PW91 generic-GGA derivative differs from pinned Libxc oracle");

    const auto scan_point =
        generativeqc::dft::generated::scan_polarized(0.55, 0.25, 0.025, 0.006, 0.018, 0.3, 0.16);
    // Sum of pinned independent Libxc 7.0.0 MGGA_X_SCAN + MGGA_C_SCAN bulk fixtures.
    const std::array<double, 8> scan_oracle{
        -0.6716431723099776,   -1.2121359952027473,   -0.975507137482233,  -0.00557843033514503,
        0.0063013418044912395, -0.029931891669623255, 0.02202134320410421, 0.04542853626023215};
    require(std::abs(scan_point.energy_density - scan_oracle[0]) < 2e-13,
            "SCAN generic-MGGA scalar differs from pinned Libxc oracle");
    for (std::size_t i = 0; i < 7; ++i)
      require(std::abs(scan_point.feature_derivative[i] - scan_oracle[i + 1]) < 2e-13,
              "SCAN generic-MGGA derivative differs from pinned Libxc oracle");

    std::ifstream xc_fixture(GENERATIVEQC_SOURCE_DIR "/tests/data/xc/scf_domain.tsv");
    require(static_cast<bool>(xc_fixture), "missing independent XC SCF-domain fixture");
    std::string xc_line;
    std::size_t lda_rows = 0, pbe_rows = 0;
    while (std::getline(xc_fixture, xc_line)) {
      if (xc_line.empty() || xc_line[0] == '#') continue;
      std::istringstream row(xc_line);
      int pbe = 0, oracle = 0;
      double rho[2]{}, gradient[2][3]{}, expected[9]{};
      row >> pbe >> oracle >> rho[0] >> rho[1];
      for (auto& spin : gradient)
        for (double& component : spin) row >> component;
      for (double& component : expected) row >> component;
      require(static_cast<bool>(row), "malformed XC SCF-domain fixture");
      if (pbe == 0) {
        const auto value =
            generativeqc::dft::generated::lda_xc_pw_polarized_production(rho[0], rho[1]);
        const double actual[]{value.energy_density, value.feature_derivative[0],
                              value.feature_derivative[1]};
        for (unsigned i = 0; i < 3; ++i) {
          const double tolerance = 5.0e-10 * std::abs(expected[i]) + 1.0e-322;
          require(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) <= tolerance,
                  "compiler-owned polarized LDA differs from independent SCF-domain reference");
        }
        for (unsigned i = 3; i < 9; ++i)
          require(expected[i] == 0.0, "independent LDA fixture has a gradient coefficient");
        ++lda_rows;
      } else {
        const auto value =
            generativeqc::dft::generated::pbe_polarized_production(rho[0], rho[1], gradient);
        const double actual[]{
            value.energy_density, value.rho[0],         value.rho[1],
            value.gradient[0][0], value.gradient[0][1], value.gradient[0][2],
            value.gradient[1][0], value.gradient[1][1], value.gradient[1][2],
        };
        for (unsigned i = 0; i < 9; ++i) {
          const double tolerance = 5.0e-10 * std::abs(expected[i]) + 1.0e-322;
          require(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) <= tolerance,
                  "compiler-owned polarized PBE differs from independent SCF-domain reference");
        }
        ++pbe_rows;
      }
    }
    require(lda_rows == 36, "incomplete independent polarized LDA reference coverage");
    require(pbe_rows == 61, "incomplete independent polarized PBE reference coverage");
    const auto lda_vacuum = generativeqc::dft::generated::lda_xc_pw_polarized_production(0.0, 0.0);
    require(lda_vacuum.energy_density == 0.0 && lda_vacuum.feature_derivative[0] == 0.0 &&
                lda_vacuum.feature_derivative[1] == 0.0,
            "compiler-owned polarized LDA vacuum limit is wrong");
    const double zero_gradient[2][3]{};
    const auto generated_pbe_vacuum =
        generativeqc::dft::generated::pbe_polarized_production(0.0, 0.0, zero_gradient);
    require(generated_pbe_vacuum.energy_density == 0.0 && generated_pbe_vacuum.rho[0] == 0.0 &&
                generated_pbe_vacuum.rho[1] == 0.0,
            "compiler-owned polarized PBE vacuum limit is wrong");

    {
      const double rho[2]{0.3, 0.2};
      const double gradient[2][3]{{0.11, -0.07, 0.03}, {-0.02, 0.09, -0.04}};
      for (const auto scales :
           {std::array<double, 2>{0.75, 1.0}, std::array<double, 2>{0.37, 0.61}}) {
        const auto expected =
            generativeqc::dft::point::evaluate(true, rho, gradient, scales[0], scales[1]);
        const auto actual = generativeqc::dft::generated::pbe_polarized_production(
            rho[0], rho[1], gradient, scales[0], scales[1]);
        const double generated[]{
            actual.energy_density, actual.rho[0],         actual.rho[1],
            actual.gradient[0][0], actual.gradient[0][1], actual.gradient[0][2],
            actual.gradient[1][0], actual.gradient[1][1], actual.gradient[1][2],
        };
        const double reference[]{
            expected.energy,         expected.rho[0],         expected.rho[1],
            expected.gradient[0][0], expected.gradient[0][1], expected.gradient[0][2],
            expected.gradient[1][0], expected.gradient[1][1], expected.gradient[1][2],
        };
        require(expected.valid, "independent scaled PBE oracle rejected an interior point");
        for (unsigned i = 0; i < 9; ++i)
          require(std::abs(generated[i] - reference[i]) <
                      3.0e-13 * std::max(1.0, std::abs(reference[i])),
                  "generated PBE X/C scaling differs from the independent point oracle");
      }
    }

    const auto cam_point =
        generativeqc::dft::generated::cam_b3lyp_polarized(0.3, 0.2, 0.015, 0.003, 0.01);
    const std::array<double, 6> cam_oracle{-0.22534883092171914, -0.6376091098611569,
                                           -0.5721238021867927,  -0.012862968002481867,
                                           0.001656668925640544, -0.01898573870842516};
    require(std::abs(cam_point.energy_density - cam_oracle[0]) < 2e-13,
            "CAM semilocal scalar differs from pinned Libxc oracle");
    for (std::size_t i = 0; i < 5; ++i)
      require(std::abs(cam_point.feature_derivative[i] - cam_oracle[i + 1]) < 2e-13,
              "CAM semilocal derivative differs from pinned Libxc oracle");

    const auto system = h2();
    const generativeqc::dft::GridSpec small{1, 2, 2, 4, 3, 1.0e-12};
    const generativeqc::dft::MolecularGrid grid(system, small);
    require(grid.point_count() == 32, "small DFT grid point count is wrong");
    const std::array<double, 3> first{0.21877959948235706, 0.0, -0.15470053837925155};
    for (unsigned axis = 0; axis < 3; ++axis)
      require(std::abs(grid.points()[axis] - first[axis]) < 3.0e-15,
              "small DFT grid ordering/value differs from GridSpec v1");
    require(std::abs(grid.weights()[0] - 0.09065640301154727) < 3.0e-14,
            "small DFT grid Becke weight differs from GridSpec v1");

    const generativeqc::dft::AoBasis basis(system);
#if GENERATIVEQC_HAS_CUDA
    // The compiler grid boundary survives the resident-KS replacement. Its
    // host/device failures must preserve OOM and clear unpublished ownership.
    // These injected failures precede device setup; KS arena OOM behavior is
    // separately exercised through the public resource-budget tests.
    const std::size_t dimensions[]{basis.natom, basis.nprimitive, basis.nao};
    for (auto fail : {grid_cuda_fail_next_allocation_for_test_v1,
                      grid_cuda_fail_next_host_allocation_for_test_v1}) {
      char error[256]{};
      void* failed_owner = error;
      fail();
      require(grid_cuda_create_v1(0, 8, 0, dimensions, basis.packed.data(), 7, 0, 0, &failed_owner,
                                  error, sizeof(error)) == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
                  failed_owner == nullptr,
              "compiler CUDA grid allocation failure lost its status or output invariant");
    }
#endif
    const std::vector<double> density{0.8, 0.2, 0.2, 0.6};
    const auto reference = generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, density, 7);
    require(std::isfinite(reference.energy) && reference.energy < 0.0,
            "LDA fixed-density energy is invalid");
    require(reference.potential.size() == 4 && reference.points == 32,
            "LDA fixed-density result dimensions are wrong");
    const std::vector<double> direction{0.3, -0.2, -0.2, 0.1};
    for (double step : {1.0e-3, 3.0e-4, 1.0e-4}) {
      std::vector<double> plus = density, minus = density;
      for (std::size_t i = 0; i < density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, plus, 11).energy -
           generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, minus, 11).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i)
        trace += reference.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 2.0e-7,
              "LDA potential violates delta E = Tr(V delta D)");
    }
    std::vector<double> zero(4);
    const auto vacuum = generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, zero);
    require(vacuum.energy == 0.0 && vacuum.electrons == 0.0 &&
                std::count(vacuum.potential.begin(), vacuum.potential.end(), 0.0) == 4,
            "LDA tail-v1 zero-density limit is wrong");
    const std::vector<double> tiny{std::numeric_limits<double>::denorm_min(), 0.0, 0.0, 0.0};
    const auto tail = generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, tiny);
    require(std::isfinite(tail.energy) &&
                std::all_of(tail.potential.begin(), tail.potential.end(),
                            [](double value) { return std::isfinite(value); }),
            "LDA sixth-root tail algebra is nonfinite at the smallest positive density");
    bool negative_rejected = false;
    try {
      const std::vector<double> negative{-0.8, 0.0, 0.0, -0.6};
      (void)generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, negative);
    } catch (const std::domain_error&) {
      negative_rejected = true;
    }
    require(negative_rejected, "LDA tail-v1 accepted negative real-space density");
    bool nonfinite_rejected = false;
    try {
      auto nonfinite = density;
      nonfinite[0] = std::numeric_limits<double>::infinity();
      (void)generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, nonfinite);
    } catch (const std::invalid_argument&) {
      nonfinite_rejected = true;
    }
    require(nonfinite_rejected, "LDA tail-v1 accepted a nonfinite AO density matrix");

    const auto pbe = generativeqc::dft::integrate_pbe_rks(basis, grid, density, 5);
    require(std::isfinite(pbe.energy) && pbe.energy < 0.0 &&
                pbe.potential.size() == density.size() && pbe.points == 32,
            "PBE fixed-density integral is invalid");
    for (double value : pbe.potential)
      require(std::isfinite(value), "PBE fixed-density potential is nonfinite");
    const auto ao_cache_bytes = generativeqc::dft::rks_ao_cache_bytes(basis, grid, 1);
    auto ao_cache = generativeqc::dft::prepare_rks_ao_cache(basis, grid, 1);
    require(ao_cache_bytes == 4 * grid.point_count() * basis.nao * sizeof(double) &&
                ao_cache.numeric_capacity_bytes() == ao_cache_bytes && ao_cache.order == 1 &&
                ao_cache.points == grid.point_count() && ao_cache.nao == basis.nao,
            "prepared RKS AO cache has the wrong bounded layout");
    const auto streamed_tail =
        generativeqc::dft::integrate_pbe_rks_with_tail(basis, grid, density, 5);
    const auto cached_tail = generativeqc::dft::integrate_pbe_rks_with_tail_scaled_cached(
        basis, grid, density, 5, {}, 1.0, 1.0, ao_cache);
    require(cached_tail.energy == streamed_tail.energy &&
                cached_tail.electrons == streamed_tail.electrons &&
                cached_tail.potential == streamed_tail.potential,
            "prepared RKS AO cache changed PBE energy/electrons/potential");
    // The optimized triangular contraction must retain the established
    // tolerance for slightly asymmetric caller storage by consuming D_uv+D_vu,
    // rather than silently trusting only one triangle.
    const std::vector<double> near_symmetric_density{0.8, 0.2 + 5.0e-12, 0.2 - 5.0e-12, 0.6};
    const auto near_symmetric =
        generativeqc::dft::integrate_pbe_rks(basis, grid, near_symmetric_density, 5);
    require(std::abs(near_symmetric.energy - pbe.energy) < 2.0e-14,
            "triangular PBE contraction changed accepted near-symmetric density semantics");
    for (std::size_t i = 0; i < pbe.potential.size(); ++i)
      require(std::abs(near_symmetric.potential[i] - pbe.potential[i]) < 2.0e-14,
              "triangular PBE potential changed accepted near-symmetric density semantics");
    // #237 Slice A: delta-D may be signed/indefinite. Contract its
    // *linear* rho/grad-rho features separately, then recompute nonlinear PBE
    // from the reconstructed total features. The exact incremental result must
    // match a full target-density build, including exact Vxc differences.
    const std::vector<double> incremental_delta{3.0e-3, -4.0e-3, -4.0e-3, -2.0e-3};
    std::vector<double> incremental_target = density;
    for (std::size_t i = 0; i < density.size(); ++i) incremental_target[i] += incremental_delta[i];
    const auto incremental = generativeqc::dft::integrate_pbe_rks_incremental_exact(
        basis, grid, density, incremental_delta, 5);
    const auto incremental_full =
        generativeqc::dft::integrate_pbe_rks_with_tail(basis, grid, incremental_target, 5);
    const auto incremental_anchor =
        generativeqc::dft::integrate_pbe_rks_with_tail(basis, grid, density, 5);
    require(std::abs(incremental.total.energy - incremental_full.energy) < 2.0e-14 &&
                std::abs(incremental.total.electrons - incremental_full.electrons) < 2.0e-14,
            "exact incremental PBE total differs from a full target build");
    require(std::abs(incremental.energy_difference -
                     (incremental_full.energy - incremental_anchor.energy)) < 2.0e-14,
            "exact incremental PBE energy difference is not anchor-relative");
    for (std::size_t i = 0; i < incremental_full.potential.size(); ++i) {
      require(std::abs(incremental.total.potential[i] - incremental_full.potential[i]) < 2.0e-14,
              "exact incremental PBE potential differs from a full target build");
      require(std::abs(incremental.potential_difference[i] -
                       (incremental_full.potential[i] - incremental_anchor.potential[i])) < 2.0e-14,
              "exact incremental PBE potential difference is not anchor-relative");
    }
    const std::vector<double> zero_delta(density.size(), 0.0);
    const auto unchanged =
        generativeqc::dft::integrate_pbe_rks_incremental_exact(basis, grid, density, zero_delta, 3);
    require(std::abs(unchanged.energy_difference) < 2.0e-14 &&
                std::all_of(unchanged.potential_difference.begin(),
                            unchanged.potential_difference.end(),
                            [](double value) { return std::abs(value) < 2.0e-14; }),
            "zero delta-D did not cancel exactly in incremental PBE");

    const auto pbe_interior_tail =
        generativeqc::dft::integrate_pbe_rks_with_tail(basis, grid, density, 5);
    require(std::abs(pbe_interior_tail.energy - pbe.energy) < 2.0e-14 &&
                pbe_interior_tail.potential == pbe.potential,
            "PBE scaled-v1 domain changed an interior point result");

    // Values from tests/reference_data/xc_integration/h2.npz, generated by
    // PySCF 2.14.0 / Libxc 7.0.0 on this exact 32-point GridSpec v1 grid.
    const std::vector<double> reference_density{1.2007575959127958, 0.011302590336886256,
                                                0.011302590336886256, 0.462144452714005};
    const generativeqc::dft::GridSpec cam_interior_spec{1, 1, 2, 4, 3, 1.0e-12};
    const generativeqc::dft::MolecularGrid cam_interior_grid(system, cam_interior_spec);
    const auto b3 =
        generativeqc::dft::integrate_b3lyp_rks(basis, cam_interior_grid, reference_density, 7);
    require(std::isfinite(b3.energy) && b3.potential.size() == reference_density.size(),
            "B3LYP MethodIR semilocal integration is invalid on the audited grid");
    for (double step : {1.0e-5, 3.0e-6}) {
      std::vector<double> plus = reference_density, minus = reference_density;
      for (std::size_t i = 0; i < reference_density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_b3lyp_rks(basis, cam_interior_grid, plus, 7).energy -
           generativeqc::dft::integrate_b3lyp_rks(basis, cam_interior_grid, minus, 7).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i) trace += b3.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 3.0e-6,
              "B3LYP semilocal potential violates delta E = Tr(V delta D)");
    }

    const auto pw91 =
        generativeqc::dft::integrate_pw91_rks(basis, cam_interior_grid, reference_density, 7);
    require(std::isfinite(pw91.energy) && pw91.potential.size() == reference_density.size(),
            "PW91 generic-GGA native integration is invalid on the audited interior grid");
    for (double step : {1.0e-5, 3.0e-6}) {
      std::vector<double> plus = reference_density, minus = reference_density;
      for (std::size_t i = 0; i < reference_density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_pw91_rks(basis, cam_interior_grid, plus, 7).energy -
           generativeqc::dft::integrate_pw91_rks(basis, cam_interior_grid, minus, 7).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i) trace += pw91.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 3.0e-6,
              "PW91 generic-GGA potential violates delta E = Tr(V delta D)");
    }
    std::vector<double> pw91_alpha(reference_density.size()), pw91_beta(reference_density.size());
    for (std::size_t i = 0; i < reference_density.size(); ++i)
      pw91_alpha[i] = pw91_beta[i] = 0.5 * reference_density[i];
    const auto pw91_uks =
        generativeqc::dft::integrate_pw91_uks(basis, cam_interior_grid, pw91_alpha, pw91_beta, 7);
    require(std::abs(pw91_uks.energy - pw91.energy) < 2.0e-12,
            "PW91 generic-GGA equal-spin UKS energy differs from RKS");
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < pw91.potential.size(); ++i)
        require(std::abs(pw91_uks.potential[spin][i] - pw91.potential[i]) < 2.0e-11,
                "PW91 generic-GGA equal-spin UKS potential differs from RKS");

    const auto r2scan =
        generativeqc::dft::integrate_r2scan_rks(basis, cam_interior_grid, reference_density, 7);
    require(std::isfinite(r2scan.energy) && r2scan.potential.size() == reference_density.size(),
            "r2SCAN generic-semilo native integration is invalid on the audited grid");
    for (double step : {1.0e-5, 3.0e-6}) {
      std::vector<double> plus = reference_density, minus = reference_density;
      for (std::size_t i = 0; i < reference_density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_r2scan_rks(basis, cam_interior_grid, plus, 7).energy -
           generativeqc::dft::integrate_r2scan_rks(basis, cam_interior_grid, minus, 7).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i)
        trace += r2scan.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 3.0e-6,
              "r2SCAN generic-semilo potential violates delta E = Tr(V delta D)");
    }
    std::vector<double> r2scan_alpha(reference_density.size()),
        r2scan_beta(reference_density.size());
    for (std::size_t i = 0; i < reference_density.size(); ++i)
      r2scan_alpha[i] = r2scan_beta[i] = 0.5 * reference_density[i];
    const auto r2scan_uks = generativeqc::dft::integrate_r2scan_uks(basis, cam_interior_grid,
                                                                    r2scan_alpha, r2scan_beta, 7);
    require(std::abs(r2scan_uks.energy - r2scan.energy) < 2.0e-12,
            "r2SCAN generic-semilo equal-spin UKS energy differs from RKS");
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < r2scan.potential.size(); ++i)
        require(std::abs(r2scan_uks.potential[spin][i] - r2scan.potential[i]) < 2.0e-11,
                "r2SCAN generic-semilo equal-spin UKS potential differs from RKS");
    // Unequal spins exercise the independent vtau/2 channels and ragged AO tiles.
    for (std::size_t i = 0; i < reference_density.size(); ++i) {
      r2scan_alpha[i] = 0.7 * reference_density[i];
      r2scan_beta[i] = 0.3 * reference_density[i];
    }
    const auto open_r2scan = generativeqc::dft::integrate_r2scan_uks(basis, cam_interior_grid,
                                                                     r2scan_alpha, r2scan_beta, 3);
    const auto whole_r2scan = generativeqc::dft::integrate_r2scan_uks(
        basis, cam_interior_grid, r2scan_alpha, r2scan_beta, cam_interior_grid.point_count());
    require(std::abs(open_r2scan.energy - whole_r2scan.energy) < 2.0e-13,
            "r2SCAN semilocal energy depends on AO tile partition");
    for (unsigned spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < reference_density.size(); ++i)
        require(
            std::abs(open_r2scan.potential[spin][i] - whole_r2scan.potential[spin][i]) < 2.0e-12,
            "r2SCAN unequal-spin potential depends on AO tile partition");
    for (double step : {1.0e-5, 3.0e-6}) {
      auto ap = r2scan_alpha, am = r2scan_alpha, bp = r2scan_beta, bm = r2scan_beta;
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i) {
        ap[i] += step * direction[i];
        am[i] -= step * direction[i];
        bp[i] -= 0.4 * step * direction[i];
        bm[i] += 0.4 * step * direction[i];
        trace += (open_r2scan.potential[0][i] - 0.4 * open_r2scan.potential[1][i]) * direction[i];
      }
      const double difference =
          (generativeqc::dft::integrate_r2scan_uks(basis, cam_interior_grid, ap, bp, 3).energy -
           generativeqc::dft::integrate_r2scan_uks(basis, cam_interior_grid, am, bm, 3).energy) /
          (2.0 * step);
      require(std::isfinite(difference) && std::abs(difference - trace) < 3.0e-6,
              "r2SCAN unequal-spin potential violates delta E = Tr(Va dDa + Vb dDb)");
    }

    // A genuine unequal-spin perturbation must use both independent Vxc blocks.
    for (std::size_t i = 0; i < reference_density.size(); ++i) {
      pw91_alpha[i] = 0.7 * reference_density[i];
      pw91_beta[i] = 0.3 * reference_density[i];
    }
    const auto open_pw91 =
        generativeqc::dft::integrate_pw91_uks(basis, cam_interior_grid, pw91_alpha, pw91_beta, 3);
    for (double step : {1.0e-5, 3.0e-6}) {
      auto ap = pw91_alpha, am = pw91_alpha, bp = pw91_beta, bm = pw91_beta;
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i) {
        ap[i] += step * direction[i];
        am[i] -= step * direction[i];
        bp[i] -= 0.4 * step * direction[i];
        bm[i] += 0.4 * step * direction[i];
        trace += (open_pw91.potential[0][i] - 0.4 * open_pw91.potential[1][i]) * direction[i];
      }
      const double difference =
          (generativeqc::dft::integrate_pw91_uks(basis, cam_interior_grid, ap, bp, 3).energy -
           generativeqc::dft::integrate_pw91_uks(basis, cam_interior_grid, am, bm, 3).energy) /
          (2.0 * step);
      require(std::isfinite(difference) && std::abs(difference - trace) < 3.0e-6,
              "PW91 unequal-spin potential violates delta E = Tr(Va dDa + Vb dDb)");
    }

    const auto cam =
        generativeqc::dft::integrate_cam_b3lyp_rks(basis, cam_interior_grid, reference_density, 7);
    require(std::isfinite(cam.energy) && cam.potential.size() == reference_density.size(),
            "CAM-B3LYP MethodIR semilocal integration is invalid on the audited grid");
    for (double step : {1.0e-5, 3.0e-6}) {
      std::vector<double> plus = reference_density, minus = reference_density;
      for (std::size_t i = 0; i < reference_density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_cam_b3lyp_rks(basis, cam_interior_grid, plus, 7).energy -
           generativeqc::dft::integrate_cam_b3lyp_rks(basis, cam_interior_grid, minus, 7).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i) trace += cam.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 3.0e-6,
              "CAM-B3LYP semilocal potential violates delta E = Tr(V delta D)");
    }
    const generativeqc::dft::MolecularGrid default_grid(system);
    bool default_grid_rejected = false;
    try {
      (void)generativeqc::dft::integrate_pbe_rks(basis, default_grid, reference_density);
    } catch (const std::domain_error&) {
      default_grid_rejected = true;
    }
    require(default_grid_rejected, "PBE tail-v1 accepted an unsupported default-grid tail");
    const auto pbe_tail =
        generativeqc::dft::integrate_pbe_rks_with_tail(basis, default_grid, reference_density, 113);
    require(std::isfinite(pbe_tail.energy) && std::isfinite(pbe_tail.electrons) &&
                std::all_of(pbe_tail.potential.begin(), pbe_tail.potential.end(),
                            [](double value) { return std::isfinite(value); }),
            "PBE scaled-v1 domain produced a nonfinite default-grid result");
    for (double step : {1.0e-5, 3.0e-6}) {
      std::vector<double> plus = reference_density, minus = reference_density;
      for (std::size_t i = 0; i < reference_density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_pbe_rks_with_tail(basis, default_grid, plus, 113).energy -
           generativeqc::dft::integrate_pbe_rks_with_tail(basis, default_grid, minus, 113).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i)
        trace += pbe_tail.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 2.0e-6,
              "PBE scaled-v1 domain violates delta E = Tr(V delta D)");
    }
    const auto reference_pbe =
        generativeqc::dft::integrate_pbe_rks(basis, grid, reference_density, 7);
    require(std::abs(reference_pbe.energy - (-0.23010116952210713)) < 2.0e-10,
            "native PBE energy differs from the independent fixture");
    require(std::abs(reference_pbe.electrons - 0.5309124083146364) < 2.0e-10,
            "native PBE electron integral differs from the independent fixture");
    const std::array<double, 4> reference_potential{-0.1903934858683413, -0.07901244667607567,
                                                    -0.07901244667607567, -0.15198583764323192};
    for (std::size_t i = 0; i < reference_potential.size(); ++i)
      require(std::abs(reference_pbe.potential[i] - reference_potential[i]) < 2.0e-10,
              "native PBE potential differs from the independent fixture");

    std::vector<double> alpha_density(density.size()), beta_density(density.size());
    for (std::size_t i = 0; i < density.size(); ++i) {
      alpha_density[i] = 0.5 * density[i];
      beta_density[i] = 0.5 * density[i];
    }
    const auto lda_uks =
        generativeqc::dft::integrate_lda_xc_pw_uks(basis, grid, alpha_density, beta_density, 7);
    require(std::abs(lda_uks.energy - reference.energy) < 2.0e-12 &&
                std::abs(lda_uks.electrons[0] - 0.5 * reference.electrons) < 2.0e-12 &&
                std::abs(lda_uks.electrons[1] - 0.5 * reference.electrons) < 2.0e-12,
            "polarized LDA fixed-density energy or electron split differs from RKS");
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < reference.potential.size(); ++i)
        require(std::abs(lda_uks.potential[spin][i] - reference.potential[i]) < 2.0e-12,
                "polarized LDA equal-spin potential differs from RKS");
    const auto pbe_uks =
        generativeqc::dft::integrate_pbe_uks_with_tail(basis, grid, alpha_density, beta_density, 7);
    require(std::abs(pbe_uks.energy - pbe.energy) < 2.0e-12 &&
                std::abs(pbe_uks.electrons[0] - 0.5 * pbe.electrons) < 2.0e-12 &&
                std::abs(pbe_uks.electrons[1] - 0.5 * pbe.electrons) < 2.0e-12,
            "polarized PBE equal-spin energy or electron split differs from RKS");
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < pbe.potential.size(); ++i)
        require(std::abs(pbe_uks.potential[spin][i] - pbe.potential[i]) < 2.0e-11,
                "polarized PBE equal-spin potential differs from RKS");
    const auto wb_rks = generativeqc::dft::integrate_wb97mv_rks(basis, grid, density, 7);
    const auto wb_uks =
        generativeqc::dft::integrate_wb97mv_uks(basis, grid, alpha_density, beta_density, 7);
    require(std::isfinite(wb_rks.energy) && std::isfinite(wb_uks.energy) &&
                std::abs(wb_uks.energy - wb_rks.energy) < 2.0e-11,
            "omegaB97M-V equal-spin RKS/UKS semilocal energies disagree");
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t i = 0; i < wb_rks.potential.size(); ++i)
        require(std::abs(wb_uks.potential[spin][i] - wb_rks.potential[i]) < 3.0e-10,
                "omegaB97M-V equal-spin RKS/UKS semilocal potentials disagree");
    {
      constexpr double step = 3.0e-6;
      auto plus = density, minus = density;
      for (std::size_t i = 0; i < direction.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_wb97mv_rks(basis, grid, plus, 7).energy -
           generativeqc::dft::integrate_wb97mv_rks(basis, grid, minus, 7).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i)
        trace += wb_rks.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 4.0e-6,
              "omegaB97M-V semilocal potential violates delta E = Tr(V delta D)");
    }

    for (std::size_t spin = 0; spin < 2; ++spin) {
      for (double step : {1.0e-5, 3.0e-6}) {
        auto plus_alpha = alpha_density, minus_alpha = alpha_density;
        auto plus_beta = beta_density, minus_beta = beta_density;
        auto& plus = spin == 0 ? plus_alpha : plus_beta;
        auto& minus = spin == 0 ? minus_alpha : minus_beta;
        for (std::size_t i = 0; i < direction.size(); ++i) {
          plus[i] += step * direction[i];
          minus[i] -= step * direction[i];
        }
        const double finite_difference =
            (generativeqc::dft::integrate_pbe_uks_with_tail(basis, grid, plus_alpha, plus_beta, 9)
                 .energy -
             generativeqc::dft::integrate_pbe_uks_with_tail(basis, grid, minus_alpha, minus_beta, 9)
                 .energy) /
            (2.0 * step);
        double trace = 0.0;
        for (std::size_t i = 0; i < direction.size(); ++i)
          trace += pbe_uks.potential[spin][i] * direction[i];
        require(std::abs(finite_difference - trace) < 2.0e-6,
                "polarized PBE potential violates delta E = Tr(V_s delta D_s)");
      }
    }
    const auto fully_polarized_lda = generativeqc::dft::integrate_lda_xc_pw_uks(
        basis, default_grid, reference_density, zero, 113);
    const auto fully_polarized_pbe = generativeqc::dft::integrate_pbe_uks_with_tail(
        basis, default_grid, reference_density, zero, 113);
    // A vanishing minority density must approach the same functional as an
    // exactly empty spin. The former PBE-to-LDA dispatch caused a finite jump
    // here, despite both spin densities and gradients varying continuously.
    const auto polarized_small =
        generativeqc::dft::integrate_pbe_uks_with_tail(basis, grid, density, zero, 7);
    for (double fraction : {1e-15, 1e-12, 0.999e-10, 1.001e-10}) {
      auto minority = density;
      for (double& value : minority) value *= fraction;
      const auto nearby =
          generativeqc::dft::integrate_pbe_uks_with_tail(basis, grid, density, minority, 7);
      require(std::abs(nearby.energy - polarized_small.energy) < 1e-8,
              "PBE energy jumps between empty and nearly empty spin densities");
      for (std::size_t i = 0; i < density.size(); ++i)
        require(std::abs(nearby.potential[0][i] - polarized_small.potential[0][i]) < 1e-8,
                "PBE majority-spin potential jumps across the minority-spin boundary");
    }
    for (const auto* integral : {&fully_polarized_lda, &fully_polarized_pbe}) {
      require(std::isfinite(integral->energy) &&
                  std::all_of(integral->potential[0].begin(), integral->potential[0].end(),
                              [](double value) { return std::isfinite(value); }) &&
                  std::all_of(integral->potential[1].begin(), integral->potential[1].end(),
                              [](double value) { return std::isfinite(value); }),
              "polarized XC tail is nonfinite at complete spin polarization");
    }
    for (double step : {1.0e-5, 3.0e-6}) {
      auto plus = reference_density, minus = reference_density;
      for (std::size_t i = 0; i < direction.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_pbe_uks_with_tail(basis, default_grid, plus, zero, 113)
               .energy -
           generativeqc::dft::integrate_pbe_uks_with_tail(basis, default_grid, minus, zero, 113)
               .energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i)
        trace += fully_polarized_pbe.potential[0][i] * direction[i];
      require(std::abs(finite_difference - trace) < 2.0e-6,
              "fully polarized PBE active-spin potential violates delta E = Tr(Va delta Da)");
    }
    for (const auto integrate :
         {generativeqc::dft::integrate_lda_xc_pw_uks, generativeqc::dft::integrate_pbe_uks}) {
      // Unequal, nondiagonal spin states detect wrong total-density Hartree
      // conventions and spin/symmetric-matrix factors that singlets conceal.
      const std::vector<double> a{0.8, 0.12, 0.12, 0.4}, b{0.3, -0.05, -0.05, 0.2};
      const auto value = integrate(basis, grid, a, b, 7);
      const auto swapped = integrate(basis, grid, b, a, 11);
      require(std::abs(value.energy - swapped.energy) < 2e-14,
              "XC energy is not invariant under exchanging spins");
      for (unsigned spin = 0; spin < 2; ++spin) {
        for (std::size_t i = 0; i < 4; ++i)
          require(std::abs(value.potential[spin][i] - swapped.potential[1 - spin][i]) < 2e-14,
                  "XC spin potentials did not exchange independently");
        for (const auto delta : {direction, std::vector<double>{0, 0.2, 0.2, 0}}) {
          auto plus_a = a, minus_a = a, plus_b = b, minus_b = b;
          constexpr double step = 1e-5;
          for (std::size_t i = 0; i < 4; ++i) {
            (spin == 0 ? plus_a : plus_b)[i] += step * delta[i];
            (spin == 0 ? minus_a : minus_b)[i] -= step * delta[i];
          }
          const double fd = (integrate(basis, grid, plus_a, plus_b, 9).energy -
                             integrate(basis, grid, minus_a, minus_b, 13).energy) /
                            (2 * step);
          double trace = 0;
          for (std::size_t i = 0; i < 4; ++i) trace += value.potential[spin][i] * delta[i];
          require(std::abs(fd - trace) < 2e-9, "UKS discrete variational identity failed");
          require(std::abs(fd - 0.5 * trace) > 1e-4 && std::abs(fd - 2.0 * trace) > 1e-4,
                  "UKS derivative test cannot detect wrong symmetric/spin factors");
        }
      }
      const auto empty = integrate(basis, grid, a, zero, 7);
      require(empty.electrons[1] == 0.0 && std::isfinite(empty.energy),
              "empty spin channel was rejected or assigned electrons");
    }
    for (double step : {1.0e-4, 3.0e-5}) {
      std::vector<double> plus = density, minus = density;
      for (std::size_t i = 0; i < density.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      const double finite_difference =
          (generativeqc::dft::integrate_pbe_rks(basis, grid, plus, 9).energy -
           generativeqc::dft::integrate_pbe_rks(basis, grid, minus, 9).energy) /
          (2.0 * step);
      double trace = 0.0;
      for (std::size_t i = 0; i < direction.size(); ++i) trace += pbe.potential[i] * direction[i];
      require(std::abs(finite_difference - trace) < 2.0e-6,
              "PBE potential violates delta E = Tr(V delta D)");
    }
    const auto pbe_vacuum = generativeqc::dft::integrate_pbe_rks(basis, grid, zero);
    require(pbe_vacuum.energy == 0.0 && pbe_vacuum.electrons == 0.0 &&
                std::count(pbe_vacuum.potential.begin(), pbe_vacuum.potential.end(), 0.0) == 4,
            "PBE tail-v1 zero-density limit is wrong");
    bool pbe_tail_rejected = false;
    try {
      const std::vector<double> tiny{1.0e-30, 0.0, 0.0, 1.0e-30};
      (void)generativeqc::dft::integrate_pbe_rks(basis, grid, tiny);
    } catch (const std::domain_error&) {
      pbe_tail_rejected = true;
    }
    require(pbe_tail_rejected, "PBE tail-v1 accepted an out-of-domain density");
    check_ao_grid_low_order_jets();
    check_ao_grid_screening_and_factorization();
    stationary_pbe_xc_nuclear_finite_difference();
    stationary_b3lyp_xc_nuclear_finite_difference();
    tiled_b3lyp_potential();
    tiled_mgga_and_stationary_panels();
    active_ao_and_fp32_panel_parity();
    host_vv10_tau_transition();
    std::cout << "DFT GridSpec v1 and generated LDA fixed-density gates passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
