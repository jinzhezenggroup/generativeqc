#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/raw_source.hpp"
#include "scf/fock_prepared.hpp"

namespace {
thread_local std::size_t allocation_limit = std::numeric_limits<std::size_t>::max();
thread_local std::size_t refused_allocation_size = 0;
}  // namespace

void* operator new(std::size_t bytes) {
  if (bytes > allocation_limit || (refused_allocation_size && bytes == refused_allocation_size))
    throw std::bad_alloc();
  if (auto* result = std::malloc(std::max(bytes, std::size_t{1}))) return result;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using generativeqc::core::System;
using generativeqc::integrals::build_integrals;
using generativeqc::integrals::transform_integrals;
using generativeqc::posthf::RawSource;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected, const char* message) {
  require(std::isfinite(actual) && std::isfinite(expected), "nonfinite spherical ERI");
  if (std::abs(actual - expected) > 3.0e-12)
    throw std::runtime_error(std::string(message) +
                             ": error=" + std::to_string(std::abs(actual - expected)));
}

void compare_jk(std::span<const double> observed, std::span<const double> expected) {
  require(observed.size() == expected.size(), "shell J/K shape mismatch");
  for (std::size_t item = 0; item < observed.size(); ++item)
    close(observed[item], expected[item], "shell J/K differs from dense");
}

std::size_t index(std::size_t i, std::size_t j, std::size_t k, std::size_t l, std::size_t n) {
  return ((i * n + j) * n + k) * n + l;
}

System fixture(bool four_d, bool reversed, bool with_f = false) {
  System system;
  system.atoms = {
      {2, {0.1, -0.3, 0.2}}, {2, {-0.7, 0.8, 0.5}}, {2, {0.9, 0.2, -0.6}}, {2, {-0.4, -0.6, 0.7}}};
  if (four_d) {
    for (std::uint32_t atom = 0; atom < 4; ++atom)
      system.shells.push_back({atom, 2, {{0.35 + 0.1 * atom, 1.0}}});
  } else {
    system.shells = {{0, 0, {{0.9, 0.7}, {0.25, 0.3}}},
                     {1, 1, {{0.65, 0.8}, {0.18, -0.15}}},
                     {2, 2, {{0.4, 0.9}, {0.12, -0.1}}}};
  }
  if (with_f) system.shells.push_back({3, 3, {{0.55, 1.0}}});
  if (reversed) std::reverse(system.shells.begin(), system.shells.end());
  system.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  system.multiplicity = 1;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "spherical shell-local fixture normalization failed");
  return system;
}

void exercise_shell_fock() {
  using namespace generativeqc::scf;
  using generativeqc::integrals::CoulombShellStream;
  constexpr std::size_t cache_bytes = 2048;
  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    auto system = fixture(false, true, true);
    system.basis_representation = representation;
    const auto dense = build_integrals(system, false);
    const auto basis = dense.nbf;
    std::vector<double> alpha(basis * basis), beta(basis * basis);
    for (std::size_t item = 0; item < alpha.size(); ++item) {
      alpha[item] = static_cast<double>(item % 23) / 47.0 - 0.25;
      beta[item] = static_cast<double>(item % 17) / 67.0 - 0.125;
    }
    const CoulombShellStream uncached(system, 1e-12, 0);
    const CoulombShellStream cached(system, 1e-12, cache_bytes);
    const std::size_t value_cache_bytes = cached.capacity_bytes() - uncached.capacity_bytes();
    require(value_cache_bytes > 0 && value_cache_bytes <= cache_bytes,
            "shell cache exceeded its requested capacity");
    using Orbit = std::pair<std::array<std::size_t, 4>, double>;
    std::vector<Orbit> first, second;
    const auto cold = cached.visit([&](const auto& ao, double value) {
      first.emplace_back(ao, value);
      close(value, dense.eri[index(ao[0], ao[1], ao[2], ao[3], basis)],
            "shell integral differs from dense");
    });
    // Cold visit populates retained replay checkpoints (`chunks` and
    // `chunk_cursors`), which must be reflected in observed retained capacity.
    require(cached.capacity_bytes() >= uncached.capacity_bytes() + value_cache_bytes,
            "shell stream capacity must include retained replay checkpoints");
    const auto warm =
        cached.visit([&](const auto& ao, double value) { second.emplace_back(ao, value); });
    require(first == second && warm.cached_quartets && warm.computed_quartets &&
                warm.computed_primitive_quartets < cold.computed_primitive_quartets,
            "partial cache changed orbit order or failed to reuse integral work");

    // Force only the optional cache allocation to fail. The same geometry
    // must remain usable without caching or allocating a dense ERI array.
    auto fallback = [&] {
      struct Refuse {
        explicit Refuse(std::size_t bytes) { refused_allocation_size = bytes; }
        ~Refuse() { refused_allocation_size = 0; }
      } refuse(value_cache_bytes);
      return CoulombShellStream(system, 1e-12, cache_bytes);
    }();
    require(fallback.capacity_bytes() == uncached.capacity_bytes(),
            "refused cache allocation did not fall back to uncached shell streaming");

    for (auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
      const auto secondary =
          spin == FockSpin::Restricted ? std::span<const double>{} : std::span<const double>(beta);
      auto spec = make_hf_fock_spec(spin);
      spec.derivative_order = 0;
      const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
      const auto expected = build_exact_direct_jk(strategy, basis, dense.eri, alpha, secondary);
      auto check = [&](const DirectJkMatrices& jk) {
        compare_jk(jk.coulomb, expected.coulomb);
        compare_jk(jk.exchange_alpha, expected.exchange_alpha);
        compare_jk(jk.exchange_beta, expected.exchange_beta);
      };
      check(build_shell_direct_jk(strategy, cached, alpha, secondary));
      check(build_shell_direct_jk(strategy, fallback, alpha, secondary));
      const PreparedFockPlan plan(system, nullptr, strategy, -1, 0, 0, 0, {}, std::nullopt,
                                  CpuShellEriPreparation{cache_bytes});
      require(plan.one_electron().eri.empty(), "shell Fock retained a dense ERI tensor");
      check(plan.build(alpha, {secondary.begin(), secondary.end()}));
    }
  }
}

void check_packed_fock(const System& system, const generativeqc::integrals::IntegralData& dense,
                       const generativeqc::integrals::PackedSphericalEri& packed) {
  using namespace generativeqc::scf;
  const auto basis = dense.nbf;
  std::vector<double> alpha(basis * basis), beta(basis * basis);
  for (std::size_t item = 0; item < alpha.size(); ++item) {
    alpha[item] = static_cast<double>(item % 23) / 47.0 - 0.25;
    beta[item] = static_cast<double>(item % 17) / 67.0 - 0.125;
  }
  const std::vector<double> restricted;
  for (const auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
    auto spec = make_hf_fock_spec(spin);
    const auto& secondary = spin == FockSpin::Restricted ? restricted : beta;
    const auto derivative_strategy = resolve_fock_build(spec, FockBackend::Cpu);
    bool refused_derivatives = false;
    try {
      (void)build_packed_spherical_jk(derivative_strategy, packed, alpha, secondary);
    } catch (const std::invalid_argument& error) {
      refused_derivatives = std::string_view(error.what()).find("value-only full-range ERIs") !=
                            std::string_view::npos;
    }
    require(refused_derivatives, "packed value-only Fock accepted a derivative strategy");
    spec.derivative_order = 0;
    const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
    const auto reference = build_exact_direct_jk(strategy, basis, dense.eri, alpha, secondary);
    const auto check = [&](const DirectJkMatrices& observed) {
      require(observed.coulomb == reference.coulomb &&
                  observed.exchange_alpha == reference.exchange_alpha &&
                  observed.exchange_beta == reference.exchange_beta,
              "packed exact J/K differs from the dense source-major contraction");
    };
    const auto close_matrix = [](const auto& observed, const auto& expected) {
      require(observed.size() == expected.size(), "packed orbit result shape changed");
      for (std::size_t index = 0; index < observed.size(); ++index)
        close(observed[index], expected[index], "packed orbit J/K summation changed");
    };
    const auto close_jk = [&](const DirectJkMatrices& observed, const DirectJkMatrices& expected) {
      close_matrix(observed.coulomb, expected.coulomb);
      close_matrix(observed.exchange_alpha, expected.exchange_alpha);
      close_matrix(observed.exchange_beta, expected.exchange_beta);
      require(observed.coulomb_exchange_work.coulomb_applications ==
                      expected.coulomb_exchange_work.coulomb_applications &&
                  observed.coulomb_exchange_work.exchange_applications ==
                      expected.coulomb_exchange_work.exchange_applications,
              "packed orbit J/K semantic work changed");
    };
    check(build_packed_spherical_jk(strategy, packed, alpha, secondary));
    for (bool coulomb : {false, true}) {
      for (bool exchange : {false, true}) {
        auto selected_spec = spec;
        selected_spec.coulomb.present = coulomb;
        selected_spec.exchange.present = exchange;
        const auto selected = resolve_fock_build(selected_spec, FockBackend::Cpu);
        close_jk(build_packed_spherical_jk(selected, packed, alpha, secondary,
                                           PackedEriContraction::Streamed),
                 build_exact_direct_jk(selected, basis, dense.eri, alpha, secondary));
      }
    }
    for (auto contraction : {PackedEriContraction::Ordered, PackedEriContraction::Streamed}) {
      const PreparedFockPlan prepared(
          system, nullptr, strategy, -1, 0, 0, 0, {},
          CpuPackedEriPreparation{packed.capacity_bytes(), contraction});
      require(prepared.one_electron().eri.empty() &&
                  prepared.cpu_observation_capacity() >= packed.values().size_bytes(),
              "prepared Fock retained dense ERI or failed to account for the packed values");
      if (contraction == PackedEriContraction::Streamed)
        close_jk(prepared.build(alpha, secondary), reference);
      else
        check(prepared.build(alpha, secondary));
    }
  }
}

void exercise_shell_direct() {
  using namespace generativeqc::scf;
  using generativeqc::integrals::CoulombShellStream;
  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    auto system = fixture(false, true, true);
    system.basis_representation = representation;
    // Suppress inter-fragment overlaps but retain long-range Coulomb coupling.
    for (std::size_t index = 0; index < system.atoms.size(); ++index)
      system.atoms[index].position[0] += 55.0 * static_cast<double>(index);
    const auto dense = build_integrals(system, false);
    const auto matrix = dense.nbf * dense.nbf;
    std::vector<double> alpha(matrix), beta(matrix);
    for (std::size_t item = 0; item < matrix; ++item) {
      alpha[item] = static_cast<double>(item % 23) / 47.0 - 0.25;
      beta[item] = static_cast<double>(item % 17) / 67.0 - 0.125;
    }
    CoulombShellStream uncached(system, 0.0, 0);
    CoulombShellStream cached(system, 1e-12, 512);
    const auto cold = cached.visit([](const auto&, double) {});
    const auto warm = cached.visit([](const auto&, double) {});
    require(cold.screened_quartets > 0 && cold.computed_quartets > 0 && cold.cached_quartets == 0,
            "screened direct source did not exercise cold screening");
    require(warm.screened_quartets == cold.screened_quartets && warm.cached_quartets > 0 &&
                warm.computed_quartets > 0 &&
                warm.computed_quartets + warm.cached_quartets == cold.computed_quartets,
            "bounded direct cache did not preserve screened shell work");
    const auto compare = [](auto const& actual, auto const& reference) {
      require(actual.size() == reference.size(), "shell direct J/K shape mismatch");
      for (std::size_t index = 0; index < actual.size(); ++index)
        close(actual[index], reference[index], "shell direct J/K differs from dense contraction");
    };
    for (auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
      auto spec = make_hf_fock_spec(spin);
      spec.derivative_order = 0;
      const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
      const auto secondary = spin == FockSpin::Unrestricted ? std::span<const double>(beta)
                                                            : std::span<const double>();
      const auto reference =
          build_exact_direct_jk(strategy, dense.nbf, dense.eri, alpha, secondary);
      for (const auto* source : {&uncached, &cached}) {
        const auto actual = build_shell_direct_jk(strategy, *source, alpha, secondary);
        compare(actual.coulomb, reference.coulomb);
        compare(actual.exchange_alpha, reference.exchange_alpha);
        compare(actual.exchange_beta, reference.exchange_beta);
      }
    }
  }
}

void exercise(bool four_d, bool reversed, bool with_f = false) {
  const auto system = fixture(four_d, reversed, with_f);
  auto cartesian_system = system;
  cartesian_system.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  const auto actual = build_integrals(system, false);
  const auto one_electron = build_integrals(system, false, false);
  require(one_electron.eri.empty() && one_electron.eri_derivative.empty() &&
              one_electron.overlap == actual.overlap && one_electron.hcore == actual.hcore &&
              one_electron.nuclear_repulsion == actual.nuclear_repulsion &&
              one_electron.nbf == actual.nbf && one_electron.ncoord == 0,
          "skip-ERI spherical preparation changed one-electron output or retained ERIs");
  auto cartesian = build_integrals(cartesian_system, false);
  const auto cartesian_basis = cartesian.nbf;
  const auto cartesian_packed = generativeqc::integrals::build_packed_coulomb_eri(
      cartesian_system,
      generativeqc::integrals::PackedSphericalEri::required_bytes(cartesian_basis));
  for (std::size_t first = 0; first < cartesian_basis; ++first)
    for (std::size_t second = 0; second < cartesian_basis; ++second)
      for (std::size_t third = 0; third < cartesian_basis; ++third)
        for (std::size_t fourth = 0; fourth < cartesian_basis; ++fourth)
          require(cartesian_packed.value(first, second, third, fourth) ==
                      cartesian.eri[index(first, second, third, fourth, cartesian_basis)],
                  "packed Cartesian source differs from dense orbit publication");
  // The generic transform's legacy metadata contract carries the physical
  // coordinate count even when every optional derivative array is absent.
  cartesian.ncoord = system.atoms.size() * 3;
  const auto reference = transform_integrals(cartesian, system);
  require(actual.nbf == reference.nbf && actual.eri.size() == reference.eri.size(),
          "shell-local spherical output extent changed");
  require(actual.overlap == reference.overlap && actual.hcore == reference.hcore &&
              actual.nuclear_repulsion == reference.nuclear_repulsion && actual.ncoord == 0 &&
              actual.eri_derivative.empty(),
          "shell-local projection changed one-electron or derivative output");
  const auto n = actual.nbf;
  const auto packed_bytes = generativeqc::integrals::PackedSphericalEri::required_bytes(n);
  bool refused = false;
  try {
    (void)generativeqc::integrals::build_packed_coulomb_eri(system, packed_bytes - 1);
  } catch (const std::length_error&) {
    refused = true;
  }
  require(refused, "packed spherical source did not enforce its reservation");
  const auto packed = generativeqc::integrals::build_packed_coulomb_eri(system, packed_bytes);
  require(packed.basis() == n && packed.values().size_bytes() == packed_bytes,
          "packed spherical source extent changed");
  check_packed_fock(system, actual, packed);
  double max_transform_error = 0.0;
  // This visits EVERY public element, including all equal-shell/equal-pair
  // cases and i=k,j!=l where global AO-pair and shell-pair ordering disagree.
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t l = 0; l < n; ++l) {
          const double value = actual.eri[index(i, j, k, l, n)];
          require(packed.value(i, j, k, l) == value,
                  "packed spherical source differs from dense orbit publication");
          const double expected = reference.eri[index(i, j, k, l, n)];
          close(value, expected, "shell-local versus Cartesian-transform ERI");
          max_transform_error = std::max(max_transform_error, std::abs(value - expected));
          for (const auto& permutation : std::array<std::array<std::size_t, 4>, 8>{{{i, j, k, l},
                                                                                    {j, i, k, l},
                                                                                    {i, j, l, k},
                                                                                    {j, i, l, k},
                                                                                    {k, l, i, j},
                                                                                    {l, k, i, j},
                                                                                    {k, l, j, i},
                                                                                    {l, k, j, i}}})
            require(actual.eri[index(permutation[0], permutation[1], permutation[2], permutation[3],
                                     n)] == value,
                    "shell-local ERI lost exact eightfold symmetry");
        }
      }
    }
  }

  RawSource source(system);
  double max_raw_error = 0.0;
  if (with_f) {
    // Mixed bases must retain generated low-l work and independent high-l
    // values, regardless of shell order. Probe both sides of that boundary.
    for (const auto indices :
         {std::array<std::size_t, 4>{0, 0, 0, 0}, std::array<std::size_t, 4>{1, 3, 5, 8},
          std::array<std::size_t, 4>{2, 9, 13, 15}, std::array<std::size_t, 4>{15, 14, 13, 12}}) {
      double expected{};
      source.read(RawSource::Operator::eri, indices, {1, 1, 1, 1}, &expected, 1);
      const double value = actual.eri[index(indices[0], indices[1], indices[2], indices[3], n)];
      close(value, expected, "mixed s/p/d/f versus independent RawSource ERI");
      max_raw_error = std::max(max_raw_error, std::abs(value - expected));
    }
  } else if (!four_d) {
    // Whole independent recurrence tensor with signed primitive contractions.
    std::vector<double> raw(actual.eri.size());
    source.read(RawSource::Operator::eri, {0, 0, 0, 0}, {n, n, n, n}, raw.data(), raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      close(actual.eri[i], raw[i], "shell-local versus independent RawSource ERI");
      max_raw_error = std::max(max_raw_error, std::abs(actual.eri[i] - raw[i]));
    }
  } else {
    // Independent complete blocks include all-distinct dddd, equal pairs,
    // all-equal shells, and shared first shell with differently ordered pairs.
    for (const auto& begins : std::array<std::array<std::size_t, 4>, 4>{
             {{0, 5, 10, 15}, {15, 5, 15, 5}, {10, 10, 10, 10}, {15, 10, 15, 0}}}) {
      std::vector<double> raw(5 * 5 * 5 * 5);
      source.read(RawSource::Operator::eri, begins, {5, 5, 5, 5}, raw.data(), raw.size());
      for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 5; ++j)
          for (std::size_t k = 0; k < 5; ++k)
            for (std::size_t l = 0; l < 5; ++l) {
              const double value =
                  actual.eri[index(begins[0] + i, begins[1] + j, begins[2] + k, begins[3] + l, n)];
              const double expected = raw[index(i, j, k, l, 5)];
              close(value, expected, "shell-local dddd versus independent RawSource ERI");
              max_raw_error = std::max(max_raw_error, std::abs(value - expected));
            }
    }
  }
  std::cout << "four_d=" << four_d << " reversed=" << reversed << " with_f=" << with_f
            << " nbf=" << n << " complete_tensor_values=" << actual.eri.size()
            << " max_transform_error=" << max_transform_error << " max_raw_error=" << max_raw_error
            << '\n';
}

void exercise_f_derivatives() {
  // Physical-atom derivatives, unlike a derivative of one shell-center slot,
  // preserve ERI permutations and may use the producer's symmetric projection.
  System system;
  system.atoms = {{2, {0.1, -0.2, 0.3}}, {2, {-0.4, 0.6, -0.7}}};
  system.shells = {{0, 0, {{0.8, 1.0}}}, {1, 3, {{0.55, 1.0}}}};
  system.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  system.multiplicity = 1;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "f derivative fixture normalization failed");
  auto cartesian_system = system;
  cartesian_system.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  const auto actual = build_integrals(system, true);
  const auto reference = transform_integrals(build_integrals(cartesian_system, true), system);
  require(actual.eri_derivative.size() == reference.eri_derivative.size(),
          "f derivative projection changed tensor dimensions");
  for (std::size_t entry = 0; entry < actual.eri_derivative.size(); ++entry)
    close(actual.eri_derivative[entry], reference.eri_derivative[entry],
          "symmetric versus ordered physical-atom derivative projection");
}

void exercise_asymmetric_adapter() {
  // A caller-supplied tensor is not a symmetry-qualified integral producer.
  // The ordered adapter must not overwrite distinct input orientations.
  auto system = fixture(true, false);
  system.shells.resize(1);
  auto cartesian_system = system;
  cartesian_system.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  auto cartesian = build_integrals(cartesian_system, false, false);
  cartesian.ncoord = system.atoms.size() * 3;
  cartesian.eri.resize(6 * 6 * 6 * 6);
  for (std::size_t entry = 0; entry < cartesian.eri.size(); ++entry)
    cartesian.eri[entry] = 0.5 + 0.01 * static_cast<double>(entry);
  const auto actual = transform_integrals(cartesian, system);
  const auto components = generativeqc::molecule::cartesian_components(2);
  const auto expansions = generativeqc::molecule::ao_expansions(2, GENERATIVEQC_BASIS_SPHERICAL);
  for (std::size_t first = 0; first < 5; ++first)
    for (std::size_t second = 0; second < 5; ++second)
      for (std::size_t third = 0; third < 5; ++third)
        for (std::size_t fourth = 0; fourth < 5; ++fourth) {
          double expected{};
          for (const auto& bra_first : expansions[first])
            for (const auto& bra_second : expansions[second])
              for (const auto& ket_first : expansions[third])
                for (const auto& ket_second : expansions[fourth]) {
                  const auto position = [&](const auto& term) {
                    return static_cast<std::size_t>(
                        std::find(components.begin(), components.end(), term.component) -
                        components.begin());
                  };
                  expected += bra_first.coefficient * bra_second.coefficient *
                              ket_first.coefficient * ket_second.coefficient *
                              cartesian.eri[index(position(bra_first), position(bra_second),
                                                  position(ket_first), position(ket_second), 6)];
                }
          close(actual.eri[index(first, second, third, fourth, 5)], expected,
                "ordered adapter symmetrized an arbitrary tensor");
        }
}

void exercise_distinct_f_shells() {
  // The largest shell buffer must also work when no within-block pair
  // triangle can hide a Cartesian component or a pair-ordering mistake.
  auto system = fixture(true, false);
  system.shells.clear();
  for (std::uint32_t atom = 0; atom < 4; ++atom)
    system.shells.push_back({atom, 3, {{0.35 + 0.1 * atom, 1.0}}});
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "four-f fixture normalization failed");
  // Public 28^4 storage fits this per-allocation limit; the old Cartesian
  // 40^4 intermediate does not. This is an executable capacity contract.
  const auto actual = [&] {
    struct Limit {
      std::size_t previous = allocation_limit;
      Limit() { allocation_limit = 8U << 20; }
      ~Limit() { allocation_limit = previous; }
    } limit;
    return build_integrals(system, false);
  }();
  RawSource source(system);
  std::vector<double> raw(7 * 7 * 7 * 7);
  source.read(RawSource::Operator::eri, {0, 7, 14, 21}, {7, 7, 7, 7}, raw.data(), raw.size());
  for (std::size_t first = 0; first < 7; ++first)
    for (std::size_t second = 0; second < 7; ++second)
      for (std::size_t third = 0; third < 7; ++third)
        for (std::size_t fourth = 0; fourth < 7; ++fourth)
          close(actual.eri[index(first, second + 7, third + 14, fourth + 21, actual.nbf)],
                raw[index(first, second, third, fourth, 7)],
                "shared four-f preparation differs from the scalar recurrence");
}

void exercise_shell_parallel_parity() {
  using namespace generativeqc::scf;
  using generativeqc::integrals::CoulombShellStream;
  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    auto system = fixture(false, true, true);
    system.basis_representation = representation;
    const auto dense = build_integrals(system, false);
    const auto basis = dense.nbf;
    std::vector<double> alpha(basis * basis), beta(basis * basis);
    for (std::size_t item = 0; item < alpha.size(); ++item) {
      alpha[item] = static_cast<double>((item * 7) % 29) / 53.0 - 0.27;
      beta[item] = static_cast<double>((item * 11) % 31) / 61.0 - 0.19;
    }
    const auto packed = generativeqc::integrals::build_packed_coulomb_eri(system, 64U << 20);
    for (auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
      const auto secondary =
          spin == FockSpin::Restricted ? std::span<const double>{} : std::span<const double>(beta);
      for (int mode = 0; mode < 3; ++mode) {
        auto spec = make_hf_fock_spec(spin);
        spec.derivative_order = 0;
        spec.coulomb.present = (mode != 1);
        spec.exchange.present = (mode != 0);
        const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
        const auto expected = build_exact_direct_jk(strategy, basis, dense.eri, alpha, secondary);
        const auto check_tight = [&](const DirectJkMatrices& jk, const char* label) {
          const auto check_vec = [&](std::span<const double> a, std::span<const double> b) {
            require(a.size() == b.size(), label);
            for (std::size_t i = 0; i < a.size(); ++i) {
              const double diff = std::abs(a[i] - b[i]);
              if (!std::isfinite(a[i]) || diff > 1.0e-13 * (1.0 + std::abs(b[i])))
                throw std::runtime_error(std::string(label) + ": error=" + std::to_string(diff));
            }
          };
          check_vec(jk.coulomb, expected.coulomb);
          check_vec(jk.exchange_alpha, expected.exchange_alpha);
          check_vec(jk.exchange_beta, expected.exchange_beta);
        };
        // Packed parallel streamed contraction vs exact ordered oracle.
        check_tight(build_packed_spherical_jk(strategy, packed, alpha, secondary,
                                              PackedEriContraction::Streamed),
                    "parallel packed streamed J/K parity failure");
        // Shell-direct cold + two warm passes across uncached, partial-cache, and full-cache.
        for (std::size_t cache_bytes : {std::size_t{0}, std::size_t{512}, std::size_t{1U << 20}}) {
          CoulombShellStream stream(system, 0.0, cache_bytes);
          const auto cold = build_shell_direct_jk(strategy, stream, alpha, secondary);
          const auto warm1 = build_shell_direct_jk(strategy, stream, alpha, secondary);
          const auto warm2 = build_shell_direct_jk(strategy, stream, alpha, secondary);
          check_tight(cold, "shell-direct cold parallel J/K parity failure");
          check_tight(warm1, "shell-direct warm parallel J/K parity failure");
          require(warm1.coulomb == warm2.coulomb && warm1.exchange_alpha == warm2.exchange_alpha &&
                      warm1.exchange_beta == warm2.exchange_beta,
                  "warm parallel shell-direct J/K is not deterministically repeatable");
        }
      }
    }
  }
}

}  // namespace

int main() {
  try {
    for (bool four_d : {false, true})
      for (bool reversed : {false, true}) exercise(four_d, reversed);
    for (bool reversed : {false, true}) exercise(false, reversed, true);
    exercise_shell_direct();
    exercise_f_derivatives();
    exercise_asymmetric_adapter();
    exercise_distinct_f_shells();
    exercise_shell_fock();
    exercise_shell_parallel_parity();
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
