#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/raw_source.hpp"
#include "scf/direct_task_layout.hpp"
#include "scf/mean_field.hpp"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void require_close(double actual, double expected, double tolerance, const char* message) {
  if (!std::isfinite(actual) || !std::isfinite(expected) ||
      std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(std::string(message) + ": actual=" + std::to_string(actual) +
                             " expected=" + std::to_string(expected));
  }
}

void check_oracle_comparison_contract() {
  require_close(1.0, 1.0, 0.0, "exact finite comparison failed");
  require_close(1.25, 1.0, 0.5, "finite comparison inside tolerance failed");
  require_close(1.5, 1.0, 0.5, "finite comparison at tolerance failed");
  const auto rejects = [](double actual, double expected) {
    bool rejected = false;
    try {
      require_close(actual, expected, 0.5, "invalid comparison");
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected, "oracle comparison accepted an invalid value");
  };
  rejects(2.0, 1.0);
  for (const double nonfinite :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()}) {
    rejects(nonfinite, 1.0);
    rejects(1.0, nonfinite);
    rejects(nonfinite, nonfinite);
  }
}

std::size_t matrix_index(std::size_t row, std::size_t column, std::size_t n) {
  return row * n + column;
}

std::size_t eri_index(std::size_t i, std::size_t j, std::size_t k, std::size_t l, std::size_t n) {
  return ((i * n + j) * n + k) * n + l;
}

std::pair<std::vector<double>, std::vector<double>> raw_one_electron(
    const generativeqc::core::System& system) {
  generativeqc::posthf::RawSource source(system);
  const std::size_t n = source.nbf();
  std::vector<double> overlap(n * n), hcore(n * n);
  source.read(generativeqc::posthf::RawSource::Operator::overlap, {0, 0, 0, 0}, {n, n, 1, 1},
              overlap.data(), overlap.size());
  source.read(generativeqc::posthf::RawSource::Operator::hcore, {0, 0, 0, 0}, {n, n, 1, 1},
              hcore.data(), hcore.size());
  return {std::move(overlap), std::move(hcore)};
}

generativeqc::core::System hydrogen_sp_dimer() {
  generativeqc::core::System system;
  system.atoms = {{1, {0.0, 0.0, -0.7}}, {1, {0.0, 0.0, 0.7}}};
  system.shells = {
      {0, 0, {{1.2, 1.0}}},
      {0, 1, {{0.7, 1.0}}},
      {1, 0, {{1.2, 1.0}}},
      {1, 1, {{0.7, 1.0}}},
  };
  system.multiplicity = 1;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "s/p system normalization failed");
  return system;
}

generativeqc::core::System helium_hydrogen_sdf() {
  generativeqc::core::System system;
  system.atoms = {{2, {0.0, 0.0, -0.7}}, {1, {0.0, 0.0, 0.7}}};
  system.shells = {
      {0, 0, {{1.5, 1.0}}},
      {0, 2, {{0.8, 1.0}}},
      {0, 3, {{0.6, 1.0}}},
      {1, 0, {{1.2, 1.0}}},
  };
  system.charge = 1;
  system.multiplicity = 1;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "s/d/f system normalization failed");
  return system;
}

/** Reproduce the shell/pair cardinality of the issue-52 32-water case. */
generativeqc::core::System bounded_streaming_topology() {
  generativeqc::core::System system;
  system.atoms = {{2, {0.0, 0.0, 0.0}}};
  system.shells.reserve(384);
  for (std::size_t shell = 0; shell < 384; ++shell) {
    system.shells.push_back({0, 0, {{1.0 + 1.0e-4 * static_cast<double>(shell), 1.0}}});
  }
  system.multiplicity = 1;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "large streaming topology normalization failed");
  return system;
}

generativeqc::scf::detail::DirectQuartetTaskLayout direct_task_layout(
    const generativeqc::core::System& system) {
  std::vector<std::int64_t> shell_ao_offsets{0};
  std::vector<std::uint8_t> shell_angular;
  for (const generativeqc::core::Shell& shell : system.shells) {
    shell_angular.push_back(static_cast<std::uint8_t>(shell.angular_momentum));
    shell_ao_offsets.push_back(
        shell_ao_offsets.back() +
        static_cast<std::int64_t>(generativeqc::molecule::cartesian_count(shell.angular_momentum)));
  }
  std::vector<std::int32_t> shell_pair_first;
  std::vector<std::int32_t> shell_pair_second;
  for (std::size_t first = 0; first < system.shells.size(); ++first) {
    for (std::size_t second = 0; second <= first; ++second) {
      shell_pair_first.push_back(static_cast<std::int32_t>(first));
      shell_pair_second.push_back(static_cast<std::int32_t>(second));
    }
  }
  const std::vector<std::int64_t> system_shell_pair_offsets{
      0, static_cast<std::int64_t>(shell_pair_first.size())};
  generativeqc::scf::detail::DirectQuartetTaskLayout layout;
  require(generativeqc::scf::detail::make_direct_quartet_task_layout(
              shell_ao_offsets, shell_angular, system_shell_pair_offsets, shell_pair_first,
              shell_pair_second,
              generativeqc::scf::detail::kDirectQuartetMixedFockMinimumAngularOrder, layout),
          "direct-J/K task layout rejected a valid shell topology");
  return layout;
}

}  // namespace

int main() {
  try {
    check_oracle_comparison_contract();
    {
      // The i-i primitive pair has p=2. The other nucleus puts t=28.5
      // between the Boys switches for the value (12) and derivative (13).
      generativeqc::core::System system;
      system.basis_representation = generativeqc::core::kSphericalBasis;
      system.atoms = {{6, {0.0, 0.0, 0.0}}, {6, {std::sqrt(28.5 / 2.0), 0.0, 0.0}}};
      system.shells = {{0, 6, {{1.0, 1.0}}}, {1, 0, {{1.0, 1.0}}}};
      std::string detail;
      require(generativeqc::molecule::validate_and_normalize(system, detail, 6) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "i/s system normalization failed");
      const auto e = generativeqc::integrals::build_integrals(system, false, false);
      const auto ef = generativeqc::integrals::build_integrals(system, true, false);
      require(e.nbf == 14 && ef.nbf == 14 && e.hcore.size() == 196 &&
                  ef.hcore_derivative.size() == 6 * 196 && e.hcore == ef.hcore,
              "requesting derivatives changed the Hcore values near a Boys switch");
    }
    // The generated value-only ERI route must agree with the independent
    // dynamic recurrence for every entry, including normalized contractions,
    // asymmetric geometry, spherical projection, and the derivative fallback.
    for (const auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
      generativeqc::core::System system;
      system.atoms = {{2, {0.1, -0.3, 0.2}}, {2, {-0.7, 0.8, 0.5}}, {2, {0.9, 0.2, -0.6}}};
      system.shells = {{0, 0, {{0.9, 0.7}, {0.25, 0.3}}},
                       {1, 1, {{0.65, 0.8}, {0.18, -0.15}}},
                       {2, 2, {{0.4, 1.0}}}};
      system.basis_representation = representation;
      system.multiplicity = 1;
      std::string detail;
      require(generativeqc::molecule::validate_and_normalize(system, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "generated ERI contraction fixture normalization failed");
      const auto values = generativeqc::integrals::build_integrals(system, false);
      const auto derivatives = generativeqc::integrals::build_integrals(system, true);
      const auto one_electron = generativeqc::integrals::build_integrals(system, false, false);
      generativeqc::posthf::RawSource source(system);
      const auto n = source.nbf();
      std::vector<double> reference(n * n * n * n);
      source.read(generativeqc::posthf::RawSource::Operator::eri, {0, 0, 0, 0}, {n, n, n, n},
                  reference.data(), reference.size());
      require(values.eri.size() == reference.size() && values.eri_derivative.empty(),
              "generated value ERI layout changed");
      require(values.ncoord == 0 && values.overlap_derivative.empty() &&
                  values.hcore_derivative.empty() && values.nuclear_repulsion_derivative.empty(),
              "value-only integral output retained derivative storage");
      require(one_electron.nbf == values.nbf && one_electron.ncoord == 0 &&
                  one_electron.eri.empty() && one_electron.eri_derivative.empty() &&
                  one_electron.overlap == values.overlap && one_electron.hcore == values.hcore &&
                  one_electron.nuclear_repulsion == values.nuclear_repulsion,
              "omitting ERIs changed value-only one-electron output");
      require(derivatives.eri_derivative.size() == system.atoms.size() * 3 * reference.size(),
              "ERI derivative fallback layout changed");
      for (std::size_t i = 0; i < reference.size(); ++i) {
        require(std::isfinite(values.eri[i]), "generated ERI value is nonfinite");
        require_close(values.eri[i], reference[i], 3.0e-12,
                      "generated contracted ERI differs from independent RawSource");
        require_close(values.eri[i], derivatives.eri[i], 3.0e-12,
                      "generated ERI differs from derivative fallback value");
      }
    }
    // Four distinct d shells exercise the complete 6^4 bounded component
    // buffer and shell-pair ordering that differs from global AO-pair ordering.
    // Reversed shell storage must describe the same permuted physical tensor.
    for (const bool reversed : {false, true}) {
      generativeqc::core::System system;
      system.atoms = {{2, {0.1, -0.3, 0.2}},
                      {2, {-0.7, 0.8, 0.5}},
                      {2, {0.9, 0.2, -0.6}},
                      {2, {-0.4, -0.6, 0.7}}};
      for (std::size_t slot = 0; slot < 4; ++slot) {
        const auto atom = static_cast<std::uint32_t>(reversed ? 3 - slot : slot);
        system.shells.push_back({atom, 2, {{0.35 + 0.1 * static_cast<double>(atom), 1.0}}});
      }
      system.multiplicity = 1;
      std::string detail;
      require(generativeqc::molecule::validate_and_normalize(system, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "dddd geometry reuse fixture normalization failed");
      const auto values = generativeqc::integrals::build_integrals(system, false);
      generativeqc::posthf::RawSource source(system);
      std::vector<double> reference(6 * 6 * 6 * 6);
      source.read(generativeqc::posthf::RawSource::Operator::eri, {0, 6, 12, 18}, {6, 6, 6, 6},
                  reference.data(), reference.size());
      for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
          for (std::size_t k = 0; k < 6; ++k) {
            for (std::size_t l = 0; l < 6; ++l) {
              const auto expected = reference[eri_index(i, j, k, l, 6)];
              const auto actual = values.eri[eri_index(i, j + 6, k + 12, l + 18, values.nbf)];
              require(std::isfinite(actual), "shared dddd geometry returned a nonfinite value");
              require_close(actual, expected, 3.0e-12,
                            "shared dddd geometry differs from independent RawSource");
              require_close(values.eri[eri_index(l + 18, k + 12, j + 6, i, values.nbf)], actual,
                            0.0, "shared dddd geometry lost eightfold tensor symmetry");
            }
          }
        }
      }
    }
    for (const auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
      generativeqc::core::System higher;
      higher.atoms = {{2, {0.1, -0.2, 0.3}}};
      higher.shells = {{0, 0, {{0.8, 1.0}}}, {0, 3, {{0.55, 1.0}}}};
      higher.basis_representation = representation;
      higher.multiplicity = 1;
      std::string detail;
      require(generativeqc::molecule::validate_and_normalize(higher, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "f-shell fallback fixture normalization failed");
      const auto values = generativeqc::integrals::build_integrals(higher, false);
      require(values.ncoord == 0 && values.eri_derivative.empty(),
              "f-shell value fallback retained derivative storage");
      generativeqc::posthf::RawSource source(higher);
      for (const auto indices :
           {std::array<std::size_t, 4>{0, 1, 0, 1}, std::array<std::size_t, 4>{1, 1, 1, 1},
            std::array<std::size_t, 4>{2, 5, 4, 7}}) {
        double reference{};
        source.read(generativeqc::posthf::RawSource::Operator::eri, indices, {1, 1, 1, 1},
                    &reference, 1);
        const double actual =
            values.eri[eri_index(indices[0], indices[1], indices[2], indices[3], values.nbf)];
        require(std::isfinite(actual), "f-shell ERI fallback returned a nonfinite value");
        require_close(actual, reference, 3.0e-12, "f-shell ERI fallback differs from RawSource");
      }
    }
    // For a normalized exp(-r^2) s Gaussian on He, T=3/2 and
    // V=-4*sqrt(2/pi). The generated attraction already includes the minus sign.
    {
      generativeqc::core::System helium;
      helium.atoms = {{2, {0.0, 0.0, 0.0}}};
      helium.shells = {{0, 0, {{1.0, 1.0}}}};
      helium.multiplicity = 1;
      std::string detail;
      require(generativeqc::molecule::validate_and_normalize(helium, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "analytic He s fixture normalization failed");
      const auto one = generativeqc::integrals::build_integrals(helium, true, false);
      const double expected = 1.5 - 4.0 * std::sqrt(2.0 / std::acos(-1.0));
      require(std::isfinite(one.hcore[0]) && one.hcore[0] < 0.0,
              "positive nuclear charge must give attractive generated V");
      require_close(one.hcore[0], expected, 2.0e-13, "analytic He hcore sign/value mismatch");
      for (double derivative : one.hcore_derivative)
        require(std::isfinite(derivative) && std::abs(derivative) < 2.0e-13,
                "coincident basis/nuclear center derivatives must cancel");
    }
    require(
        generativeqc::scf::detail::kDirectFixedTopologyTileLimit == 536870911ULL &&
            !generativeqc::scf::detail::direct_topology_requires_bounded_streaming(536870911ULL) &&
            generativeqc::scf::detail::direct_topology_requires_bounded_streaming(536870912ULL),
        "bounded direct-topology crossover is inconsistent");
    require(generativeqc::scf::detail::bounded_direct_queue_refill_count(0) == 0 &&
                generativeqc::scf::detail::bounded_direct_queue_refill_count(256) == 1 &&
                generativeqc::scf::detail::bounded_direct_queue_refill_count(257) == 2 &&
                generativeqc::scf::detail::bounded_direct_queue_refill_count(2732120160ULL) ==
                    10672345ULL,
            "bounded direct queue does not resume after capacity refills");
    {
      const std::vector<std::int64_t> shell_ao_offsets{0, 1};
      const std::vector<std::int64_t> system_pair_offsets{0, 1};
      const std::vector<std::int32_t> shell_pair{0};
      generativeqc::scf::detail::DirectQuartetTaskLayout invalid_layout;
      require(!generativeqc::scf::detail::make_direct_quartet_task_layout(
                  shell_ao_offsets, {4}, system_pair_offsets, shell_pair, shell_pair,
                  generativeqc::scf::detail::kDirectQuartetMixedFockMinimumAngularOrder,
                  invalid_layout),
              "direct-J/K task layout accepted angular momentum above f");
      require(!generativeqc::scf::detail::make_direct_quartet_task_layout(
                  shell_ao_offsets, {}, system_pair_offsets, shell_pair, shell_pair,
                  generativeqc::scf::detail::kDirectQuartetMixedFockMinimumAngularOrder,
                  invalid_layout),
              "direct-J/K task layout accepted missing shell angular data");
    }
    const generativeqc::core::System system = hydrogen_sp_dimer();
    require(generativeqc::molecule::ao_count(system) == 8,
            "s/p shell expansion produced the wrong AO count");
    const generativeqc::scf::CudaRhfBasisLayoutStats layout =
        generativeqc::scf::inspect_rhf_cuda_basis_layout({system});
    require(layout.shell_count == 4 && layout.shell_pair_count == 10 &&
                layout.shell_quartet_count == 55 && layout.ao_count == 8,
            "CUDA basis layout lost the shell-to-AO topology");
    require(layout.unique_primitive_count == 4, "CUDA basis layout duplicated shell primitives");
    require(layout.expanded_primitive_references == 8,
            "expanded primitive diagnostic has the wrong Cartesian count");
    require(layout.device_basis_bytes == 796, "CUDA basis topology payload changed unexpectedly");
    require(!layout.bounded_direct_streaming && layout.direct_descriptor_capacity == 0,
            "small CUDA basis unexpectedly selected bounded streaming");
    const generativeqc::scf::CudaRhfBasisLayoutStats streaming_layout =
        generativeqc::scf::inspect_rhf_cuda_basis_layout({bounded_streaming_topology()});
    require(streaming_layout.shell_count == 384 && streaming_layout.shell_pair_count == 73920 &&
                streaming_layout.shell_quartet_count == 2732120160ULL &&
                streaming_layout.bounded_direct_streaming &&
                streaming_layout.direct_descriptor_capacity ==
                    generativeqc::scf::detail::kBoundedDirectQueueCapacity,
            "issue-52 topology did not select the bounded descriptor queue");
    const generativeqc::scf::CudaRhfBasisLayoutStats sdf_layout =
        generativeqc::scf::inspect_rhf_cuda_basis_layout({helium_hydrogen_sdf()});
    require(sdf_layout.shell_count == 4 && sdf_layout.shell_pair_count == 10 &&
                sdf_layout.shell_quartet_count == 55 && sdf_layout.ao_count == 18,
            "s/d/f CUDA shell-to-AO topology is inconsistent");
    require(
        sdf_layout.unique_primitive_count == 4 && sdf_layout.expanded_primitive_references == 18,
        "s/d/f primitive storage was expanded per Cartesian component");
    require(sdf_layout.device_basis_bytes == 1326,
            "s/d/f CUDA basis topology payload changed unexpectedly");
    const generativeqc::scf::detail::DirectQuartetTaskLayout sdf_tasks =
        direct_task_layout(helium_hydrogen_sdf());
    require(sdf_tasks.shell_quartet_count == 55 && sdf_tasks.exact_tile_count == 100 &&
                sdf_tasks.maximum_tiles_per_shell_quartet == 15 &&
                sdf_tasks.uniform_tile_count == 825,
            "Cartesian s/d/f direct-J/K tile compaction is inconsistent");
    require(
        sdf_tasks.angular_order_tile_counts ==
                std::array<std::size_t, 13>{6, 0, 6, 6, 6, 7, 8, 6, 11, 11, 13, 13, 7} &&
            sdf_tasks.angular_order_tile_offsets ==
                std::array<std::size_t, 14>{0, 6, 6, 12, 18, 24, 31, 39, 45, 56, 67, 80, 93, 100},
        "Cartesian direct-J/K angular buckets are inconsistent");
    std::array<std::size_t, 13> sdf_shell_class_orders{};
    for (std::size_t shell_class = 0;
         shell_class < generativeqc::scf::detail::kDirectQuartetShellClassCount; ++shell_class) {
      const std::size_t order =
          generativeqc::scf::detail::direct_quartet_shell_class_angular_order(shell_class);
      require(order < sdf_shell_class_orders.size(),
              "direct-J/K shell class decoded an invalid angular order");
      sdf_shell_class_orders[order] += sdf_tasks.shell_class_tile_counts[shell_class];
    }
    require(
        sdf_tasks.shell_class_tile_offsets.back() == sdf_tasks.exact_tile_count &&
            sdf_shell_class_orders == sdf_tasks.angular_order_tile_counts &&
            sdf_tasks.shell_class_tile_counts[generativeqc::scf::detail::direct_quartet_shell_class(
                0, 0, 0, 0)] == 6 &&
            sdf_tasks.shell_class_tile_counts[generativeqc::scf::detail::direct_quartet_shell_class(
                3, 3, 3, 3)] == 7,
        "Cartesian exact shell-class partitions are inconsistent");
    {
      generativeqc::core::System g;
      g.atoms = {{2, {0.0, 0.0, -0.7}}, {1, {0.0, 0.0, 0.7}}};
      g.shells = {{{0, 4, {{0.6, 1.0}}}, {1, 0, {{1.2, 1.0}}}}};
      g.charge = 1;
      g.multiplicity = 1;
      std::string detail;
      require(
          generativeqc::molecule::validate_and_normalize(g, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "g fallback system normalization failed");
      const auto production = generativeqc::integrals::build_integrals(g, false, false);
      const auto [oracle_overlap, oracle_hcore] = raw_one_electron(g);
      require(production.overlap.size() == oracle_overlap.size(),
              "g fallback dimensions disagree with the independent oracle");
      for (std::size_t element = 0; element < oracle_overlap.size(); ++element) {
        require_close(production.overlap[element], oracle_overlap[element], 3.0e-12,
                      "classified g overlap fallback differs from RawSource");
        require_close(production.hcore[element], oracle_hcore[element], 3.0e-11,
                      "classified g hcore fallback differs from RawSource");
      }
    }
    {
      const generativeqc::core::System sdf = helium_hydrogen_sdf();
      const generativeqc::integrals::IntegralData production =
          generativeqc::integrals::build_integrals(sdf, true, false);
      const auto values = generativeqc::integrals::build_integrals(sdf, false, false);
      require(values.hcore == production.hcore, "s/d/f Hcore depends on the derivative flag");
      const auto [oracle_overlap, oracle_hcore] = raw_one_electron(sdf);
      require(production.overlap.size() == oracle_overlap.size() &&
                  production.hcore.size() == oracle_hcore.size(),
              "generated S/T/V production dimensions disagree with the independent oracle");
      for (std::size_t element = 0; element < oracle_overlap.size(); ++element) {
        require_close(production.overlap[element], oracle_overlap[element], 2.0e-12,
                      "generated overlap differs from independent RawSource");
        require_close(production.hcore[element], oracle_hcore[element], 4.0e-12,
                      "generated S/T/V hcore differs from independent RawSource");
      }

      constexpr double step = 1.0e-5;
      const std::size_t matrix_size = production.nbf * production.nbf;
      for (std::size_t coordinate = 0; coordinate < production.ncoord; ++coordinate) {
        auto plus = sdf;
        auto minus = sdf;
        plus.atoms[coordinate / 3].position[coordinate % 3] += step;
        minus.atoms[coordinate / 3].position[coordinate % 3] -= step;
        const auto [plus_overlap, plus_hcore] = raw_one_electron(plus);
        const auto [minus_overlap, minus_hcore] = raw_one_electron(minus);
        for (std::size_t element = 0; element < matrix_size; ++element) {
          const double overlap_fd = (plus_overlap[element] - minus_overlap[element]) / (2.0 * step);
          const double hcore_fd = (plus_hcore[element] - minus_hcore[element]) / (2.0 * step);
          require_close(production.overlap_derivative[coordinate * matrix_size + element],
                        overlap_fd, 2.0e-8,
                        "generated overlap derivative differs from independent finite difference");
          require_close(
              production.hcore_derivative[coordinate * matrix_size + element], hcore_fd, 2.0e-7,
              "generated S/T/V hcore derivative differs from independent finite difference");
        }
      }
    }
    generativeqc::core::System spherical_sdf = helium_hydrogen_sdf();
    spherical_sdf.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
    const generativeqc::scf::CudaRhfBasisLayoutStats spherical_layout =
        generativeqc::scf::inspect_rhf_cuda_basis_layout({spherical_sdf});
    require(spherical_layout.shell_count == 4 && spherical_layout.shell_pair_count == 10 &&
                spherical_layout.shell_quartet_count == 55 && spherical_layout.ao_count == 14,
            "spherical s/d/f CUDA shell-to-AO topology is inconsistent");
    require(spherical_layout.unique_primitive_count == 4 &&
                spherical_layout.expanded_primitive_references == 18 &&
                spherical_layout.device_basis_bytes == 1174,
            "spherical CUDA basis metadata is not compact and shell-owned");
    const generativeqc::scf::detail::DirectQuartetTaskLayout spherical_tasks =
        direct_task_layout(spherical_sdf);
    require(spherical_tasks.shell_quartet_count == 55 && spherical_tasks.exact_tile_count == 100 &&
                spherical_tasks.maximum_tiles_per_shell_quartet == 15 &&
                spherical_tasks.uniform_tile_count == 825,
            "spherical Cartesian-source tile compaction is inconsistent");
    require(
        spherical_tasks.angular_order_tile_counts ==
                std::array<std::size_t, 13>{6, 0, 6, 6, 6, 7, 8, 6, 11, 11, 13, 13, 7} &&
            spherical_tasks.angular_order_tile_offsets ==
                std::array<std::size_t, 14>{0, 6, 6, 12, 18, 24, 31, 39, 45, 56, 67, 80, 93, 100},
        "spherical Cartesian-source angular buckets are inconsistent");
    std::array<std::size_t, 13> spherical_shell_class_orders{};
    for (std::size_t shell_class = 0;
         shell_class < generativeqc::scf::detail::kDirectQuartetShellClassCount; ++shell_class) {
      spherical_shell_class_orders
          [generativeqc::scf::detail::direct_quartet_shell_class_angular_order(shell_class)] +=
          spherical_tasks.shell_class_tile_counts[shell_class];
    }
    require(spherical_tasks.shell_class_tile_offsets.back() == spherical_tasks.exact_tile_count &&
                spherical_shell_class_orders == spherical_tasks.angular_order_tile_counts,
            "spherical exact shell-class partitions are inconsistent");
    const generativeqc::integrals::IntegralData integrals =
        generativeqc::integrals::build_integrals(system);
    require(integrals.nbf == 8, "integral engine reported the wrong AO count");

    // Values were generated independently with PySCF 2.11/libcint using
    // cart=True and the raw basis {s: (1.2,1), p: (0.7,1)} on each hydrogen.
    require_close(std::accumulate(integrals.overlap.begin(), integrals.overlap.end(), 0.0),
                  10.256697920226276, 2.0e-12, "Cartesian overlap checksum differs from libcint");
    require_close(std::accumulate(integrals.hcore.begin(), integrals.hcore.end(), 0.0),
                  -2.580918402607146, 3.0e-12,
                  "Cartesian core-Hamiltonian checksum differs from libcint");
    require_close(std::accumulate(integrals.eri.begin(), integrals.eri.end(), 0.0),
                  83.63765625818158, 2.0e-11, "Cartesian ERI checksum differs from libcint");

    const std::size_t n = integrals.nbf;
    require_close(integrals.overlap[matrix_index(0, 7, n)], -0.5894285335123269, 2.0e-13,
                  "s-p overlap ordering/sign differs from libcint");
    require_close(integrals.hcore[matrix_index(3, 7, n)], -0.24217477539847332, 3.0e-13,
                  "p-p core Hamiltonian differs from libcint");
    require_close(integrals.eri[eri_index(0, 1, 0, 1, n)], 0.12127971271176609, 3.0e-13,
                  "mixed s/p ERI differs from libcint");
    require_close(integrals.eri[eri_index(0, 7, 4, 3, n)], -0.3003230202786651, 3.0e-13,
                  "four-center s/p ERI ordering/sign differs from libcint");

    std::cout << "validated 8-AO Cartesian s/p integrals against PySCF/libcint\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
