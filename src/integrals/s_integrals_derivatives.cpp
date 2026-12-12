#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "generated_cpu_coulomb_derivative.hpp"
#include "generated_stationary_cpu_derivative_dispatch.hpp"
#include "integrals/ecp.hpp"
#include "integrals/generated_scalar_ad.hpp"
#include "integrals/host_factorized_primitives.hpp"
#include "integrals/s_integrals.hpp"
#include "integrals/s_integrals_internal.hpp"
#include "molecule/basis.hpp"
#ifdef __EMSCRIPTEN__
#include "runtime/web_threads.hpp"
#endif

namespace generativeqc::integrals {
using namespace detail;

bool has_packaged_cpu_eri_shell_derivatives() noexcept {
  return generated_stationary_dispatch::available;
}

namespace {
bool packaged_cpu_eri_shell_supported(unsigned angular_momentum) noexcept {
  if (angular_momentum == 3) return generated_full_range_derivative_available;
  const auto expected = molecule::cartesian_count(angular_momentum);
  const auto available = static_cast<std::size_t>(std::count_if(
      std::begin(generated_stationary_dispatch::components),
      std::end(generated_stationary_dispatch::components), [&](const auto& component) {
        return component[0] + component[1] + component[2] == angular_momentum;
      }));
  return expected != 0 && available == expected;
}
}  // namespace

bool supports_packaged_cpu_eri_shell_derivatives(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices) noexcept {
  return has_packaged_cpu_eri_shell_derivatives() &&
         std::all_of(shell_indices.begin(), shell_indices.end(), [&](std::size_t index) {
           return index < system.shells.size() &&
                  packaged_cpu_eri_shell_supported(system.shells[index].angular_momentum);
         });
}

namespace {
using PackagedEriBinding = std::array<int, 9>;

#if GENERATIVEQC_LINKED_HOST_ERI_FIRST
constexpr std::uint64_t packaged_f_passes = 1;
#else
constexpr std::uint64_t packaged_f_passes = 3;
#endif

const PackagedEriBinding* packaged_eri_binding(
    const std::array<molecule::CartesianComponent, 4>& components) {
  if (!generated_stationary_dispatch::available) return nullptr;
  std::size_t component_index = 0;
  for (const auto& component : components) {
    const auto label = std::find(std::begin(generated_stationary_dispatch::components),
                                 std::end(generated_stationary_dispatch::components), component);
    if (label == std::end(generated_stationary_dispatch::components)) return nullptr;
    component_index = generated_stationary_dispatch::component_count * component_index +
                      (label - std::begin(generated_stationary_dispatch::components));
  }
  return &generated_stationary_dispatch::bindings[generated_stationary_dispatch::eri_offset +
                                                  component_index];
}

/** One native owner restores the generated canonical shell and axis slots.
 * The record's final field is an explicit kernel weight, not AO normalization. */
bool evaluate_packaged_eri_derivative(const PackagedEriBinding& binding,
                                      const std::array<double, 17>& record,
                                      std::array<double, 12>& derivative) {
  std::array<double, 17> canonical{};
  canonical[16] = record[16];
  for (std::size_t slot = 0; slot < 4; ++slot) {
    const auto original_slot = static_cast<std::size_t>(binding[2 + slot]);
    canonical[slot] = record[original_slot];
    for (std::size_t axis = 0; axis < 3; ++axis)
      canonical[4 + 3 * slot + axis] = record[4 + 3 * original_slot + binding[6 + axis]];
  }
  std::array<double, 12> values{};
  if (generated_stationary_dispatch::evaluators[binding[0]](binding[1], canonical.data(), 1,
                                                            values.data()) != 0)
    return false;
  for (std::size_t slot = 0; slot < 4; ++slot)
    for (std::size_t axis = 0; axis < 3; ++axis)
      derivative[3 * binding[2 + slot] + binding[6 + axis]] = values[3 * slot + axis];
  return true;
}

/** Restore compiler-canonicalized slots before channel weighting. A unit
 * external weight evaluates the primitive once for every independent J/K
 * channel; coefficients and public-AO normalization stay in the shared loop. */
std::array<double, 12> packaged_f_eri_derivative(
    const std::array<const core::Primitive*, 4>& primitives,
    const std::array<const molecule::CartesianExpansionTerm*, 4>& terms,
    const std::array<Vec3, 4>& centers) {
#if GENERATIVEQC_LINKED_HOST_ERI_FIRST
  // The complete host Hessian core already links this compiler-owned leaf.
  // It provides all Cartesian slots in one pass, excluding external weights.
  std::array<unsigned, 4> angular{};
  std::array<double, 16> record{};
  unsigned component = 0;
  for (std::size_t slot = 0; slot < terms.size(); ++slot) {
    const auto& powers = terms[slot]->component;
    const auto degree = powers[0] + powers[1] + powers[2];
    angular[slot] = degree;
    // CCA orders descending x, then ascending z for a fixed x.
    const auto transverse = degree - powers[0];
    const auto local = transverse * (transverse + 1) / 2 + powers[2];
    component = component * static_cast<unsigned>(molecule::cartesian_count(degree)) + local;
    record[slot] = primitives[slot]->exponent;
    for (std::size_t axis = 0; axis < 3; ++axis)
      record[4 + 3 * slot + axis] = centers[slot][axis].value;
  }
  std::array<double, 13> first{};
  if (!full_range_primitive_first_cpu(angular.data(), component, record.data(), first.data()))
    throw std::runtime_error("factorized full-range f-shell ERI derivative failed");
  std::array<double, 12> values{};
  std::copy_n(first.begin() + 1, values.size(), values.begin());
  return values;
#else
  std::array<double, 4> exponents{};
  std::array<double, 12> positions{}, values{};
  std::array<unsigned, 12> powers{};
  for (std::size_t slot = 0; slot < terms.size(); ++slot) {
    exponents[slot] = primitives[slot]->exponent;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      positions[3 * slot + axis] = centers[slot][axis].value;
      powers[3 * slot + axis] = terms[slot]->component[axis];
    }
  }
  if (generativeqc_full_range_primitive_derivative_cpu(exponents.data(), positions.data(),
                                                       powers.data(), values.data()) != 0)
    throw std::runtime_error("generated full-range f-shell ERI derivative failed");
  return values;
#endif
}

/** Contract s/p/d primitive records in bounded pages. Resolve the shell/axis
 * permutation once per Cartesian component tuple, not once per primitive.
 * Radial coefficients are shared by all J/K channels; their separate AO
 * cotangents are applied by the caller after the primitive contraction. */
std::array<double, 12> packaged_spd_eri_derivative(
    const std::array<const core::Shell*, 4>& shells,
    const std::array<const molecule::CartesianExpansionTerm*, 4>& terms,
    const std::array<Vec3, 4>& centers, std::uint64_t& evaluations) {
  std::array<molecule::CartesianComponent, 4> components{};
  for (std::size_t slot = 0; slot < 4; ++slot) components[slot] = terms[slot]->component;
  const auto* binding = packaged_eri_binding(components);
  if (!binding) throw std::invalid_argument("packaged CPU ERI component is unsupported");
  std::array<double, 17> canonical{};
  for (std::size_t slot = 0; slot < 4; ++slot) {
    const auto original = static_cast<std::size_t>((*binding)[2 + slot]);
    for (std::size_t axis = 0; axis < 3; ++axis)
      canonical[4 + 3 * slot + axis] = centers[original][(*binding)[6 + axis]].value;
  }
  constexpr std::size_t record_width = 17, page_records = 16;
  std::array<double, record_width * page_records> page;
  std::array<double, 12> derivative{};
  std::size_t count = 0;
  const auto flush = [&] {
    std::array<double, 12> values{};
    if (generated_stationary_dispatch::evaluators[(*binding)[0]]((*binding)[1], page.data(), count,
                                                                 values.data()) != 0)
      throw std::runtime_error("packaged CPU ERI derivative failed");
    if (count > std::numeric_limits<std::uint64_t>::max() - evaluations)
      throw std::overflow_error("weighted ERI primitive count overflow");
    evaluations += count;
    count = 0;
    for (std::size_t slot = 0; slot < 4; ++slot)
      for (std::size_t axis = 0; axis < 3; ++axis)
        derivative[3 * (*binding)[2 + slot] + (*binding)[6 + axis]] += values[3 * slot + axis];
  };
  for (const auto& first : shells[0]->primitives)
    for (const auto& second : shells[1]->primitives)
      for (const auto& third : shells[2]->primitives)
        for (const auto& fourth : shells[3]->primitives) {
          const std::array exponents{first.exponent, second.exponent, third.exponent,
                                     fourth.exponent};
          for (std::size_t slot = 0; slot < 4; ++slot)
            canonical[slot] = exponents[(*binding)[2 + slot]];
          canonical[16] =
              first.coefficient * second.coefficient * third.coefficient * fourth.coefficient;
          std::copy(canonical.begin(), canonical.end(), page.begin() + record_width * count);
          if (++count == page_records) flush();
        }
  if (count) flush();
  return derivative;
}

/** Packaged leaves expose only tangents; their former Jet primal is zero.
 * Retain the generated scalar-AD multiply/add, including its zero tangent
 * term and nonfinite primal check, without allocating per primitive/channel.
 * Channel storage is already sized by the caller; publication remains final. */
void accumulate_packaged_eri_derivative(Jet& sum, double weight,
                                        const std::array<double, 12>& derivative) {
  const generated_scalar_ad::Multiply scale(weight, 0.0);
  const generated_scalar_ad::Add add(sum.value, scale.value);
  sum.value = add.value;
  for (std::size_t coordinate = 0; coordinate < derivative.size(); ++coordinate)
    sum.derivative[coordinate] =
        add.tangent(sum.derivative[coordinate], scale.tangent(0.0, derivative[coordinate]));
}
}  // namespace

PackagedEriGradientStatus packaged_eri_primitive_gradient(const unsigned* angular,
                                                          unsigned component, const double* record,
                                                          double* output) {
  if (!angular || !record || !output) return PackagedEriGradientStatus::EvaluationFailed;
  if (!generated_stationary_dispatch::available ||
      std::any_of(angular, angular + 4, [](unsigned order) { return order > 2; }))
    return PackagedEriGradientStatus::Unavailable;
  // This is the public CCA component order, not compiler-canonical shell order.
  constexpr unsigned powers[3][6][3] = {
      {{0, 0, 0}},
      {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
      {{2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}}};
  std::array<molecule::CartesianComponent, 4> components{};
  unsigned remaining = component;
  for (int slot = 3; slot >= 0; --slot) {
    const auto count = (angular[slot] + 1) * (angular[slot] + 2) / 2;
    std::copy_n(powers[angular[slot]][remaining % count], 3, components[slot].begin());
    remaining /= count;
  }
  if (remaining) return PackagedEriGradientStatus::EvaluationFailed;
  const auto* binding = packaged_eri_binding(components);
  if (!binding) return PackagedEriGradientStatus::Unavailable;
  std::array<double, 17> unscaled{};
  unscaled[16] = 1.0;
  for (std::size_t slot = 0; slot < 4; ++slot) {
    unscaled[slot] = record[slot];
    for (std::size_t axis = 0; axis < 3; ++axis)
      // Keep small separations accurate near a large common origin. All four
      // independent partials still survive until the physical-owner projection.
      unscaled[4 + 3 * slot + axis] = record[4 + 3 * slot + axis] - record[13 + axis];
  }
  std::array<double, 12> gradient{};
  if (!evaluate_packaged_eri_derivative(*binding, unscaled, gradient))
    return PackagedEriGradientStatus::EvaluationFailed;
  std::copy(gradient.begin(), gradient.end(), output);
  return PackagedEriGradientStatus::Success;
}

std::vector<std::array<double, 12>> contract_weighted_eri_shell_derivatives(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices,
    std::span<const std::span<const double>> weights, std::uint64_t* primitive_evaluations,
    WeightedEriDerivativeExecution execution) {
  if (weights.empty()) throw std::invalid_argument("weighted ERI shell channels are empty");
  const bool packaged = execution == WeightedEriDerivativeExecution::PackagedCpu;
  if (packaged && !has_packaged_cpu_eri_shell_derivatives())
    throw std::invalid_argument("packaged CPU ERI derivatives were disabled at build time");
  std::array<const core::Shell*, 4> shells{};
  std::array<std::vector<molecule::AoExpansion>, 4> expansions{};
  std::size_t expected = 1;
  for (std::size_t slot = 0; slot < shells.size(); ++slot) {
    if (shell_indices[slot] >= system.shells.size())
      throw std::invalid_argument("weighted ERI shell index is out of range");
    shells[slot] = &system.shells[shell_indices[slot]];
    if (packaged && !packaged_cpu_eri_shell_supported(shells[slot]->angular_momentum))
      throw std::invalid_argument(
          "packaged CPU ERI derivatives require supported shell components");
    expansions[slot] =
        molecule::ao_expansions(shells[slot]->angular_momentum, system.basis_representation);
    expected = checked_product(expected, expansions[slot].size());
  }
  for (const auto channel : weights)
    if (channel.size() != expected ||
        !std::all_of(channel.begin(), channel.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("weighted ERI shell weights are inconsistent or nonfinite");

  constexpr std::size_t coordinates = 12;
  std::array<Vec3, 4> centers{};
  for (std::size_t slot = 0; slot < centers.size(); ++slot) {
    const auto atom = shells[slot]->atom_index;
    if (atom >= system.atoms.size())
      throw std::invalid_argument("weighted ERI shell atom is out of range");
    for (std::size_t axis = 0; axis < 3; ++axis)
      centers[slot][axis] =
          Jet::variable(system.atoms[atom].position[axis], coordinates, 3 * slot + axis);
  }

  std::vector<Jet> contracted(weights.size(), Jet(0.0, coordinates));
  std::uint64_t evaluations = 0;
  std::size_t cursor = 0;
  for (const auto& ao_i : expansions[0])
    for (const auto& ao_j : expansions[1])
      for (const auto& ao_k : expansions[2])
        for (const auto& ao_l : expansions[3]) {
          const auto weight_index = cursor++;
          if (std::all_of(weights.begin(), weights.end(),
                          [&](auto channel) { return channel[weight_index] == 0.0; }))
            continue;
          for (const auto& ei : ao_i)
            for (const auto& ej : ao_j)
              for (const auto& ek : ao_k)
                for (const auto& el : ao_l) {
                  const std::array<const molecule::CartesianExpansionTerm*, 4> terms{&ei, &ej, &ek,
                                                                                     &el};
                  const bool packaged_f =
                      packaged && std::any_of(terms.begin(), terms.end(), [](const auto* term) {
                        return term->component[0] + term->component[1] + term->component[2] == 3;
                      });
                  const auto component_weight = [&](std::size_t channel) {
                    double weight = weights[channel][weight_index];
                    for (const auto* term : terms)
                      weight *= term->coefficient *
                                molecule::cartesian_component_normalization(term->component);
                    return weight;
                  };
                  if (packaged && !packaged_f) {
                    const auto derivative =
                        packaged_spd_eri_derivative(shells, terms, centers, evaluations);
                    for (std::size_t channel = 0; channel < weights.size(); ++channel)
                      if (weights[channel][weight_index] != 0.0)
                        accumulate_packaged_eri_derivative(contracted[channel],
                                                           component_weight(channel), derivative);
                    continue;
                  }
                  const std::uint64_t recurrence_passes = packaged_f ? packaged_f_passes : 1;
                  for (const auto& pi : shells[0]->primitives)
                    for (const auto& pj : shells[1]->primitives)
                      for (const auto& pk : shells[2]->primitives)
                        for (const auto& pl : shells[3]->primitives) {
                          if (evaluations >
                              std::numeric_limits<std::uint64_t>::max() - recurrence_passes)
                            throw std::overflow_error("weighted ERI primitive count overflow");
                          evaluations += recurrence_passes;
                          Jet derivative;
                          std::array<double, coordinates> packaged_derivative{};
                          if (packaged)
                            packaged_derivative =
                                packaged_f_eri_derivative({&pi, &pj, &pk, &pl}, terms, centers);
                          else
                            derivative = primitive_eri_cartesian(
                                pi.exponent, centers[0], ei.component, pj.exponent, centers[1],
                                ej.component, pk.exponent, centers[2], ek.component, pl.exponent,
                                centers[3], el.component);
                          for (std::size_t channel = 0; channel < weights.size(); ++channel) {
                            if (weights[channel][weight_index] == 0.0) continue;
                            const double primitive_weight = component_weight(channel) *
                                                            pi.coefficient * pj.coefficient *
                                                            pk.coefficient * pl.coefficient;
                            if (packaged)
                              accumulate_packaged_eri_derivative(
                                  contracted[channel], primitive_weight, packaged_derivative);
                            else
                              contracted[channel] =
                                  contracted[channel] + primitive_weight * derivative;
                          }
                        }
                }
        }
  std::vector<std::array<double, coordinates>> result(weights.size());
  for (std::size_t channel = 0; channel < weights.size(); ++channel) {
    if (!std::isfinite(contracted[channel].value) ||
        !std::all_of(contracted[channel].derivative.begin(), contracted[channel].derivative.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::runtime_error("weighted ERI shell derivative is nonfinite");
    std::copy(contracted[channel].derivative.begin(), contracted[channel].derivative.end(),
              result[channel].begin());
  }
  if (primitive_evaluations) *primitive_evaluations = evaluations;
  return result;
}

std::vector<double> contract_weighted_one_electron_derivative(
    const core::System& system, std::span<const double> overlap_weights,
    std::span<const double> hcore_weights, bool include_nuclear_repulsion,
    bool include_ecp_residual) {
  const auto n = molecule::ao_count(system);
  const auto matrix_size = checked_product(n, n);
  if (overlap_weights.size() != matrix_size || hcore_weights.size() != matrix_size ||
      !std::all_of(overlap_weights.begin(), overlap_weights.end(),
                   [](double value) { return std::isfinite(value); }) ||
      !std::all_of(hcore_weights.begin(), hcore_weights.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("streamed one-electron weights are inconsistent or nonfinite");

  const auto ncoord = checked_product(system.atoms.size(), std::size_t{3});
  std::vector<Vec3> atoms(system.atoms.size());
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
    for (std::size_t axis = 0; axis < 3; ++axis)
      atoms[atom][axis] = Jet::variable(system.atoms[atom].position[axis], ncoord, 3 * atom + axis);

  std::vector<std::size_t> offsets(system.shells.size() + 1, 0);
  std::vector<std::vector<molecule::AoExpansion>> expansions(system.shells.size());
  for (std::size_t shell = 0; shell < system.shells.size(); ++shell) {
    if (system.shells[shell].atom_index >= system.atoms.size())
      throw std::invalid_argument("streamed one-electron shell atom is out of range");
    expansions[shell] =
        molecule::ao_expansions(system.shells[shell].angular_momentum, system.basis_representation);
    offsets[shell + 1] = checked_sum(offsets[shell], expansions[shell].size());
  }
  if (offsets.back() != n)
    throw std::runtime_error("streamed one-electron shell offsets disagree with the system");

  Jet contracted(0.0, ncoord);
  const auto accumulate_shell_row = [&](std::size_t si, Jet& target) {
    const auto& shell_i = system.shells[si];
    const auto& center_i = atoms[shell_i.atom_index];
    for (std::size_t sj = 0; sj < system.shells.size(); ++sj) {
      const auto& shell_j = system.shells[sj];
      const auto& center_j = atoms[shell_j.atom_index];
      for (std::size_t i = 0; i < expansions[si].size(); ++i)
        for (std::size_t j = 0; j < expansions[sj].size(); ++j) {
          const auto index = (offsets[si] + i) * n + offsets[sj] + j;
          const double overlap_weight = overlap_weights[index];
          const double hcore_weight = hcore_weights[index];
          if (overlap_weight == 0.0 && hcore_weight == 0.0) continue;
          for (const auto& ei : expansions[si][i])
            for (const auto& ej : expansions[sj][j]) {
              const double component_weight =
                  ei.coefficient * molecule::cartesian_component_normalization(ei.component) *
                  ej.coefficient * molecule::cartesian_component_normalization(ej.component);
              for (const auto& pi : shell_i.primitives)
                for (const auto& pj : shell_j.primitives) {
                  const double primitive_weight =
                      component_weight * pi.coefficient * pj.coefficient;
                  const ProductionST st = production_overlap_kinetic_cartesian(
                      pi.exponent, center_i, ei.component, shell_i.atom_index, pj.exponent,
                      center_j, ej.component, shell_j.atom_index);
                  if (overlap_weight != 0.0)
                    target = target + overlap_weight * primitive_weight * st.overlap;
                  if (hcore_weight != 0.0)
                    target = target + hcore_weight * primitive_weight *
                                          (st.kinetic + production_nuclear_attraction_cartesian(
                                                            pi.exponent, center_i, ei.component,
                                                            shell_i.atom_index, pj.exponent,
                                                            center_j, ej.component,
                                                            shell_j.atom_index, atoms, system));
                }
            }
        }
    }
  };
  bool serial_required = true;
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const unsigned web_nthreads = runtime::web_threads::worker_count(system.shells.size());
  if (web_nthreads > 1U) {
    std::vector<Jet> partials(web_nthreads, Jet(0.0, ncoord));
    runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      for (std::size_t si = tid; si < system.shells.size(); si += active) {
        accumulate_shell_row(si, local);
      }
    });
    for (const auto& local : partials) contracted = contracted + local;
    const bool threaded_finite =
        std::isfinite(contracted.value) &&
        std::all_of(contracted.derivative.begin(), contracted.derivative.end(),
                    [](double value) { return std::isfinite(value); });
    if (threaded_finite) {
      serial_required = false;
    } else {
      // Different grouping across workers can overflow cancelling large weights;
      // retry in deterministic serial row order before failing.
      contracted = Jet(0.0, ncoord);
    }
  }
#endif
  if (serial_required) {
    for (std::size_t si = 0; si < system.shells.size(); ++si) {
      accumulate_shell_row(si, contracted);
    }
  }
  if (include_nuclear_repulsion)
    for (std::size_t a = 0; a < system.atoms.size(); ++a)
      for (std::size_t b = 0; b < a; ++b)
        contracted = contracted + static_cast<double>(system.atoms[a].ionic_charge() *
                                                      system.atoms[b].ionic_charge()) /
                                      sqrt(distance_squared(atoms[a], atoms[b]));
  // The Coulomb attraction above already uses ionic charges. Add only the
  // residual local/nonlocal operator from the same checked ECP provider as SCF.
  // Pure overlap/Pulay calls have no ECP cotangent and need no quadrature.
  if (include_ecp_residual && !system.ecp_terms.empty() &&
      std::any_of(hcore_weights.begin(), hcore_weights.end(), [](double x) { return x != 0; })) {
    const auto gradient = checked_ecp_gradient(system, hcore_weights);
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
      contracted.derivative[coordinate] += gradient[coordinate];
  }
  if (!std::isfinite(contracted.value) ||
      !std::all_of(contracted.derivative.begin(), contracted.derivative.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("streamed one-electron derivative is nonfinite");
  return contracted.derivative;
}

}  // namespace generativeqc::integrals
