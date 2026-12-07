#include "integrals/ecp_gaussian.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "core/work_budget.hpp"
#include "generated_ecp_ao.cuh"
#include "generated_ecp_gaussian.hpp"
#include "integrals/ecp_curvature_cpu.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/resource_usage.hpp"

namespace generativeqc::integrals {
namespace {
using Powers = generated::EcpGaussianPowers;
constexpr unsigned pair_capacity = 100, jet_capacity = 43;

struct Sum {
  double value{}, correction{};
  void add(double term) {
    const double adjusted = term - correction;
    const double next = value + adjusted;
    correction = (next - value) - adjusted;
    value = next;
  }
};

struct Group {
  unsigned center{};
  double exponent{};
  std::array<Sum, 4> coefficients;
};

struct Component {
  Powers powers{};
  unsigned index{};
  double coefficient{};
};

struct Shell {
  const core::Shell* source{};
  std::size_t ao_begin{};
  std::vector<std::vector<Component>> expansions;
};

unsigned components(unsigned angular) { return (angular + 1) * (angular + 2) / 2; }

unsigned component_index(const Powers& powers, unsigned offset) {
  const unsigned angular = powers[offset] + powers[offset + 1] + powers[offset + 2];
  unsigned index = 0;
  for (int first = static_cast<int>(angular); first >= 0; --first)
    for (int second = static_cast<int>(angular) - first; second >= 0; --second, ++index)
      if (powers[offset] == static_cast<unsigned>(first) &&
          powers[offset + 1] == static_cast<unsigned>(second))
        return index;
  throw std::invalid_argument("invalid Gaussian ECP Cartesian component");
}

std::vector<Powers> cartesian_pairs(unsigned first, unsigned second) {
  std::vector<Powers> result;
  result.reserve(runtime::size_mul(components(first), components(second)));
  for (int first_x = static_cast<int>(first); first_x >= 0; --first_x)
    for (int first_y = static_cast<int>(first) - first_x; first_y >= 0; --first_y)
      for (int second_x = static_cast<int>(second); second_x >= 0; --second_x)
        for (int second_y = static_cast<int>(second) - second_x; second_y >= 0; --second_y)
          result.push_back({static_cast<unsigned>(first_x), static_cast<unsigned>(first_y),
                            first - first_x - first_y, static_cast<unsigned>(second_x),
                            static_cast<unsigned>(second_y), second - second_x - second_y});
  return result;
}

std::vector<Group> groups_for(const core::System& system) {
  std::vector<Group> groups;
  groups.reserve(system.ecp_terms.size());
  for (const auto& term : system.ecp_terms) {
    auto found = std::find_if(groups.begin(), groups.end(), [&](const Group& group) {
      return group.center == term.atom_index && group.exponent == term.exponent;
    });
    if (found == groups.end()) {
      groups.push_back({term.atom_index, term.exponent, {}});
      found = groups.end() - 1;
    }
    found->coefficients[term.channel + 1].add(term.coefficient);
  }
  return groups;
}

std::vector<Shell> shells_for(const core::System& system) {
  std::vector<Shell> shells;
  std::size_t offset = 0;
  for (const auto& source : system.shells) {
    Shell shell{&source, offset, {}};
    for (const auto& expansion :
         molecule::ao_expansions(source.angular_momentum, system.basis_representation)) {
      std::vector<Component> terms;
      for (const auto& term : expansion) {
        Powers powers{term.component[0], term.component[1], term.component[2], 0, 0, 0};
        terms.push_back({powers, component_index(powers, 0),
                         generated::ecp_component_coefficient(powers[0], powers[1], powers[2],
                                                              term.coefficient)});
      }
      shell.expansions.push_back(std::move(terms));
    }
    offset = runtime::size_add(offset, shell.expansions.size());
    shells.push_back(std::move(shell));
  }
  return shells;
}

enum class Retention {
  MatrixJets,
  WeightedFirst,
  WeightedFirstComponents,
  WeightedSecond,
  Direction,
  WeightedMixed,
  Column
};

std::size_t output_elements(const core::System& system, unsigned order, Retention retention) {
  if (retention == Retention::WeightedMixed) return 8;
  const auto coordinates = runtime::size_mul(3, system.atoms.size());
  if (retention == Retention::WeightedFirst) return coordinates;
  if (retention == Retention::WeightedFirstComponents) return runtime::size_mul(2, coordinates);
  if (retention == Retention::Column)
    return runtime::size_mul(2, runtime::size_add(2, runtime::size_mul(2, coordinates)));
  if (retention == Retention::WeightedSecond)
    return runtime::size_mul(
        2, runtime::size_add(
               1, runtime::size_add(coordinates, runtime::size_mul(coordinates, coordinates))));
  const auto count = molecule::ao_count(system);
  return runtime::size_mul(
      2, runtime::size_mul(
             runtime::size_mul(count, count),
             order && retention != Retention::Direction ? runtime::size_add(1, coordinates) : 1));
}

std::size_t workspace_capacity(const core::System& system, unsigned order, Retention retention) {
  auto bytes = runtime::size_mul(3 * sizeof(double), output_elements(system, order, retention));
  bytes = runtime::size_add(
      bytes, runtime::size_mul(sizeof(double), generated::ecp_gaussian_scratch_doubles));
  bytes = runtime::size_add(bytes, 144 * (sizeof(std::vector<double>) + 225 * sizeof(double)));
  bytes = runtime::size_add(bytes, 2 * jet_capacity * pair_capacity * sizeof(Sum));
  bytes = runtime::size_add(bytes, pair_capacity * sizeof(Powers));
  bytes = runtime::size_add(bytes, runtime::size_mul(2 * sizeof(Group), system.ecp_terms.size()));
  bytes = runtime::size_add(bytes, runtime::size_mul(4096, system.shells.size()));
  return bytes;
}

EcpGaussianWork preflight(const core::System& system, unsigned order, Retention retention,
                          std::vector<Group>& groups, EcpGaussianLimits limits) {
  EcpGaussianWork work;
  work.workspace_bound_bytes = workspace_capacity(system, order, retention);
  if (work.workspace_bound_bytes > limits.workspace_bytes)
    throw std::length_error("Gaussian ECP endpoint exceeds workspace_bytes");
  groups = groups_for(system);
  std::size_t channels = 0;
  for (const auto& group : groups)
    for (const auto& coefficient : group.coefficients)
      if (coefficient.value != 0) channels = runtime::size_add(channels, 1);
  const unsigned shifts = order == 2 ? 13 : order == 1 ? 5 : 1;
  for (std::size_t first = 0; first < system.shells.size(); ++first)
    for (std::size_t second = 0; second <= first; ++second) {
      const auto primitives = runtime::size_mul(system.shells[first].primitives.size(),
                                                system.shells[second].primitives.size());
      work.kernel_block_bound =
          runtime::size_add(work.kernel_block_bound,
                            runtime::size_mul(runtime::size_mul(primitives, channels), shifts));
    }
  if (work.kernel_block_bound > limits.kernel_blocks)
    throw core::WorkLimitError("Gaussian ECP endpoint exceeds kernel_blocks");
  return work;
}

struct PrimitiveBlocks {
  double alpha, beta, zeta;
  const double* centers;
  double radial[11]{};
  bool scaled{};
  EcpGaussianWork& work;
  std::vector<double>& scratch;
  std::array<std::vector<double>, 144> cache;

  PrimitiveBlocks(double first, double second, double exponent, const double* relative,
                  unsigned maximum_order, bool needs_radial, EcpGaussianWork& observed,
                  std::vector<double>& workspace)
      : alpha(first),
        beta(second),
        zeta(exponent),
        centers(relative),
        work(observed),
        scratch(workspace) {
    if (!std::isfinite(alpha + beta + zeta))
      throw std::invalid_argument("Gaussian ECP exponent sum is not finite");
    if (needs_radial) {
      scaled = generated::ecp_gaussian_frontier(alpha, beta, zeta, centers, maximum_order, radial);
      ++work.radial_frontiers;
    }
    ++work.primitive_groups;
  }

  double value(const Powers& powers, int channel) {
    const unsigned first = powers[0] + powers[1] + powers[2];
    const unsigned second = powers[3] + powers[4] + powers[5];
    if (first > 5 || second > 5 || first + second > 8)
      throw std::logic_error("Gaussian ECP derivative requested an unavailable shifted shell");
    auto& values = cache[36 * (channel + 1) + 6 * first + second];
    if (values.empty()) {
      const bool swap = first < second;
      double relative[6];
      std::copy_n(centers + (swap ? 3 : 0), 3, relative);
      std::copy_n(centers + (swap ? 0 : 3), 3, relative + 3);
      const auto kernel = generated::ecp_gaussian_kernel(
          std::max(first, second), std::min(first, second), channel, scaled && channel != -1);
      if (!kernel) throw std::logic_error("missing generated Gaussian ECP block");
      values.resize(components(first) * components(second));
      kernel(swap ? beta : alpha, swap ? alpha : beta, zeta, relative, radial, scratch.data(),
             values.data());
      if (!std::all_of(values.begin(), values.end(),
                       [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("nonfinite generated Gaussian ECP integral");
      ++work.kernel_blocks;
      work.cartesian_values += values.size();
      std::size_t bytes = sizeof(cache);
      for (const auto& buffer : cache)
        bytes = runtime::size_add(bytes, runtime::size_mul(sizeof(double), buffer.capacity()));
      runtime::sample_cpu_capacity(bytes);
    }
    const unsigned row = component_index(powers, 0), column = component_index(powers, 3);
    return values[first < second ? column * components(first) + row
                                 : row * components(second) + column];
  }
};

using Block = std::array<Sum, jet_capacity * pair_capacity>;
using Jet = std::array<double, jet_capacity>;

std::array<Jet, 2> transform_pair(const Shell& first, const Shell& second, unsigned row,
                                  unsigned column, unsigned channels,
                                  const std::array<Block, 2>& blocks) {
  std::array<Jet, 2> result{};
  const auto pair_size =
      components(first.source->angular_momentum) * components(second.source->angular_momentum);
  for (unsigned part = 0; part < 2; ++part)
    for (unsigned channel = 0; channel < channels; ++channel) {
      Sum sum;
      for (const auto& left : first.expansions[row])
        for (const auto& right : second.expansions[column]) {
          const auto pair = left.index * components(second.source->angular_momentum) + right.index;
          sum.add(left.coefficient * right.coefficient *
                  blocks[part][channel * pair_size + pair].value);
        }
      if (!std::isfinite(sum.value))
        throw std::runtime_error("nonfinite contracted Gaussian ECP jet");
      result[part][channel] = sum.value;
    }
  return result;
}

template <class Consumer>
void evaluate(const core::System& system, unsigned order, const std::vector<Group>& groups,
              EcpGaussianWork& work, Consumer&& consume,
              const std::function<void()>& validate_current = {}) {
  const auto shells = shells_for(system);
  std::vector<double> scratch(generated::ecp_gaussian_scratch_doubles);
  const unsigned channels = order == 2 ? 43 : order == 1 ? 7 : 1;
  auto metadata_bytes = runtime::vector_capacities(shells, scratch, groups);
  for (const auto& shell : shells) {
    metadata_bytes =
        runtime::size_add(metadata_bytes, runtime::vector_capacities(shell.expansions));
    for (const auto& expansion : shell.expansions)
      metadata_bytes = runtime::size_add(metadata_bytes, runtime::vector_capacities(expansion));
  }
  runtime::CpuRetainedCapacity metadata(metadata_bytes);
  runtime::sample_cpu_capacity(0);
  for (std::size_t first = 0; first < shells.size(); ++first)
    for (std::size_t second = 0; second <= first; ++second) {
      const auto& left = shells[first];
      const auto& right = shells[second];
      const auto powers =
          cartesian_pairs(left.source->angular_momentum, right.source->angular_momentum);
      runtime::CpuRetainedCapacity pair_storage(runtime::vector_capacities(powers));
      ++work.shell_pairs;
      // A common center/exponent group shares its radial frontier across channels.
      // Reduce primitives before AO pullback; the consumer immediately scatters
      // raw first derivatives or contracts second derivatives with final weights.
      for (const auto& group : groups) {
        if (validate_current) validate_current();
        std::array<Block, 2> blocks{};
        runtime::CpuRetainedCapacity block_storage(sizeof(blocks));
        double centers[6];
        for (unsigned axis = 0; axis < 3; ++axis) {
          centers[axis] = system.atoms[left.source->atom_index].position[axis] -
                          system.atoms[group.center].position[axis];
          centers[3 + axis] = system.atoms[right.source->atom_index].position[axis] -
                              system.atoms[group.center].position[axis];
          if (!std::isfinite(centers[axis]) || !std::isfinite(centers[3 + axis]))
            throw std::invalid_argument("nonfinite Gaussian ECP relative center");
        }
        const bool radial = std::any_of(group.coefficients.begin() + 1, group.coefficients.end(),
                                        [](const Sum& sum) { return sum.value != 0; });
        for (const auto& first_primitive : left.source->primitives)
          for (const auto& second_primitive : right.source->primitives) {
            PrimitiveBlocks primitive(
                first_primitive.exponent, second_primitive.exponent, group.exponent, centers,
                left.source->angular_momentum + right.source->angular_momentum + order + 2, radial,
                work, scratch);
            for (unsigned channel = 0; channel < 4; ++channel) {
              if (group.coefficients[channel].value == 0) continue;
              const double weight = first_primitive.coefficient * second_primitive.coefficient *
                                    group.coefficients[channel].value;
              auto& destination = blocks[channel ? 1 : 0];
              for (std::size_t pair = 0; pair < powers.size(); ++pair) {
                const auto jet = generated::ecp_gaussian_component_jet(
                    powers[pair], order, first_primitive.exponent, second_primitive.exponent,
                    [&](const Powers& item) {
                      return primitive.value(item, static_cast<int>(channel) - 1);
                    });
                for (unsigned derivative = 0; derivative < channels; ++derivative)
                  destination[derivative * powers.size() + pair].add(weight * jet[derivative]);
              }
            }
          }
        for (unsigned row = 0; row < left.expansions.size(); ++row)
          for (unsigned column = 0; column < right.expansions.size(); ++column) {
            if (right.ao_begin + column > left.ao_begin + row) continue;
            consume(left, right, group.center, left.ao_begin + row, right.ao_begin + column,
                    transform_pair(left, right, row, column, channels, blocks));
          }
      }
    }
  if (work.kernel_blocks > work.kernel_block_bound)
    throw std::logic_error("Gaussian ECP exceeded its preflight work bound");
}

std::vector<double> publish(const std::vector<Sum>& values) {
  std::vector<double> result;
  result.reserve(values.size());
  for (const auto& sum : values) {
    if (!std::isfinite(sum.value))
      throw std::runtime_error("nonfinite Gaussian ECP endpoint output");
    result.push_back(sum.value);
  }
  return result;
}

template <class Scatter>
void scatter_axis(const Shell& first, const Shell& second, unsigned center, unsigned axis,
                  Scatter&& scatter) {
  const auto atom = axis < 3 ? first.source->atom_index : second.source->atom_index;
  scatter(3 * atom + axis % 3, 1.0);
  scatter(3 * center + axis % 3, -1.0);
}
}  // namespace

bool gaussian_ecp_supported(const core::System& system) {
  if (system.atoms.empty() || system.shells.empty() || system.ecp_terms.empty()) return false;
  if (system.basis_representation != core::kCartesianBasis &&
      system.basis_representation != core::kSphericalBasis)
    return false;
  for (const auto& atom : system.atoms)
    for (double coordinate : atom.position)
      if (!std::isfinite(coordinate)) return false;
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > 3 || shell.atom_index >= system.atoms.size() ||
        shell.primitives.empty())
      return false;
    for (const auto& primitive : shell.primitives)
      if (!(primitive.exponent > 0) || !std::isfinite(primitive.exponent) ||
          !std::isfinite(primitive.coefficient))
        return false;
  }
  for (const auto& term : system.ecp_terms)
    if (term.atom_index >= system.atoms.size() || !system.atoms[term.atom_index].ecp_core ||
        term.power != 2 || term.channel < -1 || term.channel > 2 || !(term.exponent > 0) ||
        !std::isfinite(term.exponent) || !std::isfinite(term.coefficient))
      return false;
  return true;
}

std::size_t gaussian_ecp_workspace_capacity(const core::System& system, bool derivatives) {
  return workspace_capacity(system, derivatives ? 1 : 0, Retention::MatrixJets);
}

std::size_t gaussian_ecp_gradient_workspace_capacity(const core::System& system) {
  return workspace_capacity(system, 1, Retention::WeightedFirst);
}

static std::vector<double> contract_gaussian_ecp_gradient(const core::System& system,
                                                          std::span<const double> weights,
                                                          EcpGaussianLimits limits,
                                                          bool split_components) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  const auto count = molecule::ao_count(system);
  if (weights.size() != runtime::size_mul(count, count) ||
      !std::all_of(weights.begin(), weights.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("Gaussian ECP weights require a finite ordered AO matrix");
  std::vector<Group> groups;
  const auto retention =
      split_components ? Retention::WeightedFirstComponents : Retention::WeightedFirst;
  auto work = preflight(system, 1, retention, groups, limits);
  const auto coordinates = runtime::size_mul(3, system.atoms.size());
  std::vector<Sum> gradient(output_elements(system, 1, retention));
  runtime::CpuRetainedCapacity retained(runtime::vector_bytes(gradient));
  evaluate(system, 1, groups, work,
           [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
               std::size_t column, const std::array<Jet, 2>& jets) {
             // The pair jet represents both matrix orientations off the diagonal.
             const double weight = weights[row * count + column] +
                                   (row == column ? 0 : weights[column * count + row]);
             for (unsigned axis = 0; axis < 6; ++axis) {
               const double local = jets[0][1 + axis], nonlocal = jets[1][1 + axis];
               scatter_axis(first, second, center, axis, [&](std::size_t coordinate, double sign) {
                 if (split_components) {
                   gradient[coordinate].add(sign * (weight * local));
                   gradient[coordinates + coordinate].add(sign * (weight * nonlocal));
                 } else {
                   gradient[coordinate].add(sign * (weight * (local + nonlocal)));
                 }
               });
             }
           });
  auto result = publish(gradient);
  runtime::sample_cpu_capacity(runtime::vector_bytes(result));
  return result;
}

std::vector<double> gaussian_ecp_gradient(const core::System& system,
                                          std::span<const double> weights,
                                          EcpGaussianLimits limits) {
  return contract_gaussian_ecp_gradient(system, weights, limits, false);
}

std::vector<double> gaussian_ecp_gradient_components(const core::System& system,
                                                     std::span<const double> weights) {
  return contract_gaussian_ecp_gradient(system, weights, {}, true);
}

std::size_t gaussian_ecp_gradient_components_capacity(const core::System& system) {
  return workspace_capacity(system, 1, Retention::WeightedFirstComponents);
}

EcpData gaussian_ecp_integrals(const core::System& system, bool derivatives,
                               EcpGaussianWork* observed, EcpGaussianLimits limits) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  std::vector<Group> groups;
  auto work = preflight(system, derivatives ? 1 : 0, Retention::MatrixJets, groups, limits);
  const auto count = molecule::ao_count(system), size = runtime::size_mul(count, count);
  const auto coordinates = derivatives ? runtime::size_mul(3, system.atoms.size()) : 0;
  std::array<std::vector<Sum>, 2> values{std::vector<Sum>(size), std::vector<Sum>(size)};
  const auto derivative_size = runtime::size_mul(coordinates, size);
  std::array<std::vector<Sum>, 2> gradients{std::vector<Sum>(derivative_size),
                                            std::vector<Sum>(derivative_size)};
  runtime::CpuRetainedCapacity retained(
      runtime::vector_capacities(values[0], values[1], gradients[0], gradients[1]));
  evaluate(
      system, derivatives ? 1 : 0, groups, work,
      [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
          std::size_t column, const std::array<Jet, 2>& jets) {
        for (unsigned transpose = 0; transpose < (row == column ? 1U : 2U); ++transpose) {
          const auto item = transpose ? column * count + row : row * count + column;
          for (unsigned part = 0; part < 2; ++part) {
            values[part][item].add(jets[part][0]);
            if (derivatives)
              for (unsigned axis = 0; axis < 6; ++axis)
                scatter_axis(first, second, center, axis, [&](std::size_t coordinate, double sign) {
                  gradients[part][coordinate * size + item].add(sign * jets[part][1 + axis]);
                });
          }
        }
      });
  EcpData result{count,
                 coordinates,
                 publish(values[0]),
                 publish(values[1]),
                 publish(gradients[0]),
                 publish(gradients[1])};
  runtime::sample_cpu_capacity(runtime::vector_capacities(
      result.local, result.nonlocal, result.local_derivative, result.nonlocal_derivative));
  if (observed) *observed = work;
  return result;
}

void add_gaussian_ecp_integrals(const core::System& system, bool derivatives, EcpData& target,
                                EcpGaussianWork* observed, EcpGaussianLimits limits) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  const auto count = molecule::ao_count(system), size = runtime::size_mul(count, count);
  const auto coordinates = derivatives ? runtime::size_mul(3, system.atoms.size()) : 0;
  const auto derivative_size = runtime::size_mul(coordinates, size);
  if (target.nbf != count || target.ncoord != coordinates || target.local.size() != size ||
      target.nonlocal.size() != size || target.local_derivative.size() != derivative_size ||
      target.nonlocal_derivative.size() != derivative_size)
    throw std::invalid_argument("Gaussian ECP accumulation target layout mismatch");
  std::vector<Group> groups;
  auto work = preflight(system, derivatives ? 1 : 0, Retention::MatrixJets, groups, limits);
  // Keep only Kahan compensation scalars alongside `target` so matrix storage stays
  // at 2 EcpData equivalents (matching checked_ecp_cpu_grid_derivative_capacity)
  // rather than retaining Sum buffers + a second EcpData simultaneously.
  std::array<std::vector<double>, 2> value_corr{std::vector<double>(size, 0.0),
                                                std::vector<double>(size, 0.0)};
  std::array<std::vector<double>, 2> grad_corr{std::vector<double>(derivative_size, 0.0),
                                               std::vector<double>(derivative_size, 0.0)};
  runtime::CpuRetainedCapacity retained(
      runtime::vector_capacities(value_corr[0], value_corr[1], grad_corr[0], grad_corr[1]));
  const auto kahan_add = [](double& value, double& correction, double term) {
    const double adjusted = term - correction;
    const double next = value + adjusted;
    correction = (next - value) - adjusted;
    value = next;
  };
  evaluate(
      system, derivatives ? 1 : 0, groups, work,
      [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
          std::size_t column, const std::array<Jet, 2>& jets) {
        for (unsigned transpose = 0; transpose < (row == column ? 1U : 2U); ++transpose) {
          const auto item = transpose ? column * count + row : row * count + column;
          for (unsigned part = 0; part < 2; ++part) {
            auto& val_dst = (part == 0) ? target.local : target.nonlocal;
            kahan_add(val_dst[item], value_corr[part][item], jets[part][0]);
            if (derivatives) {
              auto& grad_dst = (part == 0) ? target.local_derivative : target.nonlocal_derivative;
              for (unsigned axis = 0; axis < 6; ++axis)
                scatter_axis(first, second, center, axis, [&](std::size_t coordinate, double sign) {
                  const std::size_t idx = coordinate * size + item;
                  kahan_add(grad_dst[idx], grad_corr[part][idx], sign * jets[part][1 + axis]);
                });
            }
          }
        }
      });
  const auto check_finite = [](const std::vector<double>& buf) {
    for (double v : buf) {
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite Gaussian ECP endpoint output");
    }
  };
  check_finite(target.local);
  check_finite(target.nonlocal);
  check_finite(target.local_derivative);
  check_finite(target.nonlocal_derivative);
  if (observed) *observed = work;
}

EcpWeightedSecondOrder gaussian_ecp_weighted_second_order(const core::System& system,
                                                          std::span<const double> weights,
                                                          EcpGaussianLimits limits) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  const auto count = molecule::ao_count(system), size = runtime::size_mul(count, count);
  if (weights.size() != size || !std::all_of(weights.begin(), weights.end(),
                                             [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("Gaussian ECP weights require a finite ordered AO matrix");
  std::vector<Group> groups;
  auto work = preflight(system, 2, Retention::WeightedSecond, groups, limits);
  const auto coordinates = runtime::size_mul(3, system.atoms.size());
  std::array<Sum, 2> values;
  std::array<std::vector<Sum>, 2> gradients{std::vector<Sum>(coordinates),
                                            std::vector<Sum>(coordinates)};
  const auto hessian_size = runtime::size_mul(coordinates, coordinates);
  std::array<std::vector<Sum>, 2> hessians{std::vector<Sum>(hessian_size),
                                           std::vector<Sum>(hessian_size)};
  runtime::CpuRetainedCapacity retained(
      runtime::vector_capacities(gradients[0], gradients[1], hessians[0], hessians[1]));
  evaluate(
      system, 2, groups, work,
      [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
          std::size_t column, const std::array<Jet, 2>& jets) {
        const double weight =
            weights[row * count + column] + (row == column ? 0 : weights[column * count + row]);
        for (unsigned part = 0; part < 2; ++part) {
          values[part].add(weight * jets[part][0]);
          for (unsigned axis = 0; axis < 6; ++axis) {
            const double derivative = weight * jets[part][1 + axis];
            scatter_axis(first, second, center, axis, [&](std::size_t coordinate, double sign) {
              gradients[part][coordinate].add(sign * derivative);
            });
            for (unsigned other = 0; other < 6; ++other) {
              const auto slot = 7 + 6 * axis + other;
              const double entry = weight * jets[part][slot];
              scatter_axis(first, second, center, axis, [&](std::size_t left, double first_sign) {
                scatter_axis(first, second, center, other,
                             [&](std::size_t right, double second_sign) {
                               hessians[part][left * coordinates + right].add(first_sign *
                                                                              second_sign * entry);
                             });
              });
            }
          }
        }
      });
  EcpWeightedSecondOrder result;
  result.work = work;
  for (unsigned part = 0; part < 2; ++part) {
    if (!std::isfinite(values[part].value))
      throw std::runtime_error("nonfinite weighted Gaussian ECP value");
    result.parts[part] = {values[part].value, publish(gradients[part]), publish(hessians[part])};
  }
  runtime::sample_cpu_capacity(
      runtime::vector_capacities(result.parts[0].gradient, result.parts[1].gradient,
                                 result.parts[0].hessian, result.parts[1].hessian));
  return result;
}

EcpGaussianLimits gaussian_ecp_weighted_mixed_plan(const core::System& system) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  std::vector<Group> groups;
  const auto work = preflight(
      system, 2, Retention::WeightedMixed, groups,
      {std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::uint64_t>::max()});
  return {work.workspace_bound_bytes, work.kernel_block_bound};
}

EcpWeightedMixed gaussian_ecp_weighted_mixed(const core::System& system,
                                             std::span<const double> weights,
                                             std::span<const double> left,
                                             std::span<const double> right,
                                             EcpGaussianLimits limits,
                                             const std::function<void()>& validate_current) {
  if (!validate_current)
    throw std::invalid_argument("Gaussian ECP mixed source requires an owner validator");
  validate_current();
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  const auto count = molecule::ao_count(system), size = runtime::size_mul(count, count);
  const auto coordinates = runtime::size_mul(3, system.atoms.size());
  if (!weights.data() || weights.size() != size || !left.data() || !right.data() ||
      left.size() != coordinates || right.size() != coordinates)
    throw std::invalid_argument(
        "Gaussian ECP mixed source requires ordered AO weights and atom/xyz legs");
  for (const auto panel : {weights, left, right})
    if (!std::all_of(panel.begin(), panel.end(), [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("nonfinite Gaussian ECP mixed source input");
  std::vector<Group> groups;
  auto work = preflight(system, 2, Retention::WeightedMixed, groups, limits);
  std::array<std::array<Sum, 4>, 2> values{};
  runtime::CpuRetainedCapacity retained(sizeof(values));
  evaluate(
      system, 2, groups, work,
      [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
          std::size_t column, const std::array<Jet, 2>& jets) {
        const auto weight =
            weights[row * count + column] + (row == column ? 0 : weights[column * count + row]);
        for (unsigned part = 0; part < 2; ++part) {
          std::array<double, 4> projected{};
          generated::ecp_weighted_mixed(
              weight, jets[part].data(), left.data() + 3 * first.source->atom_index,
              left.data() + 3 * second.source->atom_index, left.data() + 3 * center,
              right.data() + 3 * first.source->atom_index,
              right.data() + 3 * second.source->atom_index, right.data() + 3 * center,
              projected.data());
          for (std::size_t field = 0; field < projected.size(); ++field) {
            if (!std::isfinite(projected[field]))
              throw std::domain_error("nonfinite Gaussian ECP mixed projection");
            values[part][field].add(projected[field]);
          }
        }
      },
      validate_current);
  EcpWeightedMixed result;
  result.work = work;
  runtime::sample_cpu_capacity(sizeof(result.parts));
  for (std::size_t part = 0; part < 2; ++part)
    for (std::size_t field = 0; field < 4; ++field) {
      result.parts[part][field] = values[part][field].value;
      if (!std::isfinite(result.parts[part][field]))
        throw std::domain_error("nonfinite weighted Gaussian ECP mixed result");
    }
  validate_current();
  return result;
}

EcpDirectionPlan gaussian_ecp_curvature_plan(const core::System& system) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("unsupported analytic ECP column operator");
  std::vector<Group> groups;
  const auto work = preflight(
      system, 2, Retention::Column, groups,
      {std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::uint64_t>::max()});
  return {EcpDirectionBackend::Gaussian,
          {work.workspace_bound_bytes, work.kernel_block_bound, 0, 0, 0}};
}

EcpCurvatureData gaussian_ecp_curvature(const core::System& system, std::span<const double> weights,
                                        std::span<const double> weights_right,
                                        std::span<const double> right, EcpDirectionLimits limits,
                                        const std::function<void()>& validate_current) {
  if (!validate_current) throw std::invalid_argument("ECP column requires an owner validator");
  validate_current();
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("unsupported analytic ECP column operator");
  const auto count = molecule::ao_count(system);
  if (!weights.data() || weights.size() != runtime::size_mul(count, count) ||
      (!weights_right.empty() &&
       (!weights_right.data() || weights_right.size() != weights.size())) ||
      !right.data() || right.size() != runtime::size_mul(3, system.atoms.size()))
    throw std::invalid_argument("invalid analytic ECP column bindings");
  for (const auto panel : {weights, weights_right, right})
    if (!std::all_of(panel.begin(), panel.end(), [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("nonfinite analytic ECP column input");
  std::vector<Group> groups;
  auto work = preflight(system, 2, Retention::Column, groups,
                        {limits.workspace_bytes, limits.gaussian_kernel_blocks});
  ecp_curvature_cpu::Column column(system.atoms.size());
  evaluate(
      system, 2, groups, work,
      [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
          std::size_t other, const std::array<Jet, 2>& jets) {
        const auto weight =
            weights[row * count + other] + (row == other ? 0 : weights[other * count + row]);
        const auto moving_weight =
            weights_right.empty() ? 0
                                  : weights_right[row * count + other] +
                                        (row == other ? 0 : weights_right[other * count + row]);
        for (std::size_t part = 0; part < 2; ++part)
          column.add(part, weight, moving_weight, jets[part].data(), first.source->atom_index,
                     second.source->atom_index, center, right);
      },
      validate_current);
  EcpDirectionWork census{
      work.kernel_blocks,   0, 0, 0, work.shell_pairs, work.primitive_groups, work.radial_frontiers,
      work.cartesian_values};
  auto result = column.publish(count, census);
  validate_current();
  return result;
}

EcpDirectionPlan gaussian_ecp_direction_plan(const core::System& system) {
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  std::vector<Group> groups;
  const auto work = preflight(
      system, 1, Retention::Direction, groups,
      {std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::uint64_t>::max()});
  return {EcpDirectionBackend::Gaussian,
          {work.workspace_bound_bytes, work.kernel_block_bound, 0, 0, 0}};
}

EcpDirectionData gaussian_ecp_direction(const core::System& system,
                                        std::span<const double> direction,
                                        EcpDirectionLimits limits,
                                        const std::function<void()>& validate_current) {
  if (!validate_current || !direction.data() ||
      direction.size() != runtime::size_mul(3, system.atoms.size()) ||
      !std::all_of(direction.begin(), direction.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("Gaussian ECP direction requires a finite atom/xyz owner binding");
  validate_current();
  if (!gaussian_ecp_supported(system))
    throw std::invalid_argument("operator outside Gaussian ECP specialization");
  std::vector<Group> groups;
  auto work = preflight(system, 1, Retention::Direction, groups,
                        {limits.workspace_bytes, limits.gaussian_kernel_blocks});
  const auto count = molecule::ao_count(system), size = runtime::size_mul(count, count);
  std::array<std::vector<Sum>, 2> values{std::vector<Sum>(size), std::vector<Sum>(size)};
  runtime::CpuRetainedCapacity retained(runtime::vector_capacities(values[0], values[1]));
  evaluate(
      system, 1, groups, work,
      [&](const Shell& first, const Shell& second, unsigned center, std::size_t row,
          std::size_t column, const std::array<Jet, 2>& jets) {
        for (unsigned part = 0; part < 2; ++part) {
          const auto value = generated::ecp_frozen_direction(
              jets[part].data() + 1, direction.data() + 3 * first.source->atom_index,
              direction.data() + 3 * second.source->atom_index, direction.data() + 3 * center);
          values[part][row * count + column].add(value);
          if (row != column) values[part][column * count + row].add(value);
        }
      },
      validate_current);
  EcpDirectionData result{count, publish(values[0]), publish(values[1]), {}};
  result.work = {
      work.kernel_blocks,   0, 0, 0, work.shell_pairs, work.primitive_groups, work.radial_frontiers,
      work.cartesian_values};
  runtime::sample_cpu_capacity(runtime::vector_capacities(result.local, result.nonlocal));
  validate_current();
  return result;
}

}  // namespace generativeqc::integrals
