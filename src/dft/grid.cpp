#include "dft/grid.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "dft/host_force_resources.hpp"
#include "generated_atomic_grid.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_threads.hpp"

namespace generativeqc::dft {
namespace {

std::size_t add(std::size_t left, std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left)
    throw std::invalid_argument("DFT grid size overflow");
  return left + right;
}

std::size_t multiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::invalid_argument("DFT grid size overflow");
  return a * b;
}

bool overlapping_ranges(const void* first, std::size_t first_bytes, const void* second,
                        std::size_t second_bytes) {
  if (!first_bytes || !second_bytes) return false;
  const auto left = reinterpret_cast<std::uintptr_t>(first);
  const auto right = reinterpret_cast<std::uintptr_t>(second);
  return left <= right ? right - left < first_bytes : left - right < second_bytes;
}

std::pair<std::size_t, std::size_t> angular_shape(const GridSpec& spec, std::size_t radial) {
  if (spec.version != 3) return {spec.angular_polar, spec.angular_azimuth};
  const auto rank = 2 * radial + 1;
  const auto count = spec.radial_points;
  const std::size_t divisor = 5 * rank < 2 * count || 7 * rank > 12 * count
                                  ? 4
                                  : (3 * rank < 2 * count || 4 * rank > 6 * count ? 2 : 1);
  return {1 + (spec.angular_polar - 1) / divisor,
          std::max(std::size_t{3}, 1 + (spec.angular_azimuth - 1) / divisor)};
}

std::pair<std::vector<double>, std::vector<double>> gauss_legendre(std::size_t count) {
  if (!count || count > maximum_legendre_order)
    throw std::invalid_argument("unsupported Gauss-Legendre order");
  std::vector<double> nodes(count), weights(count);
  const std::size_t half = (count + 1) / 2;
  for (std::size_t i = 0; i < half; ++i) {
    double root = std::cos(std::numbers::pi * (static_cast<double>(i) + 0.75) /
                           (static_cast<double>(count) + 0.5));
    double derivative = 0.0;
    for (unsigned iteration = 0; iteration < 100; ++iteration) {
      double previous = 1.0, current = root, dprevious = 0.0, dcurrent = 1.0;
      for (std::size_t degree = 2; degree <= count; ++degree) {
        const auto next = ::generativeqc::generated::atomic_grid::legendre_step(
            degree, root, current, previous, dcurrent, dprevious);
        previous = current;
        current = next[0];
        dprevious = dcurrent;
        dcurrent = next[1];
      }
      derivative = dcurrent;
      const double next = root - current / derivative;
      if (std::abs(next - root) <= 4.0 * std::numeric_limits<double>::epsilon()) {
        root = next;
        break;
      }
      root = next;
      if (iteration == 99) throw std::runtime_error("Gauss-Legendre root did not converge");
    }
    double previous = 1.0, current = root, dprevious = 0.0, dcurrent = 1.0;
    for (std::size_t degree = 2; degree <= count; ++degree) {
      const auto next = ::generativeqc::generated::atomic_grid::legendre_step(
          degree, root, current, previous, dcurrent, dprevious);
      previous = current;
      current = next[0];
      dprevious = dcurrent;
      dcurrent = next[1];
    }
    derivative = dcurrent;
    const double weight = 2.0 / ((1.0 - root * root) * derivative * derivative);
    nodes[i] = -root;
    nodes[count - 1 - i] = root;
    weights[i] = weight;
    weights[count - 1 - i] = weight;
  }
  return {std::move(nodes), std::move(weights)};
}

double distance(const double* a, const double* b) {
  return std::hypot(std::hypot(a[0] - b[0], a[1] - b[1]), a[2] - b[2]);
}

double radial_measure(double radius, double node, double weight) {
  return ::generativeqc::generated::atomic_grid::rational_radial(node, radius, weight)[1];
}

constexpr std::size_t kMaxPairTableBytes = 16u * 1024u * 1024u;

/** Precompute interatomic pair tables when they fit within a bounded memory
 * budget; return empty tables otherwise so partition weights fall back to
 * on-demand pair evaluation without allocating O(atoms^2) storage. */
std::pair<std::vector<double>, std::vector<double>> build_bounded_pair_tables(
    const core::System& system, const GridSpec& spec, bool include_adjustments) {
  const std::size_t atoms = system.atoms.size();
  const std::size_t tables = include_adjustments ? 2u : 1u;
  const std::size_t max_entries = kMaxPairTableBytes / (tables * sizeof(double));
  if (atoms == 0 || atoms > std::numeric_limits<std::size_t>::max() / atoms) return {};
  const std::size_t entries = atoms * atoms;
  if (entries > max_entries) return {};
  std::vector<double> pair_separations(entries, 0.0);
  std::vector<double> pair_adjustments;
  if (include_adjustments) pair_adjustments.assign(entries, 0.0);
  for (std::size_t a = 0; a < atoms; ++a)
    for (std::size_t b = 0; b < a; ++b) {
      const std::size_t idx = a * atoms + b;
      pair_separations[idx] =
          distance(system.atoms[a].position.data(), system.atoms[b].position.data());
      if (include_adjustments)
        pair_adjustments[idx] = grid_radius_adjustment(spec, system.atoms[a].atomic_number,
                                                       system.atoms[b].atomic_number);
    }
  return {std::move(pair_separations), std::move(pair_adjustments)};
}

double owner_partition_with_scratch(const double* point, const core::System& system,
                                    std::size_t owner, const GridSpec& spec,
                                    std::vector<double>& logs, std::vector<double>& distances,
                                    const std::vector<double>& pair_separations,
                                    const std::vector<double>& pair_adjustments) {
  const std::size_t atoms = system.atoms.size();
  const bool has_pair_separations = !pair_separations.empty();
  const bool has_pair_adjustments = !pair_adjustments.empty();
  logs.assign(atoms, 0.0);
  distances.resize(atoms);
  for (std::size_t a = 0; a < atoms; ++a)
    distances[a] = distance(point, system.atoms[a].position.data());
  for (std::size_t a = 0; a < atoms; ++a) {
    const double da = distances[a];
    for (std::size_t b = 0; b < a; ++b) {
      const std::size_t idx = a * atoms + b;
      const double separation = has_pair_separations ? pair_separations[idx]
                                                     : distance(system.atoms[a].position.data(),
                                                                system.atoms[b].position.data());
      double mu = 0.0;
      if (separation > spec.coincident_tolerance) {
        mu = std::clamp((da - distances[b]) / separation, -1.0, 1.0);
        if (spec.version == 4) {
          const double adjustment =
              has_pair_adjustments ? pair_adjustments[idx]
                                   : grid_radius_adjustment(spec, system.atoms[a].atomic_number,
                                                            system.atoms[b].atomic_number);
          mu += adjustment * (1.0 - mu * mu);
        }
      }
      for (unsigned iteration = 0; iteration < spec.partition_iterations; ++iteration)
        mu = 0.5 * mu * (3.0 - mu * mu);
      const double pair = std::clamp(0.5 * (1.0 - mu), 0.0, 1.0);
      logs[a] += std::log(pair);
      logs[b] += std::log1p(-pair);
    }
  }
  const double maximum = *std::max_element(logs.begin(), logs.end());
  double sum = 0.0;
  for (double& value : logs) {
    value = std::exp(value - maximum);
    sum += value;
  }
  if (!(sum > 0.0) || !std::isfinite(sum))
    throw std::runtime_error("invalid Becke partition normalization");
  return logs[owner] / sum;
}

}  // namespace

void validate_grid_spec(const GridSpec& spec) {
  if (spec.version == 4) {
    if (spec.angular_azimuth || !spec.partition_iterations || spec.partition_iterations > 5 ||
        !std::isfinite(spec.coincident_tolerance) || spec.coincident_tolerance < 0)
      throw std::invalid_argument("unsupported Treutler/Lebedev grid prescription");
    if (spec.angular_polar == 0) {
      if (spec.radial_points > 9)
        throw std::invalid_argument("unsupported Treutler/Lebedev grid prescription");
    } else {
      namespace rule = ::generativeqc::generated::atomic_grid;
      // Generated native Lebedev tables (atomic_grid_native.py) emit rules through
      // 1454 points; reject higher orders upfront so validation, point counting,
      // and native CPU/CUDA grid construction agree.
      constexpr std::uint32_t kMaxNativeLebedevPoints = 1454;
      if (!spec.radial_points || spec.radial_points > maximum_legendre_order ||
          spec.angular_polar > kMaxNativeLebedevPoints ||
          std::ranges::find(rule::angular_counts, spec.angular_polar) ==
              std::end(rule::angular_counts))
        throw std::invalid_argument("unsupported Treutler/Lebedev grid prescription");
    }
    for (double radius : spec.element_radii)
      if (!std::isfinite(radius) || radius < 0)
        throw std::invalid_argument("invalid Treutler partition radius");
    return;
  }
  if ((spec.version != 1 && spec.version != 2 && spec.version != 3) || !spec.radial_points ||
      spec.radial_points > maximum_legendre_order || !spec.angular_polar ||
      spec.angular_polar > maximum_legendre_order || spec.angular_azimuth < 3 ||
      spec.angular_azimuth > std::numeric_limits<std::uint32_t>::max() ||
      !spec.partition_iterations || spec.partition_iterations > 5 ||
      !std::isfinite(spec.coincident_tolerance) || spec.coincident_tolerance < 0.0)
    throw std::invalid_argument("unsupported DFT grid prescription/version");
  for (double radius : spec.element_radii)
    if (!std::isfinite(radius) || radius < 0.0)
      throw std::invalid_argument("invalid DFT element radius");
}

std::vector<std::pair<std::size_t, std::size_t>> grid_angular_shells(const GridSpec& spec) {
  validate_grid_spec(spec);
  if (spec.version == 4) throw std::invalid_argument("Lebedev shells require an element");
  std::vector<std::pair<std::size_t, std::size_t>> shells(
      spec.radial_points, {spec.angular_polar, spec.angular_azimuth});
  if (spec.version != 3) return shells;
  for (std::size_t radial = 0; radial < shells.size(); ++radial)
    shells[radial] = angular_shape(spec, radial);
  return shells;
}

std::size_t grid_points_per_atom(const GridSpec& spec) {
  validate_grid_spec(spec);
  if (spec.version == 4) throw std::invalid_argument("Treutler point counts require an element");
  std::size_t points = 0;
  for (std::size_t radial = 0; radial < spec.radial_points; ++radial) {
    const auto [polar, azimuth] = angular_shape(spec, radial);
    const auto count = multiply(polar, azimuth);
    if (points > std::numeric_limits<std::size_t>::max() - count)
      throw std::invalid_argument("DFT grid size overflow");
    points += count;
  }
  return points;
}

GridSpec default_grid_spec() {
  GridSpec result;
  result.version = 4;
  result.radial_points = kDefaultTreutlerLevel;
  result.angular_polar = result.angular_azimuth = 0;
  for (unsigned z = 1; z < std::size(::generativeqc::generated::atomic_grid::xi); ++z)
    result.element_radii[z] = ::generativeqc::generated::atomic_grid::bragg[z];
  return result;
}

double grid_radius_adjustment(const GridSpec& spec, unsigned first, unsigned second) {
  if (spec.version != 4) return 0;
  const auto ratio = std::sqrt(spec.element_radii[second] / spec.element_radii[first]);
  return std::clamp(0.25 * (ratio - 1.0 / ratio), -0.5, 0.5);
}

namespace {
template <class Consumer>
void treutler_shells(unsigned z, unsigned radial, unsigned angular_fixed, bool pruned,
                     Consumer consume) {
  namespace rule = ::generativeqc::generated::atomic_grid;
  const auto step = std::numbers::pi / (radial + 1);
  for (unsigned rank = radial; rank; --rank) {
    const double angle = rank * step;
    const auto transformed = rule::radial_transform(std::cos(angle), rule::xi[z]);
    const auto radius = transformed[0];
    const auto dr = step * std::sin(angle) * transformed[1];
    consume(radius, dr, pruned ? rule::pruned_count(z, radius, angular_fixed) : angular_fixed);
  }
}

template <class Consumer>
void treutler_shells(unsigned z, unsigned level, Consumer consume) {
  namespace rule = ::generativeqc::generated::atomic_grid;
  const auto [radial, maximum] = rule::counts(z, level);
  treutler_shells(z, radial, maximum, true, consume);
}

template <class Consumer>
void treutler_shells(unsigned z, const GridSpec& spec, Consumer consume) {
  if (is_unpruned_treutler_grid(spec)) {
    treutler_shells(z, static_cast<unsigned>(spec.radial_points),
                    static_cast<unsigned>(spec.angular_polar), false, consume);
    return;
  }
  treutler_shells(z, static_cast<unsigned>(spec.radial_points), consume);
}
}  // namespace

std::size_t grid_atom_point_count(const GridSpec& spec, unsigned z) {
  if (spec.version != 4) return grid_points_per_atom(spec);
  validate_grid_spec(spec);
  if (is_unpruned_treutler_grid(spec)) {
    if (z < 1 || z > 103)
      throw std::invalid_argument("Treutler parameters are available only for H-Lr");
    return multiply(spec.radial_points, spec.angular_polar);
  }
  std::size_t count = 0;
  treutler_shells(z, spec, [&](double, double, unsigned angular) { count += angular; });
  return count;
}

std::size_t grid_point_count(const core::System& system, const GridSpec& spec) {
  std::size_t count = 0;
  for (const auto& atom : system.atoms) {
    const auto add = grid_atom_point_count(spec, atom.atomic_number);
    if (add > std::numeric_limits<std::size_t>::max() - count)
      throw std::invalid_argument("DFT grid point count overflow");
    count += add;
  }
  return count;
}

std::vector<std::array<double, 4>> treutler_atomic_rule(unsigned z, const GridSpec& spec) {
  validate_grid_spec(spec);
  if (spec.version != 4)
    throw std::invalid_argument("treutler_atomic_rule requires a version-4 grid");
  if (z < 1 || z > 103)
    throw std::invalid_argument("Treutler parameters are available only for H-Lr");
  std::vector<std::array<double, 4>> result;
  result.reserve(grid_atom_point_count(spec, z));
  treutler_shells(z, spec, [&](double radius, double dr, unsigned angular) {
    const double measure = 4.0 * std::numbers::pi * radius * radius * dr;
    for (const auto& direction : ::generativeqc::generated::atomic_grid::angular(angular))
      result.push_back({radius * direction.x, radius * direction.y, radius * direction.z,
                        measure * direction.weight});
  });
  return result;
}

std::vector<std::array<double, 4>> treutler_atomic_rule(unsigned z, unsigned level) {
  GridSpec spec = default_grid_spec();
  spec.radial_points = level;
  spec.angular_polar = 0;
  spec.angular_azimuth = 0;
  return treutler_atomic_rule(z, spec);
}

std::pair<std::vector<double>, std::vector<double>> MolecularGrid::legendre_rule(
    std::size_t count) {
  return gauss_legendre(count);
}

MolecularGrid::MolecularGrid(const core::System& system, GridSpec spec, Deferred)
    : system_(system), spec_(spec) {
  if (system_.atoms.empty()) throw std::invalid_argument("a DFT grid requires atoms");
  validate_grid_spec(spec_);
  for (const auto& atom : system_.atoms) {
    const auto z = atom.atomic_number;
    if (z < 1 || z > 118) throw std::invalid_argument("invalid grid atomic number");
    if (spec_.version == 4 && z > 103)
      throw std::invalid_argument("Treutler parameters are available only for H-Lr");
    if (spec_.version >= 2 && !(spec_.element_radii[z] > 0.0))
      throw std::invalid_argument("production DFT grid has no sourced element radius");
    for (double coordinate : atom.position)
      if (!std::isfinite(coordinate)) throw std::invalid_argument("nonfinite grid center");
  }
}

MolecularGrid::MolecularGrid(const core::System& system, GridSpec spec)
    : MolecularGrid(system, spec, Deferred{}) {
  if (spec_.version == 4) {
    std::map<unsigned, std::vector<std::array<double, 4>>> rules;
    const auto total = grid_point_count(system_, spec_);
    points_.resize(multiply(total, 3));
    weights_.resize(total);
    owners_.resize(total);
    const std::size_t atoms = system_.atoms.size();
    const auto [pair_separations, pair_adjustments] =
        build_bounded_pair_tables(system_, spec_, true);
    std::size_t cursor = 0;
    for (std::size_t owner = 0; owner < atoms; ++owner) {
      const auto& atom = system_.atoms[owner];
      if (!rules.contains(atom.atomic_number))
        rules.emplace(atom.atomic_number, treutler_atomic_rule(atom.atomic_number, spec_));
      for (const auto& row : rules.at(atom.atomic_number)) {
        points_[3 * cursor] = atom.position[0] + row[0];
        points_[3 * cursor + 1] = atom.position[1] + row[1];
        points_[3 * cursor + 2] = atom.position[2] + row[2];
        weights_[cursor] = row[3];
        owners_[cursor] = static_cast<std::uint32_t>(owner);
        ++cursor;
      }
    }
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    constexpr std::size_t kGridTile = 256;
    const std::size_t num_tiles = (total + kGridTile - 1) / kGridTile;
    const unsigned web_nthreads = runtime::web_threads::worker_count(num_tiles);
    if (web_nthreads > 1U) {
      runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
        std::vector<double> logs, distances;
        for (std::size_t tile = tid; tile < num_tiles; tile += active) {
          const std::size_t begin = tile * kGridTile;
          const std::size_t end = std::min(begin + kGridTile, total);
          for (std::size_t idx = begin; idx < end; ++idx) {
            weights_[idx] *=
                owner_partition_with_scratch(points_.data() + 3 * idx, system_, owners_[idx], spec_,
                                             logs, distances, pair_separations, pair_adjustments);
          }
        }
      });
      return;
    }
#endif
    std::vector<double> logs, distances;
    for (std::size_t idx = 0; idx < total; ++idx) {
      weights_[idx] *=
          owner_partition_with_scratch(points_.data() + 3 * idx, system_, owners_[idx], spec_, logs,
                                       distances, pair_separations, pair_adjustments);
    }
    return;
  }
  const auto shells = grid_angular_shells(spec_);
  std::map<std::size_t, std::pair<std::vector<double>, std::vector<double>>> polar_rules;
  for (const auto& [polar_count, azimuth_count] : shells)
    if (!polar_rules.contains(polar_count))
      polar_rules.emplace(polar_count, legendre_rule(polar_count));
  auto [radial_nodes, radial_weights] = legendre_rule(spec_.radial_points);
  const std::size_t per_atom = grid_points_per_atom(spec_);
  const std::size_t total = multiply(system_.atoms.size(), per_atom);
  points_.reserve(multiply(total, 3));
  weights_.reserve(total);
  owners_.reserve(total);
  // Legacy grids (v1-v3) never use Treutler pair adjustments; reuse scratch
  // vectors across points and bound the optional separation table.
  std::vector<double> logs, distances;
  const auto [pair_separations, pair_adjustments] =
      build_bounded_pair_tables(system_, spec_, false);
  for (std::size_t owner = 0; owner < system_.atoms.size(); ++owner) {
    const auto& center = system_.atoms[owner].position;
    const auto z = system_.atoms[owner].atomic_number;
    if (z < 1 || z > 118) throw std::invalid_argument("invalid grid atomic number");
    const double stored = spec_.element_radii[z];
    if (spec_.version >= 2 && !(stored > 0.0))
      throw std::invalid_argument("production DFT grid has no sourced element radius");
    const double radius = stored > 0.0 ? stored : 1.0;
    for (std::size_t radial = 0; radial < spec_.radial_points; ++radial) {
      const auto [polar_count, azimuth_count] = shells[radial];
      const auto& [polar, polar_weights] = polar_rules.at(polar_count);
      const double azimuth_weight = 2.0 * std::numbers::pi / azimuth_count;
      const double t = 0.5 * (radial_nodes[radial] + 1.0);
      const double r = radius * t / (1.0 - t);
      const double wr = radial_measure(radius, radial_nodes[radial], radial_weights[radial]);
      for (std::size_t z = 0; z < polar_count; ++z) {
        const double ring = std::sqrt(std::max(0.0, 1.0 - polar[z] * polar[z]));
        for (std::size_t azimuth = 0; azimuth < azimuth_count; ++azimuth) {
          const double phi = 2.0 * std::numbers::pi * azimuth / azimuth_count;
          const double point[3]{center[0] + r * ring * std::cos(phi),
                                center[1] + r * ring * std::sin(phi), center[2] + r * polar[z]};
          points_.insert(points_.end(), point, point + 3);
          weights_.push_back(wr * polar_weights[z] * azimuth_weight *
                             owner_partition_with_scratch(point, system_, owner, spec_, logs,
                                                          distances, pair_separations,
                                                          pair_adjustments));
          owners_.push_back(static_cast<std::uint32_t>(owner));
        }
      }
    }
  }
}

std::vector<double> MolecularGrid::atomic_weights() const {
  if (spec_.version == 4) {
    std::vector<double> result;
    result.reserve(point_count());
    std::map<unsigned, std::vector<std::array<double, 4>>> rules;
    for (const auto& atom : system_.atoms) {
      if (!rules.contains(atom.atomic_number))
        rules.emplace(atom.atomic_number, treutler_atomic_rule(atom.atomic_number, spec_));
      for (const auto& point : rules.at(atom.atomic_number)) result.push_back(point[3]);
    }
    return result;
  }
  const auto shells = grid_angular_shells(spec_);
  std::map<std::size_t, std::vector<double>> polar_weights;
  for (const auto& [polar_count, azimuth_count] : shells)
    if (!polar_weights.contains(polar_count))
      polar_weights.emplace(polar_count, legendre_rule(polar_count).second);
  const auto [nodes, weights] = legendre_rule(spec_.radial_points);
  std::vector<double> result;
  result.reserve(point_count());
  for (const auto& atom : system_.atoms) {
    const double stored = spec_.element_radii[atom.atomic_number];
    if (spec_.version >= 2 && !(stored > 0.0))
      throw std::invalid_argument("production DFT grid has no sourced element radius");
    const double radius = stored > 0.0 ? stored : 1.0;
    for (std::size_t radial = 0; radial < nodes.size(); ++radial) {
      const auto [polar_count, azimuth_count] = shells[radial];
      const double azimuth_weight = 2.0 * std::numbers::pi / azimuth_count;
      for (double polar_weight : polar_weights.at(polar_count))
        for (std::size_t azimuth = 0; azimuth < azimuth_count; ++azimuth)
          result.push_back(radial_measure(radius, nodes[radial], weights[radial]) * polar_weight *
                           azimuth_weight);
    }
  }
  return result;
}

std::vector<double> MolecularGrid::contract_weight_derivative(
    std::span<const double> weight_sensitivity) const {
  if (weight_sensitivity.size() != point_count())
    throw std::invalid_argument("DFT grid weight sensitivity count mismatch");
  for (double value : weight_sensitivity)
    if (!std::isfinite(value)) throw std::invalid_argument("nonfinite DFT grid weight sensitivity");

  const std::size_t atoms = system_.atoms.size();
  const std::size_t ncoord = multiply(atoms, std::size_t{3});
  std::vector<double> result(ncoord, 0.0);
  if (atoms == 1) {
    runtime::sample_cpu_capacity(runtime::vector_bytes(result));
    return result;
  }

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  constexpr std::size_t kBeckeTile = 256;
  const std::size_t total_points = point_count();
  const std::size_t num_tiles = (total_points + kBeckeTile - 1) / kBeckeTile;
  const unsigned web_nthreads = runtime::web_threads::worker_count(num_tiles);
  if (web_nthreads > 1U) {
    std::vector<std::vector<double>> partials(web_nthreads, std::vector<double>(ncoord, 0.0));
    runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
      std::vector<double> local_workspace(partition_derivative_elements(atoms));
      auto& local_result = partials[tid];
      for (std::size_t tile = tid; tile < num_tiles; tile += active) {
        const std::size_t begin = tile * kBeckeTile;
        const std::size_t count = std::min(kBeckeTile, total_points - begin);
        visit_partition_derivative(
            begin, count, local_workspace,
            [&](std::size_t point_index, std::span<const double> owner_derivative,
                std::span<const double> average) {
              const double scale = weight_sensitivity[point_index] * weights_[point_index];
              for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
                local_result[coordinate] +=
                    ::generativeqc::generated::atomic_grid::normalized_log_tangent(
                        scale, owner_derivative[coordinate], average[coordinate])[0];
            });
      }
    });
    for (const auto& local_result : partials)
      for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
        result[coordinate] += local_result[coordinate];
  } else
#endif
  {
    std::vector<double> workspace(partition_derivative_elements(atoms));
    runtime::sample_cpu_capacity(runtime::vector_capacities(result, workspace));
    visit_partition_derivative(
        0, point_count(), workspace,
        [&](std::size_t point_index, std::span<const double> owner_derivative,
            std::span<const double> average) {
          const double scale = weight_sensitivity[point_index] * weights_[point_index];
          for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
            result[coordinate] += ::generativeqc::generated::atomic_grid::normalized_log_tangent(
                scale, owner_derivative[coordinate], average[coordinate])[0];
        });
  }
  if (!std::all_of(result.begin(), result.end(), [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("nonfinite contracted DFT grid weight derivative");
  return result;
}

void MolecularGrid::visit_partition_derivative(
    std::size_t begin, std::size_t count, std::span<double> workspace,
    const std::function<void(std::size_t, std::span<const double>, std::span<const double>)>&
        visitor) const {
  const auto atoms = system_.atoms.size();
  const auto ncoord = multiply(3, atoms);
  if (begin > point_count() || count > point_count() - begin ||
      workspace.size() < partition_derivative_elements(atoms))
    throw std::invalid_argument("DFT grid partition derivative range or workspace mismatch");
  const auto logs = workspace.first(atoms);
  const auto partition = workspace.subspan(atoms, atoms);
  const auto log_derivative = workspace.subspan(2 * atoms, multiply(atoms, ncoord));
  const auto average = workspace.subspan(2 * atoms + atoms * ncoord, ncoord);
  for (std::size_t point_index = begin; point_index < begin + count; ++point_index) {
    std::fill(logs.begin(), logs.end(), 0.0);
    std::fill(log_derivative.begin(), log_derivative.end(), 0.0);
    const double* point = points_.data() + 3 * point_index;
    const std::size_t owner = owners_[point_index];
    if (owner >= atoms) throw std::logic_error("DFT grid owner is out of range");

    for (std::size_t a = 0; a < atoms; ++a) {
      for (std::size_t b = 0; b < a; ++b) {
        const auto& ra_center = system_.atoms[a].position;
        const auto& rb_center = system_.atoms[b].position;
        double separation_vector[3]{}, point_a[3]{}, point_b[3]{};
        double separation2 = 0.0, distance_a2 = 0.0, distance_b2 = 0.0;
        for (unsigned axis = 0; axis < 3; ++axis) {
          separation_vector[axis] = ra_center[axis] - rb_center[axis];
          point_a[axis] = point[axis] - ra_center[axis];
          point_b[axis] = point[axis] - rb_center[axis];
          separation2 += separation_vector[axis] * separation_vector[axis];
          distance_a2 += point_a[axis] * point_a[axis];
          distance_b2 += point_b[axis] * point_b[axis];
        }
        const double separation = std::sqrt(separation2);
        const double distance_a = std::sqrt(distance_a2);
        const double distance_b = std::sqrt(distance_b2);
        double mu = 0.0;
        std::array<std::size_t, 3> pair_atoms{owner, 0, 0};
        std::array<std::array<double, 3>, 3> pair_derivative{};
        std::size_t pair_atom_count = 1;
        const auto pair_block = [&](std::size_t atom) {
          for (std::size_t block = 0; block < pair_atom_count; ++block)
            if (pair_atoms[block] == atom) return block;
          pair_atoms[pair_atom_count] = atom;
          return pair_atom_count++;
        };
        const std::size_t a_block = pair_block(a);
        const std::size_t b_block = pair_block(b);
        if (separation > spec_.coincident_tolerance) {
          const auto coordinate = ::generativeqc::generated::atomic_grid::pair_coordinate(
              distance_a, distance_b, separation);
          const double raw_mu = coordinate[0];
          mu = std::clamp(raw_mu, -1.0, 1.0);
          if (raw_mu > -1.0 && raw_mu < 1.0) {
            for (unsigned axis = 0; axis < 3; ++axis) {
              const double unit_a = distance_a > 0.0
                                        ? ::generativeqc::generated::atomic_grid::norm_axis(
                                              point_a[axis], distance_a)[0]
                                        : 0.0;
              const double unit_b = distance_b > 0.0
                                        ? ::generativeqc::generated::atomic_grid::norm_axis(
                                              point_b[axis], distance_b)[0]
                                        : 0.0;
              const double unit_ab = ::generativeqc::generated::atomic_grid::norm_axis(
                  separation_vector[axis], separation)[0];
              pair_derivative[0][axis] += coordinate[1] * unit_a + coordinate[2] * unit_b;
              pair_derivative[a_block][axis] += -coordinate[1] * unit_a + coordinate[3] * unit_ab;
              pair_derivative[b_block][axis] += -coordinate[2] * unit_b - coordinate[3] * unit_ab;
            }
          }
        }
        if (spec_.version == 4 && separation > spec_.coincident_tolerance) {
          const auto adjustment = grid_radius_adjustment(spec_, system_.atoms[a].atomic_number,
                                                         system_.atoms[b].atomic_number);
          const auto adjusted =
              ::generativeqc::generated::atomic_grid::treutler_adjust(mu, adjustment);
          for (std::size_t block = 0; block < pair_atom_count; ++block)
            for (double& derivative : pair_derivative[block]) derivative *= adjusted[1];
          mu = adjusted[0];
        }
        for (unsigned iteration = 0; iteration < spec_.partition_iterations; ++iteration) {
          const auto following = ::generativeqc::generated::atomic_grid::becke_step(mu);
          for (std::size_t block = 0; block < pair_atom_count; ++block)
            for (double& derivative : pair_derivative[block]) derivative *= following[1];
          mu = following[0];
        }
        const auto pair_map = ::generativeqc::generated::atomic_grid::becke_complement(mu);
        const double pair = std::clamp(pair_map[0], 0.0, 1.0);
        logs[a] += std::log(pair);
        logs[b] += std::log1p(-pair);
        if (pair > 0.0 && pair < 1.0) {
          const auto log_partials = ::generativeqc::generated::atomic_grid::pair_log_partials(pair);
          for (std::size_t block = 0; block < pair_atom_count; ++block)
            for (unsigned axis = 0; axis < 3; ++axis) {
              const std::size_t coordinate = 3 * pair_atoms[block] + axis;
              const double pair_response = pair_map[1] * pair_derivative[block][axis];
              log_derivative[a * ncoord + coordinate] += log_partials[0] * pair_response;
              log_derivative[b * ncoord + coordinate] += log_partials[1] * pair_response;
            }
        }
      }
    }

    const double maximum = *std::max_element(logs.begin(), logs.end());
    double normalization = 0.0;
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      partition[atom] = std::exp(logs[atom] - maximum);
      normalization += partition[atom];
    }
    if (!(normalization > 0.0) || !std::isfinite(normalization))
      throw std::runtime_error("invalid differentiated Becke partition normalization");
    for (double& value : partition) value /= normalization;
    std::fill(average.begin(), average.end(), 0.0);
    for (std::size_t atom = 0; atom < atoms; ++atom)
      for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
        average[coordinate] += ::generativeqc::generated::atomic_grid::normalized_log_tangent(
            partition[atom], log_derivative[atom * ncoord + coordinate], 0.0)[0];

    visitor(point_index, log_derivative.subspan(owner * ncoord, ncoord), average);
  }
}

std::size_t MolecularGrid::weight_direction_workspace_bytes(std::size_t count) const {
  if (count > point_count())
    throw std::invalid_argument("DFT grid weight direction count mismatch");
  return count ? multiply(add(partition_derivative_elements(system_.atoms.size()), count),
                          sizeof(double))
               : 0;
}

GridWeightDirectionWork MolecularGrid::weight_direction(std::size_t begin, std::size_t count,
                                                        std::span<const double> direction,
                                                        std::span<double> output,
                                                        std::span<double> workspace) const {
  const auto atoms = system_.atoms.size();
  if (begin > point_count() || count > point_count() - begin ||
      direction.size() != multiply(3, atoms) || output.size() != count ||
      (!direction.empty() && !direction.data()) || (count && !output.data()))
    throw std::invalid_argument("DFT grid weight direction shape mismatch");
  const auto bytes = weight_direction_workspace_bytes(count);
  if (workspace.size() < bytes / sizeof(double) || (bytes && !workspace.data()))
    throw std::length_error("DFT grid weight direction workspace budget exceeded");
  const auto output_bytes = multiply(output.size(), sizeof(double));
  const auto aliases = [&](const void* data, std::size_t size) {
    return overlapping_ranges(output.data(), output_bytes, data, size) ||
           overlapping_ranges(workspace.data(), bytes, data, size);
  };
  if (overlapping_ranges(workspace.data(), bytes, direction.data(),
                         multiply(direction.size(), sizeof(double))) ||
      overlapping_ranges(workspace.data(), bytes, output.data(), output_bytes) ||
      aliases(points_.data(), multiply(points_.size(), sizeof(double))) ||
      aliases(weights_.data(), multiply(weights_.size(), sizeof(double))) ||
      aliases(owners_.data(), multiply(owners_.size(), sizeof(std::uint32_t))))
    throw std::invalid_argument("DFT grid weight direction aliases retained data or workspace");
  for (const auto& atom : system_.atoms)
    if (aliases(atom.position.data(), 3 * sizeof(double)))
      throw std::invalid_argument("DFT grid weight direction aliases retained centers");
  for (double value : direction)
    if (!std::isfinite(value)) throw std::invalid_argument("nonfinite DFT grid nuclear direction");
  if (!count) return {};
  const auto work = weight_direction_work(count);
  const auto partition_size = partition_derivative_elements(atoms);
  auto staged = workspace.subspan(partition_size, count);
  std::fill(staged.begin(), staged.end(), 0.0);
  if (atoms > 1)
    visit_partition_derivative(
        begin, count, workspace.first(partition_size),
        [&](std::size_t point_index, std::span<const double> owner_derivative,
            std::span<const double> average) {
          double value = 0.0;
          for (std::size_t coordinate = 0; coordinate < direction.size(); ++coordinate)
            value +=
                direction[coordinate] *
                ::generativeqc::generated::atomic_grid::normalized_log_tangent(
                    weights_[point_index], owner_derivative[coordinate], average[coordinate])[0];
          if (!std::isfinite(value))
            throw std::runtime_error("nonfinite DFT grid weight direction");
          staged[point_index - begin] = value;
        });
  std::copy(staged.begin(), staged.end(), output.begin());
  return work;
}

GridWeightDirectionWork MolecularGrid::weight_direction_work(std::size_t count) const {
  if (count > point_count())
    throw std::invalid_argument("DFT grid weight direction count mismatch");
  const auto atoms = system_.atoms.size();
  const auto pairs = atoms > 1 ? multiply(atoms, atoms - 1) / 2 : 0;
  return {count, multiply(count, pairs)};
}

}  // namespace generativeqc::dft
