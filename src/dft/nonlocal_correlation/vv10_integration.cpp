#include "dft/nonlocal_correlation/vv10_integration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/grid.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/resource_usage.hpp"
#include "xc_cpu_generated.hpp"

namespace generativeqc::dft::nlc {
namespace {

std::size_t matrix_size(std::size_t n) {
  if (!n || n > std::numeric_limits<std::size_t>::max() / n)
    throw std::invalid_argument("invalid VV10 AO dimension");
  return n * n;
}

void validate_density(const AoBasis& basis, const MolecularGrid& grid,
                      const std::vector<double>& density, std::size_t tile_points) {
  const auto n = basis.nao;
  if (!tile_points) throw std::invalid_argument("VV10 AO tile size must be positive");
  if (grid.point_count() == 0 || grid.system().atoms.size() != basis.natom)
    throw std::invalid_argument("VV10 grid and AO basis are incompatible");
  if (density.size() != matrix_size(n))
    throw std::invalid_argument("VV10 density dimensions do not match the AO basis");
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu < n; ++nu) {
      const auto value = density[mu * n + nu];
      const auto transpose = density[nu * n + mu];
      if (!std::isfinite(value)) throw std::invalid_argument("VV10 AO density must be finite");
      if (std::abs(value - transpose) >
          1.0e-12 + 1.0e-10 * std::max(std::abs(value), std::abs(transpose)))
        throw std::invalid_argument("VV10 AO density must be symmetric");
    }
}

void accumulate_features(const double* phi, const double* dx, const double* dy, const double* dz,
                         std::size_t n, const std::vector<double>& density, double& rho,
                         double* gradient) {
  rho = 0.0;
  gradient[0] = gradient[1] = gradient[2] = 0.0;
  for (std::size_t mu = 0; mu < n; ++mu) {
    double weighted = 0.0;
    for (std::size_t nu = 0; nu < n; ++nu) weighted += density[mu * n + nu] * phi[nu];
    rho += phi[mu] * weighted;
    gradient[0] += 2.0 * dx[mu] * weighted;
    gradient[1] += 2.0 * dy[mu] * weighted;
    gradient[2] += 2.0 * dz[mu] * weighted;
  }
}

void add_potential_point(std::vector<double>& potential, const double* phi, const double* dx,
                         const double* dy, const double* dz, std::size_t n, double weight,
                         double vrho, double vsigma, const double* gradient) {
  const double spatial[3]{2.0 * vsigma * gradient[0], 2.0 * vsigma * gradient[1],
                          2.0 * vsigma * gradient[2]};
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu < n; ++nu) {
      const double weak = spatial[0] * (dx[mu] * phi[nu] + phi[mu] * dx[nu]) +
                          spatial[1] * (dy[mu] * phi[nu] + phi[mu] * dy[nu]) +
                          spatial[2] * (dz[mu] * phi[nu] + phi[mu] * dz[nu]);
      potential[mu * n + nu] += weight * (vrho * phi[mu] * phi[nu] + weak);
    }
}

}  // namespace

Vv10Integral integrate_vv10_rks(const AoBasis& basis, const MolecularGrid& grid,
                                const std::vector<double>& density, Vv10Plan& plan,
                                std::size_t tile_points, XcDensitySource source,
                                Vv10DensityDomain domain) {
  validate_density(basis, grid, density, tile_points);
  if (domain != Vv10DensityDomain::StrictPositive && domain != Vv10DensityDomain::MolecularV1)
    throw std::invalid_argument("unknown VV10 integration density domain");
  // The host AO bridge applies the same molecular padding before either
  // resident CUDA or CPU VV10 pair execution. Keep rVV10 outside this domain.
  if (domain == Vv10DensityDomain::MolecularV1 && plan.parameters().variant != Vv10Variant::vv10)
    throw std::invalid_argument("molecular VV10 density screening requires VV10");
  if (source.route != XcDensityRoute::DensityMatrix)
    throw std::invalid_argument(
        "self-consistent VV10 currently requires the density-matrix AO route");
  const auto n = basis.nao;
  const auto points = grid.point_count();
  if (plan.resources().point_count != points)
    throw std::invalid_argument("VV10 pair plan point count does not match the KS grid");

  std::vector<double> rho(points), gradient(3 * points), vrho(points), vsigma(points);
  std::vector<double> ao;
  bool weighted_potential_only = domain == Vv10DensityDomain::MolecularV1;
  const auto& xyz = grid.points();
  for (std::size_t begin = 0; begin < points; begin += tile_points) {
    const auto count = std::min(tile_points, points - begin);
    ao.resize(4 * count * n);
    basis.evaluate(xyz.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    // The pair runtime bounds its raw feature outputs below 1e120. Also
    // bound this consumer's factors so zeroing an unused feature cannot hide
    // overflow before multiplication by the zero quadrature weight.
    if (weighted_potential_only)
      weighted_potential_only =
          std::all_of(ao.begin(), ao.end(), [](double value) { return std::abs(value) <= 1e40; });
    for (std::size_t p = 0; p < count; ++p) {
      const auto* phi = ao.data() + p * n;
      const auto* dx = ao.data() + (count + p) * n;
      const auto* dy = ao.data() + (2 * count + p) * n;
      const auto* dz = ao.data() + (3 * count + p) * n;
      accumulate_features(phi, dx, dy, dz, n, density, rho[begin + p],
                          gradient.data() + 3 * (begin + p));
    }
  }

  // Keep the prepared pair extent fixed. Inactive points carry zero quadrature
  // weight and benign dummy features; they do not contribute to either pair
  // sum, the local beta term, or the AO potential. Physical active features are
  // untouched. Validate BEFORE padding so screening cannot conceal bad input.
  std::vector<double> screened_weights;
  if (domain == Vv10DensityDomain::MolecularV1) {
    screened_weights = grid.weights();
    for (std::size_t p = 0; p < points; ++p) {
      if (!std::isfinite(rho[p]) || rho[p] < 0.0 || !std::isfinite(gradient[3 * p]) ||
          !std::isfinite(gradient[3 * p + 1]) || !std::isfinite(gradient[3 * p + 2]) ||
          !std::isfinite(screened_weights[p]))
        throw std::domain_error("invalid molecular VV10 density/gradient/weight");
      if (rho[p] < generated::kMolecularVv10DensityThreshold ||
          std::abs(screened_weights[p]) <= generated::kMolecularVv10WeightThreshold) {
        screened_weights[p] = 0.0;
        rho[p] = 1.0;
        gradient[3 * p] = gradient[3 * p + 1] = gradient[3 * p + 2] = 0.0;
      }
      if (weighted_potential_only &&
          (std::abs(gradient[3 * p]) > 1e40 || std::abs(gradient[3 * p + 1]) > 1e40 ||
           std::abs(gradient[3 * p + 2]) > 1e40))
        weighted_potential_only = false;
    }
  }
  const auto& effective_weights = screened_weights.empty() ? grid.weights() : screened_weights;
  double energy = 0.0;
  std::string detail;
  const auto status =
      plan.execute(xyz, effective_weights, rho, gradient, energy, vrho, vsigma, std::span<double>{},
                   std::span<double>{}, detail, weighted_potential_only);
  if (status != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail.empty() ? "VV10 pair execution failed" : detail);

  Vv10Integral result;
  result.energy = energy;
  result.points = points;
  result.potential.assign(matrix_size(n), 0.0);
  const auto& weights = effective_weights;
  for (std::size_t begin = 0; begin < points; begin += tile_points) {
    const auto count = std::min(tile_points, points - begin);
    ao.resize(4 * count * n);
    basis.evaluate(xyz.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    for (std::size_t p = 0; p < count; ++p) {
      const auto global = begin + p;
      const auto* phi = ao.data() + p * n;
      const auto* dx = ao.data() + (count + p) * n;
      const auto* dy = ao.data() + (2 * count + p) * n;
      const auto* dz = ao.data() + (3 * count + p) * n;
      add_potential_point(result.potential, phi, dx, dy, dz, n, weights[global], vrho[global],
                          vsigma[global], gradient.data() + 3 * global);
    }
  }
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = mu + 1; nu < n; ++nu) {
      const auto average = 0.5 * (result.potential[mu * n + nu] + result.potential[nu * n + mu]);
      result.potential[mu * n + nu] = result.potential[nu * n + mu] = average;
    }
  if (!std::isfinite(result.energy) ||
      !std::all_of(result.potential.begin(), result.potential.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("nonfinite self-consistent VV10 AO contribution");

  result.owned_numeric_bytes = runtime::vector_capacities(rho, gradient, vrho, vsigma, ao,
                                                          result.potential, screened_weights);
  return result;
}

SpinVv10Integral integrate_vv10_uks(const AoBasis& basis, const MolecularGrid& grid,
                                    const std::vector<double>& alpha_density,
                                    const std::vector<double>& beta_density, Vv10Plan& plan,
                                    std::size_t tile_points, Vv10DensityDomain domain) {
  validate_density(basis, grid, alpha_density, tile_points);
  validate_density(basis, grid, beta_density, tile_points);
  if (alpha_density.size() != beta_density.size())
    throw std::invalid_argument("VV10 UKS spin densities must have matching dimensions");
  std::vector<double> total(alpha_density.size());
  for (std::size_t i = 0; i < total.size(); ++i) total[i] = alpha_density[i] + beta_density[i];
  auto common = integrate_vv10_rks(basis, grid, total, plan, tile_points, {}, domain);

  SpinVv10Integral result;
  result.energy = common.energy;
  result.points = common.points;
  result.potential[0] = common.potential;
  result.potential[1] = std::move(common.potential);
  result.owned_numeric_bytes = runtime::add_capacity(
      common.owned_numeric_bytes, runtime::vector_capacities(total, result.potential[0]));
  return result;
}

static std::vector<double> vv10_stationary_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, Vv10Plan& plan, std::size_t tile_points,
    Vv10DensityDomain domain, std::size_t maximum_bytes, std::size_t* component_capacity) {
  if (density.size() != 1 && density.size() != 2)
    throw std::invalid_argument("VV10 stationary density requires RKS or UKS");
  for (const auto& block : density) validate_density(basis, grid, block, tile_points);
  using runtime::size_add;
  using runtime::size_mul;
  const auto n = basis.nao, points = grid.point_count(), nc = size_mul(3, basis.natom);
  if (plan.backend() != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
      plan.resources().point_count != points ||
      (domain != Vv10DensityDomain::StrictPositive && domain != Vv10DensityDomain::MolecularV1))
    throw std::invalid_argument("invalid CPU stationary VV10 pair plan/domain");
  const auto result_count = component_capacity ? size_mul(3, nc) : nc;
  const auto ao_elements = size_mul(size_mul(10, std::min(tile_points, points)), n);
  const auto elements = size_add(size_add(size_mul(12, points), ao_elements),
                                  size_add(size_add(matrix_size(n), size_mul(4, n)),
                                           size_add(result_count, nc)));
  const auto transient = component_capacity
                             ? std::max(static_cast<std::size_t>(plan.resources().host_workspace_bytes),
                                        grid.weight_direction_workspace_bytes(1))
                             : 0;
  if (size_add(size_mul(elements, sizeof(double)), transient) > maximum_bytes)
    throw std::bad_alloc();
  std::vector<double> total = density[0];
  if (density.size() == 2)
    for (std::size_t k = 0; k < total.size(); ++k) total[k] += density[1][k];
  std::vector<double> rho(points), grad(3 * points), vrho(points), vsigma(points),
      point(3 * points), weight(points), effective = grid.weights(), ao, result(result_count),
      dphi(n), djet(3 * n);
  if (component_capacity) ao.reserve(ao_elements);
  const auto& xyz = grid.points();
  for (std::size_t begin = 0; begin < points; begin += tile_points) {
    const auto count = std::min(tile_points, points - begin);
    ao.resize(4 * count * n);
    basis.evaluate(xyz.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    for (std::size_t p = 0; p < count; ++p)
      accumulate_features(ao.data() + p * n, ao.data() + (count + p) * n,
                          ao.data() + (2 * count + p) * n, ao.data() + (3 * count + p) * n, n,
                          total, rho[begin + p], grad.data() + 3 * (begin + p));
  }
  // Preserve the original active-domain decision. A dummy density must never
  // re-enter the weight derivative when its quadrature weight was masked out.
  std::vector<unsigned char> active(points, 1);
  for (std::size_t p = 0; p < points; ++p) {
    if (!std::isfinite(rho[p]) || rho[p] < 0 ||
        !std::all_of(
            grad.begin() + 3 * p, grad.begin() + 3 * p + 3,
            [](double x) { return std::isfinite(x); }))
      throw std::domain_error("invalid stationary VV10 density/gradient");
    if (domain == Vv10DensityDomain::MolecularV1 &&
        (rho[p] < generated::kMolecularVv10DensityThreshold ||
         std::abs(effective[p]) <= generated::kMolecularVv10WeightThreshold)) {
      active[p] = 0;
      effective[p] = 0;
      rho[p] = 1;
      std::fill_n(grad.data() + 3 * p, 3, 0.0);
    }
  }
  double energy = 0;
  std::string detail;
  const auto status =
      plan.execute(xyz, effective, rho, grad, energy, vrho, vsigma, point, weight, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail.empty() ? "stationary VV10 pairs failed" : detail);
  constexpr unsigned hessian[3][3]{{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  const auto records = 3 * basis.natom + 2 * basis.nprimitive;
  for (std::size_t begin = 0; begin < points; begin += tile_points) {
    const auto count = std::min(tile_points, points - begin);
    ao.resize(10 * count * n);
    basis.evaluate(xyz.data() + 3 * begin, count, 2, 0, n, ao.data(), ao.size());
    for (std::size_t local = 0; local < count; ++local) {
      const auto p = begin + local;
      if (!active[p]) {
        weight[p] = 0;
        continue;
      }
      const auto owner = static_cast<std::size_t>(grid.owners()[p]);
      std::array<const double*, 10> jet{};
      for (unsigned k = 0; k < 10; ++k) jet[k] = ao.data() + (k * count + local) * n;
      std::fill(dphi.begin(), dphi.end(), 0);
      std::fill(djet.begin(), djet.end(), 0);
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          dphi[mu] += total[mu * n + nu] * jet[0][nu];
          for (unsigned k = 0; k < 3; ++k) djet[3 * mu + k] += total[mu * n + nu] * jet[k + 1][nu];
        }
      const auto moving_offset = component_capacity ? nc : 0;
      for (unsigned axis = 0; axis < 3; ++axis)
        result[moving_offset + 3 * owner + axis] += point[3 * p + axis];
      for (std::size_t mu = 0; mu < n; ++mu) {
        const auto center = static_cast<std::size_t>(basis.packed[records + 16 * mu]);
        // Keep on-owner contributions only for the separately published blocks.
        // They cancel in the molecular gradient but belong to both pullbacks.
        if (!component_capacity && center == owner) continue;
        for (unsigned axis = 0; axis < 3; ++axis) {
          double value = 2 * vrho[p] * jet[axis + 1][mu] * dphi[mu];
          for (unsigned k = 0; k < 3; ++k)
            value += 4 * vsigma[p] * grad[3 * p + k] *
                     (jet[hessian[axis][k]][mu] * dphi[mu] + jet[axis + 1][mu] * djet[3 * mu + k]);
          value *= effective[p];
          result[moving_offset + 3 * owner + axis] += value;
          result[3 * center + axis] -= value;
        }
      }
    }
  }
  const auto partition = grid.contract_weight_derivative(weight);
  const auto bytes =
      runtime::vector_capacities(total, rho, grad, vrho, vsigma, point, weight, effective, ao,
                                 result, dphi, djet, active, partition);
  const auto capacity = size_add(bytes, transient);
  if (capacity > maximum_bytes) throw std::bad_alloc();
  runtime::sample_cpu_capacity(bytes);
  if (component_capacity) {
    std::copy(partition.begin(), partition.end(), result.begin() + 2 * nc);
    *component_capacity = capacity;
  } else {
    for (std::size_t coordinate = 0; coordinate < nc; ++coordinate)
      result[coordinate] += partition[coordinate];
  }
  if (!std::all_of(result.begin(), result.end(), [](double x) { return std::isfinite(x); }))
    throw std::runtime_error("nonfinite stationary VV10 gradient");
  return result;
}

std::vector<double> stationary_vv10_derivative(const AoBasis& basis, const MolecularGrid& grid,
                                               const std::vector<std::vector<double>>& density,
                                               Vv10Plan& plan, std::size_t tile_points,
                                               Vv10DensityDomain domain,
                                               std::size_t maximum_bytes) {
  return vv10_stationary_derivative(basis, grid, density, plan, tile_points, domain,
                                   maximum_bytes, nullptr);
}

std::vector<double> stationary_vv10_derivative_components(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, Vv10Plan& plan, std::size_t tile_points,
    Vv10DensityDomain domain, std::size_t maximum_bytes, std::size_t& numeric_bytes) {
  return vv10_stationary_derivative(basis, grid, density, plan, tile_points, domain,
                                   maximum_bytes, &numeric_bytes);
}

}  // namespace generativeqc::dft::nlc
