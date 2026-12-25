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
#include "tensor/cpu_linalg.hpp"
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

// Exact un-factored fallback used only when extreme AO/feature magnitudes
// could overflow `phi[mu] * phi[nu]` before multiplying by a zero weight.
void add_potential_point_exact(std::vector<double>& potential, const double* phi, const double* dx,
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
  // resident CUDA or CPU VV10/rVV10 pair execution.
  if (domain == Vv10DensityDomain::MolecularV1 && plan.parameters().variant != Vv10Variant::vv10 &&
      plan.parameters().variant != Vv10Variant::rvv10)
    throw std::invalid_argument("molecular VV10 density screening requires VV10 or rVV10");
  if (source.route != XcDensityRoute::DensityMatrix)
    throw std::invalid_argument(
        "self-consistent VV10 currently requires the density-matrix AO route");
  const auto n = basis.nao;
  const auto points = grid.point_count();
  if (plan.resources().point_count != points)
    throw std::invalid_argument("VV10 pair plan point count does not match the KS grid");

  std::vector<double> rho(points), gradient(3 * points), vrho(points), vsigma(points);
  std::vector<double> ao;
  std::vector<double> tile_scratch(std::min(tile_points, points) * n);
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
    // Compute d_phi[p, mu] = sum_nu phi[p, nu] * D[nu, mu] for the whole tile via BLAS3.
    // D is validated symmetric, so phi * D matches row-wise D * phi_p.
    tensor::cpu_gemm('N', 'N', count, n, n, ao.data(), density.data(), tile_scratch.data(), 1.0,
                     0.0);
    for (std::size_t p = 0; p < count; ++p) {
      const auto* phi = ao.data() + p * n;
      const auto* dx = ao.data() + (count + p) * n;
      const auto* dy = ao.data() + (2 * count + p) * n;
      const auto* dz = ao.data() + (3 * count + p) * n;
      const auto* dp = tile_scratch.data() + p * n;
      double r = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
      for (std::size_t mu = 0; mu < n; ++mu) {
        const double w = dp[mu];
        r += phi[mu] * w;
        gx += dx[mu] * w;
        gy += dy[mu] * w;
        gz += dz[mu] * w;
      }
      rho[begin + p] = r;
      gradient[3 * (begin + p) + 0] = 2.0 * gx;
      gradient[3 * (begin + p) + 1] = 2.0 * gy;
      gradient[3 * (begin + p) + 2] = 2.0 * gz;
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
  // Factoring `weight` into B before `phi^T * B` is overflow-safe only when
  // raw AO, gradient, and XC potential magnitudes cannot overflow `phi_mu * phi_nu`
  // before zero-weight multiplication (`1e120 * 1e40 * 1e40 = 1e200 << DBL_MAX`).
  bool blas_potential_safe =
      std::all_of(gradient.begin(), gradient.end(),
                  [](double value) { return std::isfinite(value) && std::abs(value) <= 1e40; }) &&
      std::all_of(vrho.begin(), vrho.end(),
                  [](double value) { return std::isfinite(value) && std::abs(value) <= 1e120; }) &&
      std::all_of(vsigma.begin(), vsigma.end(),
                  [](double value) { return std::isfinite(value) && std::abs(value) <= 1e120; });
  std::vector<double> half_potential;
  for (std::size_t begin = 0; begin < points; begin += tile_points) {
    const auto count = std::min(tile_points, points - begin);
    ao.resize(4 * count * n);
    basis.evaluate(xyz.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    const bool tile_blas_safe =
        blas_potential_safe && std::all_of(ao.begin(), ao.end(), [](double value) {
          return std::isfinite(value) && std::abs(value) <= 1e40;
        });
    if (tile_blas_safe) {
      if (half_potential.empty()) half_potential.assign(matrix_size(n), 0.0);
      // Form B[p, nu] = w[p] * (0.5 * vrho[p] * phi[p, nu] + 2 * vsigma[p] * (grad[p] . dphi[p,
      // nu])) so that M = phi^T * B satisfies M + M^T == exact symmetric VV10 AO potential.
      bool any_nonzero = false;
      for (std::size_t p = 0; p < count; ++p) {
        const auto global = begin + p;
        const double w = weights[global];
        double* b_row = tile_scratch.data() + p * n;
        if (w == 0.0) {
          std::fill_n(b_row, n, 0.0);
          continue;
        }
        any_nonzero = true;
        const double c_rho = 0.5 * w * vrho[global];
        const double c_x = 2.0 * w * vsigma[global] * gradient[3 * global + 0];
        const double c_y = 2.0 * w * vsigma[global] * gradient[3 * global + 1];
        const double c_z = 2.0 * w * vsigma[global] * gradient[3 * global + 2];
        const auto* phi = ao.data() + p * n;
        const auto* dx = ao.data() + (count + p) * n;
        const auto* dy = ao.data() + (2 * count + p) * n;
        const auto* dz = ao.data() + (3 * count + p) * n;
        for (std::size_t nu = 0; nu < n; ++nu)
          b_row[nu] = c_rho * phi[nu] + c_x * dx[nu] + c_y * dy[nu] + c_z * dz[nu];
      }
      if (any_nonzero) {
        tensor::cpu_gemm('T', 'N', n, n, count, ao.data(), tile_scratch.data(),
                         half_potential.data(), 1.0, 1.0);
      }
    } else {
      for (std::size_t p = 0; p < count; ++p) {
        const auto global = begin + p;
        const auto* phi = ao.data() + p * n;
        const auto* dx = ao.data() + (count + p) * n;
        const auto* dy = ao.data() + (2 * count + p) * n;
        const auto* dz = ao.data() + (3 * count + p) * n;
        add_potential_point_exact(result.potential, phi, dx, dy, dz, n, weights[global],
                                  vrho[global], vsigma[global], gradient.data() + 3 * global);
      }
    }
  }
  if (!half_potential.empty()) {
    for (std::size_t mu = 0; mu < n; ++mu) {
      result.potential[mu * n + mu] += 2.0 * half_potential[mu * n + mu];
      for (std::size_t nu = mu + 1; nu < n; ++nu) {
        const auto sum = half_potential[mu * n + nu] + half_potential[nu * n + mu];
        result.potential[mu * n + nu] += sum;
        result.potential[nu * n + mu] += sum;
      }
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

  result.owned_numeric_bytes =
      runtime::vector_capacities(rho, gradient, vrho, vsigma, ao, tile_scratch, half_potential,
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
  const auto elements =
      size_add(size_add(size_mul(12, points), ao_elements),
               size_add(size_add(matrix_size(n), size_mul(4, n)), size_add(result_count, nc)));
  const auto transient =
      component_capacity ? std::max(static_cast<std::size_t>(plan.resources().host_workspace_bytes),
                                    grid.weight_direction_workspace_bytes(1))
                         : 0;
  const auto base_budget = size_add(size_mul(elements, sizeof(double)), transient);
  if (base_budget > maximum_bytes) throw std::bad_alloc();
  // Bounded BLAS3 sub-tile scratch for batching D * [phi, dx, dy, dz]. Falls
  // back cleanly to the zero-extra-memory scalar path when `maximum_bytes` is
  // exact/tight.
  const std::size_t row_bytes = size_mul(size_mul(std::size_t{4}, n), sizeof(double));
  const std::size_t budget_slack = maximum_bytes - base_budget;
  const std::size_t max_sub_rows =
      row_bytes ? std::min<std::size_t>(
                      {std::min(tile_points, points), std::size_t{64}, budget_slack / row_bytes})
                : 0;
  std::vector<double> total = density[0];
  if (density.size() == 2)
    for (std::size_t k = 0; k < total.size(); ++k) total[k] += density[1][k];
  std::vector<double> rho(points), grad(3 * points), vrho(points), vsigma(points),
      point(3 * points), weight(points), effective = grid.weights(), ao, result(result_count),
                                         dphi(n), djet(3 * n), d_ao;
  if (max_sub_rows > 0) d_ao.resize(4 * max_sub_rows * n);
  if (component_capacity) ao.reserve(ao_elements);
  const auto& xyz = grid.points();
  for (std::size_t begin = 0; begin < points; begin += tile_points) {
    const auto count = std::min(tile_points, points - begin);
    ao.resize(4 * count * n);
    basis.evaluate(xyz.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    if (max_sub_rows > 0) {
      for (std::size_t sub_begin = 0; sub_begin < count; sub_begin += max_sub_rows) {
        const auto sub = std::min(max_sub_rows, count - sub_begin);
        tensor::cpu_gemm('N', 'N', sub, n, n, ao.data() + sub_begin * n, total.data(), d_ao.data(),
                         1.0, 0.0);
        for (std::size_t s = 0; s < sub; ++s) {
          const auto p = sub_begin + s;
          const auto* phi = ao.data() + p * n;
          const auto* dx = ao.data() + (count + p) * n;
          const auto* dy = ao.data() + (2 * count + p) * n;
          const auto* dz = ao.data() + (3 * count + p) * n;
          const auto* dp = d_ao.data() + s * n;
          double r = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
          for (std::size_t mu = 0; mu < n; ++mu) {
            const double w = dp[mu];
            r += phi[mu] * w;
            gx += dx[mu] * w;
            gy += dy[mu] * w;
            gz += dz[mu] * w;
          }
          rho[begin + p] = r;
          grad[3 * (begin + p) + 0] = 2.0 * gx;
          grad[3 * (begin + p) + 1] = 2.0 * gy;
          grad[3 * (begin + p) + 2] = 2.0 * gz;
        }
      }
    } else {
      for (std::size_t p = 0; p < count; ++p)
        accumulate_features(ao.data() + p * n, ao.data() + (count + p) * n,
                            ao.data() + (2 * count + p) * n, ao.data() + (3 * count + p) * n, n,
                            total, rho[begin + p], grad.data() + 3 * (begin + p));
    }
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
    const auto step = max_sub_rows > 0 ? max_sub_rows : count;
    for (std::size_t sub_begin = 0; sub_begin < count; sub_begin += step) {
      const auto sub = std::min(step, count - sub_begin);
      bool any_active = false;
      for (std::size_t s = 0; s < sub; ++s) {
        const auto p = begin + sub_begin + s;
        if (!active[p]) {
          weight[p] = 0;
        } else {
          any_active = true;
        }
      }
      if (!any_active) continue;
      if (max_sub_rows > 0) {
        for (unsigned k = 0; k < 4; ++k) {
          tensor::cpu_gemm('N', 'N', sub, n, n, ao.data() + (k * count + sub_begin) * n,
                           total.data(), d_ao.data() + k * sub * n, 1.0, 0.0);
        }
      }
      for (std::size_t s = 0; s < sub; ++s) {
        const auto local = sub_begin + s;
        const auto p = begin + local;
        if (!active[p]) continue;
        const auto owner = static_cast<std::size_t>(grid.owners()[p]);
        std::array<const double*, 10> jet{};
        for (unsigned k = 0; k < 10; ++k) jet[k] = ao.data() + (k * count + local) * n;
        const double* dp_row = nullptr;
        const double* dj_rows[3]{};
        if (max_sub_rows > 0) {
          dp_row = d_ao.data() + s * n;
          for (unsigned k = 0; k < 3; ++k) dj_rows[k] = d_ao.data() + ((k + 1) * sub + s) * n;
        } else {
          std::fill(dphi.begin(), dphi.end(), 0);
          std::fill(djet.begin(), djet.end(), 0);
          for (std::size_t mu = 0; mu < n; ++mu)
            for (std::size_t nu = 0; nu < n; ++nu) {
              dphi[mu] += total[mu * n + nu] * jet[0][nu];
              for (unsigned k = 0; k < 3; ++k)
                djet[k * n + mu] += total[mu * n + nu] * jet[k + 1][nu];
            }
          dp_row = dphi.data();
          for (unsigned k = 0; k < 3; ++k) dj_rows[k] = djet.data() + k * n;
        }
        const auto moving_offset = component_capacity ? nc : 0;
        for (unsigned axis = 0; axis < 3; ++axis)
          result[moving_offset + 3 * owner + axis] += point[3 * p + axis];
        for (std::size_t mu = 0; mu < n; ++mu) {
          const auto center = static_cast<std::size_t>(basis.packed[records + 16 * mu]);
          // Keep on-owner contributions only for the separately published blocks.
          // They cancel in the molecular gradient but belong to both pullbacks.
          if (!component_capacity && center == owner) continue;
          const double dphi_mu = dp_row[mu];
          for (unsigned axis = 0; axis < 3; ++axis) {
            double value = 2 * vrho[p] * jet[axis + 1][mu] * dphi_mu;
            for (unsigned k = 0; k < 3; ++k)
              value += 4 * vsigma[p] * grad[3 * p + k] *
                       (jet[hessian[axis][k]][mu] * dphi_mu + jet[axis + 1][mu] * dj_rows[k][mu]);
            value *= effective[p];
            result[moving_offset + 3 * owner + axis] += value;
            result[3 * center + axis] -= value;
          }
        }
      }
    }
  }
  const auto partition = grid.contract_weight_derivative(weight);
  const auto bytes =
      runtime::vector_capacities(total, rho, grad, vrho, vsigma, point, weight, effective, ao,
                                 result, dphi, djet, d_ao, active, partition);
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
  return vv10_stationary_derivative(basis, grid, density, plan, tile_points, domain, maximum_bytes,
                                    nullptr);
}

std::vector<double> stationary_vv10_derivative_components(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, Vv10Plan& plan, std::size_t tile_points,
    Vv10DensityDomain domain, std::size_t maximum_bytes, std::size_t& numeric_bytes) {
  return vv10_stationary_derivative(basis, grid, density, plan, tile_points, domain, maximum_bytes,
                                    &numeric_bytes);
}

}  // namespace generativeqc::dft::nlc
