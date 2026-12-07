#include "dft/xc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "dft/gga_panel_workspace.hpp"
#include "dft/host_force_resources.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc_point.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_usage.hpp"
#include "tensor/cpu_linalg.hpp"
#include "xc_cpu_generated.hpp"
#ifdef __EMSCRIPTEN__
#include "runtime/web_threads.hpp"
#include "tensor/cpu/lp64_provider.hpp"
#endif

namespace generativeqc::dft {
namespace {

std::size_t matrix_size(std::size_t n) {
  if (!n || n > std::numeric_limits<std::size_t>::max() / n)
    throw std::invalid_argument("invalid XC AO dimension");
  return n * n;
}

void validate_density_matrix(const AoBasis& basis, const MolecularGrid& grid,
                             const std::vector<double>& density, std::size_t tile_points) {
  const std::size_t n = basis.nao;
  if (!tile_points) throw std::invalid_argument("XC tile size must be positive");
  if (grid.system().atoms.size() != basis.natom)
    throw std::invalid_argument("XC grid and AO basis atom counts differ");
  if (density.size() != matrix_size(n))
    throw std::invalid_argument("XC density dimensions do not match the AO basis");
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double value = density[i * n + j];
      if (!std::isfinite(value)) throw std::invalid_argument("nonfinite XC density matrix");
      if (std::abs(value - density[j * n + i]) >
          1.0e-12 + 1.0e-10 * std::max(std::abs(value), std::abs(density[j * n + i])))
        throw std::invalid_argument("XC density matrix must be symmetric");
    }
  }
}

/** Resolve once per XC call: an O(nAO^2) exact witness check, never an
 * O(nAO^2*nocc) reconstruction or density eigendecomposition. */
const scf::OccupiedDensityFactor* resolve_density_source(std::size_t n,
                                                         const std::vector<double>& density,
                                                         XcDensitySource source,
                                                         XcDensityDiagnostic& diagnostic) {
  diagnostic.requested = source.route;
  if (source.role != XcDensityRole::State && source.role != XcDensityRole::Response)
    throw std::invalid_argument("unsupported XC density role");
  diagnostic.active_ao = n;
  diagnostic.borrowed_density_bytes = runtime::vector_bytes(density);
  if (source.factor) {
    diagnostic.nocc = source.factor->rank();
    diagnostic.borrowed_factor_bytes = source.factor->numeric_capacity_bytes();
  }
  if (source.route == XcDensityRoute::DensityMatrix) return nullptr;
  if (source.route != XcDensityRoute::OccupiedOrbitals)
    throw std::invalid_argument("unsupported XC density route");
  if (source.role == XcDensityRole::Response)
    diagnostic.fallback = XcDensityFallback::Response;
  else if (!source.factor)
    diagnostic.fallback = XcDensityFallback::MissingFactor;
  else if (source.factor->nbf() != n)
    diagnostic.fallback = XcDensityFallback::Basis;
  else if (source.factor->identity() != source.identity)
    diagnostic.fallback = XcDensityFallback::Identity;
  else if (source.factor->spin() != scf::DensityFactorSpin::Restricted)
    diagnostic.fallback = XcDensityFallback::Spin;
  else if (!source.factor->matches(source.identity, scf::DensityFactorSpin::Restricted, density))
    diagnostic.fallback = XcDensityFallback::Density;
  else {
    diagnostic.executed = XcDensityRoute::OccupiedOrbitals;
    return source.factor;
  }
  return nullptr;
}

// Fixed masks expose each axis as a compile-time constant while preserving
// the runtime fallback and the 0, 1, 2 update order, including scalar tau.
template <int IngredientMask, typename Function>
void for_feature_axes(Function&& function) {
  if constexpr (IngredientMask < 0) {
    for (unsigned axis = 0; axis < 3; ++axis) function(axis);
  } else {
    [&function]<unsigned... Axes>(std::integer_sequence<unsigned, Axes...>) {
      (static_cast<void>(function(std::integral_constant<unsigned, Axes>{})), ...);
    }(std::make_integer_sequence<unsigned, 3>{});
  }
}

/** Same total-density features for both algorithms. C uses the generated
 * bilinears with B=C*sqrt(f), so closed-shell occupation is already included.
 * Its four scalar orbital jets are reduced immediately: no grid-by-orbital
 * array survives a point. The established D contraction retains all symmetric
 * cross terms, including for matrices accepted within symmetry tolerance.
 */
template <int IngredientMask>
std::array<double, 5> rks_features_impl(const double* phi,
                                        const std::array<const double*, 3>& derivatives,
                                        std::size_t n, const std::vector<double>& density,
                                        const scf::OccupiedDensityFactor* factor,
                                        unsigned runtime_ingredient_mask) {
  static_assert(IngredientMask == -1 || IngredientMask == 1 || IngredientMask == 7 ||
                IngredientMask == 15);
  const unsigned ingredient_mask =
      IngredientMask < 0 ? runtime_ingredient_mask : static_cast<unsigned>(IngredientMask);
  std::array<double, 5> features{};
  const bool need_first = (ingredient_mask & 14U) != 0;
  const bool need_tau = (ingredient_mask & 8U) != 0;
  if (factor) {
    for (std::size_t o = 0; o < factor->rank(); ++o) {
      double work[4]{};
      for (std::size_t mu = 0; mu < n; ++mu) {
        const double b = factor->values()[mu * factor->rank() + o];
        work[0] += phi[mu] * b;
        if (need_first)
          for_feature_axes<IngredientMask>(
              [&](auto axis) { work[axis + 1] += derivatives[axis][mu] * b; });
      }
      generated::add_features(work[0], work + 1, work, features.data(), ingredient_mask);
    }
  } else {
    // Every AO feature kernel is symmetric in (mu, nu). Preserve the accepted
    // near-symmetric density semantics by summing both off-diagonal elements,
    // but evaluate each AO pair only once.
    for (std::size_t mu = 0; mu < n; ++mu) {
      const double phi_mu = phi[mu];
      const double diagonal = density[mu * n + mu];
      features[0] += phi_mu * diagonal * phi_mu;
      if (need_first)
        for_feature_axes<IngredientMask>([&](auto axis) {
          features[axis + 1] +=
              (derivatives[axis][mu] * phi_mu + phi_mu * derivatives[axis][mu]) * diagonal;
        });
      if (need_tau)
        for_feature_axes<IngredientMask>([&](auto axis) {
          features[4] += 0.5 * derivatives[axis][mu] * diagonal * derivatives[axis][mu];
        });

      for (std::size_t nu = mu + 1; nu < n; ++nu) {
        const double pair_density = density[mu * n + nu] + density[nu * n + mu];
        features[0] += phi_mu * pair_density * phi[nu];
        if (need_first)
          for_feature_axes<IngredientMask>([&](auto axis) {
            features[axis + 1] +=
                (derivatives[axis][mu] * phi[nu] + phi_mu * derivatives[axis][nu]) * pair_density;
          });
        if (need_tau)
          for_feature_axes<IngredientMask>([&](auto axis) {
            features[4] += 0.5 * derivatives[axis][mu] * pair_density * derivatives[axis][nu];
          });
      }
    }
  }
  return features;
}

// Specialize only the validated ingredient layouts. The runtime instantiation
// preserves all existing internal-mask semantics without duplicating the body.
std::array<double, 5> rks_features(const double* phi,
                                   const std::array<const double*, 3>& derivatives, std::size_t n,
                                   const std::vector<double>& density,
                                   const scf::OccupiedDensityFactor* factor,
                                   unsigned ingredient_mask) {
  switch (ingredient_mask) {
    case 1U:
      return rks_features_impl<1>(phi, derivatives, n, density, factor, ingredient_mask);
    case 7U:
      return rks_features_impl<7>(phi, derivatives, n, density, factor, ingredient_mask);
    case 15U:
      return rks_features_impl<15>(phi, derivatives, n, density, factor, ingredient_mask);
    default:
      return rks_features_impl<-1>(phi, derivatives, n, density, factor, ingredient_mask);
  }
}

void sample_xc_capacity(XcIntegral& result, const std::vector<double>& ao, std::size_t count) {
  auto& record = result.density_diagnostic;
  record.max_tile_points = std::max(record.max_tile_points, count);
  record.owned_numeric_bytes =
      std::max(record.owned_numeric_bytes, runtime::vector_capacities(ao, result.potential));
}

void validate_rks_ao_cache(const AoBasis& basis, const MolecularGrid& grid, const RksAoCache& cache,
                           unsigned order) {
  const std::size_t jets = (order + 1) * (order + 2) * (order + 3) / 6;
  if (cache.order != order || cache.points != grid.point_count() || cache.nao != basis.nao ||
      cache.jets.size() != jets * cache.points * cache.nao)
    throw std::invalid_argument("prepared RKS AO cache does not match basis/grid/order");
}

void validate_rks_gga_feature_cache(const AoBasis& basis, const MolecularGrid& grid,
                                    const RksGgaFeatureCache& cache) {
  if (cache.points != grid.point_count() || cache.nao != basis.nao ||
      cache.points > std::numeric_limits<std::size_t>::max() / 4 ||
      cache.values.size() != 4 * cache.points)
    throw std::invalid_argument("prepared RKS GGA feature cache does not match basis/grid");
}

point::Value evaluate_generated_lda_point(const double rho[2]) {
  point::Value out;
  for (unsigned spin = 0; spin < 2; ++spin)
    if (!std::isfinite(rho[spin]) || rho[spin] < 0.0) {
      out.valid = false;
      return out;
    }
  const double total = rho[0] + rho[1];
  if (!std::isfinite(total)) {
    out.valid = false;
    return out;
  }
  if (total == 0.0) return out;
  const auto raw = generated::lda_xc_pw_polarized_production(rho[0], rho[1]);
  out.energy = raw.energy_density;
  out.rho[0] = raw.feature_derivative[0];
  out.rho[1] = raw.feature_derivative[1];
  out.valid = std::isfinite(out.energy) && std::isfinite(out.rho[0]) && std::isfinite(out.rho[1]);
  return out;
}

point::Value evaluate_generated_pbe_point(const double rho[2], const double gradient[2][3],
                                          double exchange_scale = 1.0,
                                          double correlation_scale = 1.0) {
  point::Value out;
  if (!std::isfinite(exchange_scale) || !std::isfinite(correlation_scale) || exchange_scale < 0.0 ||
      correlation_scale < 0.0) {
    out.valid = false;
    return out;
  }
  for (unsigned spin = 0; spin < 2; ++spin) {
    if (!std::isfinite(rho[spin]) || rho[spin] < 0.0) {
      out.valid = false;
      return out;
    }
    for (unsigned axis = 0; axis < 3; ++axis)
      if (!point::detail::valid_gradient_component(rho[spin], gradient[spin][axis])) {
        out.valid = false;
        return out;
      }
  }
  const double total = rho[0] + rho[1];
  if (!std::isfinite(total)) {
    out.valid = false;
    return out;
  }
  if (total == 0.0) return out;
  const auto raw = generated::pbe_polarized_production(rho[0], rho[1], gradient, exchange_scale,
                                                       correlation_scale);
  out.energy = raw.energy_density;
  out.rho[0] = raw.rho[0];
  out.rho[1] = raw.rho[1];
  for (unsigned spin = 0; spin < 2; ++spin)
    for (unsigned axis = 0; axis < 3; ++axis) out.gradient[spin][axis] = raw.gradient[spin][axis];
  out.valid = std::isfinite(out.energy) && std::isfinite(out.rho[0]) && std::isfinite(out.rho[1]);
  for (unsigned spin = 0; spin < 2; ++spin)
    for (unsigned axis = 0; axis < 3; ++axis)
      out.valid = out.valid && std::isfinite(out.gradient[spin][axis]);
  return out;
}

}  // namespace

std::size_t RksAoCache::numeric_capacity_bytes() const noexcept {
  return runtime::vector_bytes(jets);
}

std::size_t RksGgaFeatureCache::numeric_capacity_bytes() const noexcept {
  return runtime::vector_bytes(values);
}

std::size_t rks_ao_cache_bytes(const AoBasis& basis, const MolecularGrid& grid, unsigned order) {
  if (order > 3 || !basis.nao || !grid.point_count())
    throw std::invalid_argument("invalid prepared RKS AO cache domain");
  const std::size_t jet_count = (order + 1) * (order + 2) * (order + 3) / 6;
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (grid.point_count() > maximum / basis.nao ||
      grid.point_count() * basis.nao > maximum / jet_count ||
      grid.point_count() * basis.nao * jet_count > maximum / sizeof(double))
    throw std::invalid_argument("prepared RKS AO cache size overflow");
  return grid.point_count() * basis.nao * jet_count * sizeof(double);
}

RksAoCache prepare_rks_ao_cache(const AoBasis& basis, const MolecularGrid& grid, unsigned order) {
  const auto bytes = rks_ao_cache_bytes(basis, grid, order);
  RksAoCache cache;
  cache.order = order;
  cache.points = grid.point_count();
  cache.nao = basis.nao;
  cache.jets.resize(bytes / sizeof(double));
  basis.evaluate(grid.points().data(), cache.points, order, 0, cache.nao, cache.jets.data(),
                 cache.jets.size());
  return cache;
}

namespace {
template <class Evaluator>
XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source, unsigned ingredient_mask,
                                   Evaluator&& evaluate, const char* method,
                                   RestrictedSemilocalPointEvaluator restricted = nullptr,
                                   bool allow_panel = true, const RksAoCache* cache = nullptr,
                                   RksGgaFeatureCache* retained_features = nullptr);

template <class Evaluator>
SpinXcIntegral integrate_semilocal_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points, unsigned ingredient_mask,
                                       Evaluator&& evaluate, const char* method);
}  // namespace

XcIntegral integrate_lda_xc_pw_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source) {
#ifdef __EMSCRIPTEN__
  const auto evaluate = [](const double spin_rho[2], const double (&)[2][3], const double*) {
    const double rho = spin_rho[0] + spin_rho[1];
    if (!std::isfinite(rho) || rho < 0.0)
      throw std::domain_error("LDA tail-v1 requires finite nonnegative density");
    SemilocalPointValue value{};
    if (rho == 0.0) return value;
    const auto xc = generated::lda_xc_pw_unpolarized(rho);
    if (!std::isfinite(xc.energy_density) || !std::isfinite(xc.density_derivative))
      throw std::runtime_error("nonfinite generated LDA value");
    value.energy = xc.energy_density;
    value.rho[0] = value.rho[1] = xc.density_derivative;
    return value;
  };
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 1U, evaluate, "LDA",
                                 nullptr, false, nullptr, nullptr);
#endif
  const std::size_t n = basis.nao;
  validate_density_matrix(basis, grid, density, tile_points);

  XcIntegral result;
  result.potential.assign(n * n, 0.0);
  result.points = grid.point_count();
  auto& record = result.density_diagnostic;
  record.npoint = result.points;
  record.ingredient_mask = 1;
  const auto* factor = resolve_density_source(n, density, source, record);
  std::vector<double> ao;
  const auto& points = grid.points();
  const auto& weights = grid.weights();
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    ao.resize(count * n);
    sample_xc_capacity(result, ao, count);
    basis.evaluate(points.data() + 3 * begin, count, 0, 0, n, ao.data(), ao.size());
    for (std::size_t point = 0; point < count; ++point) {
      const double* phi = ao.data() + point * n;
      const double rho = rks_features(phi, {}, n, density, factor, 1U)[0];
      if (!std::isfinite(rho) || rho < 0.0)
        throw std::domain_error("LDA tail-v1 requires finite nonnegative density");
      if (rho == 0.0) continue;
      const auto xc = generated::lda_xc_pw_unpolarized(rho);
      if (!std::isfinite(xc.energy_density) || !std::isfinite(xc.density_derivative))
        throw std::runtime_error("nonfinite generated LDA value");
      const double weight = weights[begin + point];
      result.energy += weight * xc.energy_density;
      result.electrons += weight * rho;
      const double coefficient = weight * xc.density_derivative;
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          result.potential[mu * n + nu] += coefficient * phi[mu] * phi[nu];
    }
  }
  return result;
}

namespace {
/** The same tile traversal, density convention and point evaluator serve both
 * spin functionals. Each quadrature weight is applied once to E and V. */
SpinXcIntegral integrate_spin_xc(const AoBasis& basis, const MolecularGrid& grid,
                                 const std::vector<double>& alpha_density,
                                 const std::vector<double>& beta_density, std::size_t tile_points,
                                 bool pbe, double exchange_scale = 1.0,
                                 double correlation_scale = 1.0) {
#ifdef __EMSCRIPTEN__
  const auto evaluate = [&](const double rho[2], const double (&gradient)[2][3], const double*) {
    const auto xc =
        pbe ? evaluate_generated_pbe_point(rho, gradient, exchange_scale, correlation_scale)
            : evaluate_generated_lda_point(rho);
    if (!xc.valid) throw std::domain_error("invalid or unrepresentable semilocal spin features");
    SemilocalPointValue value{};
    value.energy = xc.energy;
    for (unsigned spin = 0; spin < 2; ++spin) {
      value.rho[spin] = xc.rho[spin];
      if (pbe) std::copy_n(xc.gradient[spin], 3, value.gradient[spin]);
    }
    return value;
  };
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points,
                                 pbe ? 7U : 1U, evaluate, pbe ? "PBE" : "LDA");
#endif
  validate_density_matrix(basis, grid, alpha_density, tile_points);
  validate_density_matrix(basis, grid, beta_density, tile_points);
  const std::size_t n = basis.nao;
  SpinXcIntegral result;
  for (auto& potential : result.potential) potential.assign(n * n, 0.0);
  result.points = grid.point_count();
  std::vector<double> ao;
  const std::vector<double>* densities[2]{&alpha_density, &beta_density};
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    ao.resize((pbe ? 4 : 1) * count * n);
    basis.evaluate(grid.points().data() + 3 * begin, count, pbe ? 1 : 0, 0, n, ao.data(),
                   ao.size());
    for (std::size_t p = 0; p < count; ++p) {
      const double* phi = ao.data() + p * n;
      std::array<const double*, 3> jets{};
      if (pbe)
        for (unsigned k = 0; k < 3; ++k) jets[k] = ao.data() + ((k + 1) * count + p) * n;
      double rho[2]{}, gradient[2][3]{};
      for (unsigned spin = 0; spin < 2; ++spin) {
        const auto features = rks_features(phi, jets, n, *densities[spin], nullptr, pbe ? 7U : 1U);
        rho[spin] = features[0];
        for (unsigned k = 0; k < 3; ++k) gradient[spin][k] = features[k + 1];
      }
      const auto xc =
          pbe ? evaluate_generated_pbe_point(rho, gradient, exchange_scale, correlation_scale)
              : evaluate_generated_lda_point(rho);
      if (!xc.valid) throw std::domain_error("invalid or unrepresentable semilocal spin features");
      const double weight = grid.weights()[begin + p];
      result.energy += weight * xc.energy;
      for (unsigned spin = 0; spin < 2; ++spin) {
        result.electrons[spin] += weight * rho[spin];
        for (std::size_t mu = 0; mu < n; ++mu) {
          for (std::size_t nu = 0; nu < n; ++nu) {
            double value = xc.rho[spin] * phi[mu] * phi[nu];
            if (pbe)
              for (unsigned k = 0; k < 3; ++k)
                value += xc.gradient[spin][k] * (jets[k][mu] * phi[nu] + phi[mu] * jets[k][nu]);
            result.potential[spin][mu * n + nu] += weight * value;
          }
        }
      }
    }
  }
  if (!std::isfinite(result.energy)) throw std::runtime_error("nonfinite spin XC integral");
  return result;
}
}  // namespace

SpinXcIntegral integrate_lda_xc_pw_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points) {
  return integrate_spin_xc(basis, grid, alpha_density, beta_density, tile_points, false);
}

SpinXcIntegral integrate_pbe_uks_scaled(const AoBasis& basis, const MolecularGrid& grid,
                                        const std::vector<double>& alpha_density,
                                        const std::vector<double>& beta_density,
                                        std::size_t tile_points, double exchange_scale,
                                        double correlation_scale) {
  return integrate_spin_xc(basis, grid, alpha_density, beta_density, tile_points, true,
                           exchange_scale, correlation_scale);
}

SpinXcIntegral integrate_pbe_uks(const AoBasis& basis, const MolecularGrid& grid,
                                 const std::vector<double>& alpha_density,
                                 const std::vector<double>& beta_density, std::size_t tile_points) {
  return integrate_pbe_uks_scaled(basis, grid, alpha_density, beta_density, tile_points, 1.0, 1.0);
}

namespace {

bool cartesian_spin_gram_accepted(const double (&gradient)[2][3], double cross_sigma) {
  if (!std::isfinite(cross_sigma)) return false;
  // Check Cauchy in scale-free Cartesian coordinates. Squared tail gradients
  // can be subnormal, where a relative-only check on raw sigma is not valid.
  double scaled[2][3]{};
  for (unsigned spin = 0; spin < 2; ++spin) {
    double scale{};
    for (double component : gradient[spin]) scale = std::max(scale, std::abs(component));
    if (scale)
      for (unsigned axis = 0; axis < 3; ++axis) scaled[spin][axis] = gradient[spin][axis] / scale;
  }
  std::array<double, 3> sigma{};
  generated::sigma(scaled, sigma.data());
  const double bound = std::sqrt(sigma[0]) * std::sqrt(sigma[2]);
  return std::abs(sigma[1]) <= bound * (1.0 + 16.0 * std::numeric_limits<double>::epsilon());
}

std::array<double, 3> validate_gga_interior_point(const double rho[2],
                                                  const double (&gradient)[2][3],
                                                  const char* method) {
  std::array<double, 3> sigma{};
  generated::sigma(gradient, sigma.data());
  const double total = rho[0] + rho[1];
  if (!std::isfinite(total) || total < 1.0e-12 || total > 1.0e12)
    throw std::domain_error(std::string(method) + " requires interior-v1 total density");
  for (unsigned spin = 0; spin < 2; ++spin) {
    const double same_sigma = sigma[spin == 0 ? 0 : 2];
    if (!std::isfinite(rho[spin]) || rho[spin] <= 0.0 || rho[spin] / total < 1.0e-10 ||
        !std::isfinite(same_sigma) || same_sigma <= 0.0)
      throw std::domain_error(std::string(method) + " requires interior-v1 spin density/gradient");
    const double reduced = std::sqrt(same_sigma) / std::pow(rho[spin], 4.0 / 3.0);
    if (!std::isfinite(reduced) || reduced > 1.0e6)
      throw std::domain_error(std::string(method) + " reduced gradient exceeds interior-v1");
    for (double component : gradient[spin])
      if (!std::isfinite(component))
        throw std::domain_error(std::string(method) + " requires finite density gradients");
  }
  if (!cartesian_spin_gram_accepted(gradient, sigma[1]))
    throw std::domain_error(std::string(method) + " spin-gradient Gram matrix is invalid");
  return sigma;
}

std::array<double, 3> validate_b3lyp_production_point(const double rho[2],
                                                      const double (&gradient)[2][3]) {
  std::array<double, 3> sigma{};
  generated::sigma(gradient, sigma.data());
  const double total = rho[0] + rho[1];
  if (!std::isfinite(total) || total < 0.0 || total > 1.0e12)
    throw std::domain_error("B3LYP requires finite nonnegative total density");
  for (unsigned spin = 0; spin < 2; ++spin) {
    const double same_sigma = sigma[spin == 0 ? 0 : 2];
    if (!std::isfinite(rho[spin]) || rho[spin] < 0.0 || !std::isfinite(same_sigma) ||
        same_sigma < 0.0)
      throw std::domain_error("B3LYP requires finite nonnegative spin density/gradient");
    for (double component : gradient[spin])
      if (!std::isfinite(component))
        throw std::domain_error("B3LYP requires finite density gradients");
    if (rho[spin] == 0.0 && same_sigma != 0.0)
      throw std::domain_error("B3LYP zero spin density requires zero same-spin gradient");
  }
  if (!cartesian_spin_gram_accepted(gradient, sigma[1])) {
    char detail[256];
    std::snprintf(detail, sizeof(detail),
                  "B3LYP spin-gradient Gram matrix is invalid: sigma=(%a,%a,%a), bound=%a",
                  sigma[0], sigma[1], sigma[2], std::sqrt(sigma[0]) * std::sqrt(sigma[2]));
    throw std::domain_error(detail);
  }
  return sigma;
}

template <class Raw>
B3GgaPointValue map_gga_point(const Raw& raw, const double (&gradient)[2][3], const char* method) {
  if (!std::isfinite(raw.energy_density))
    throw std::domain_error(std::string("nonfinite generated ") + method + " semilocal energy");
  for (double derivative : raw.feature_derivative)
    if (!std::isfinite(derivative))
      throw std::domain_error(std::string("nonfinite generated ") + method +
                              " semilocal derivative");
  B3GgaPointValue out;
  out.energy = raw.energy_density;
  out.rho[0] = raw.feature_derivative[0];
  out.rho[1] = raw.feature_derivative[1];
  for (unsigned k = 0; k < 3; ++k) {
    out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                         raw.feature_derivative[3] * gradient[1][k];
    out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                         2.0 * raw.feature_derivative[4] * gradient[1][k];
  }
  return out;
}

/** The projected GGA gradient identity requires exact matrix symmetry.
 * Inputs that only pass the public validation tolerance still use pair sums.
 */
std::optional<double> gga_projection_norm(const std::vector<double>& density, std::size_t n) {
  double norm = 0.0;
  for (std::size_t mu = 0; mu < n; ++mu) {
    double row_norm = 0.0;
    for (std::size_t nu = 0; nu < n; ++nu) {
      const double value = density[mu * n + nu];
      if (value != density[nu * n + mu]) return std::nullopt;
      row_norm += std::abs(value);
    }
    norm = std::max(norm, row_norm);
  }
  if (!std::isfinite(norm)) return std::nullopt;
  return norm;
}

/** Keep the scalar tail's sign/zero decision at densities susceptible to
 * cancellation, rather than clamping a physical density after projection.
 */
bool gga_projected_features(const double* phi, const std::array<const double*, 3>& jets,
                            const double* projected, std::size_t n, double density_norm,
                            std::array<double, 5>& features) {
  double phi_norm_squared = 0.0;
  for (std::size_t mu = 0; mu < n; ++mu) {
    features[0] += phi[mu] * projected[mu];
    phi_norm_squared += phi[mu] * phi[mu];
  }
  const double roundoff =
      64.0 * std::numeric_limits<double>::epsilon() * n * density_norm * phi_norm_squared;
  if (!std::isfinite(roundoff) || !std::isfinite(features[0]) ||
      features[0] <= std::max(1e-100, roundoff))
    return false;
  for (unsigned axis = 0; axis < 3; ++axis) {
    for (std::size_t mu = 0; mu < n; ++mu) features[axis + 1] += jets[axis][mu] * projected[mu];
    features[axis + 1] *= 2.0;
  }
  return true;
}

/** For V = Phi^T W + W^T Phi, W contains half the density term and all
 * three gradient terms. Grid weights, including negative ones, apply once.
 */
void write_gga_weighted_jet(double* row, const double* phi,
                            const std::array<const double*, 3>& jets, std::size_t n, double weight,
                            double rho, const double* gradient) {
  const double w_rho = 0.5 * weight * rho;
  const double gx = weight * gradient[0], gy = weight * gradient[1], gz = weight * gradient[2];
  for (std::size_t mu = 0; mu < n; ++mu)
    row[mu] = w_rho * phi[mu] + gx * jets[0][mu] + gy * jets[1][mu] + gz * jets[2][mu];
}

void finish_gga_potential(std::vector<double>& potential, std::size_t n) {
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = mu; nu < n; ++nu) {
      const double value = potential[mu * n + nu] + potential[nu * n + mu];
      potential[mu * n + nu] = potential[nu * n + mu] = value;
    }
}

/** RKS uses the same panel algebra on both hosts; only the BLAS binding
 * differs. Web builds statically bind Eigen via the existing verified LP64
 * provider instead of presenting it as linked OpenBLAS.
 */
class RksGgaGemm {
 public:
  bool prepare() {
#ifdef __EMSCRIPTEN__
    tensor::cpu::CpuLinearAlgebraBackend backend;
    std::string error;
    if (tensor::cpu::prepare_lp64_runtime_backend(backend, error) !=
        tensor::cpu::Lp64BackendStatus::success)
      return false;
    wasm_.emplace(tensor::cpu::bind_gemm(backend));
    return true;
#else
    return tensor::resolve_cpu_linalg_provider({}) == tensor::CpuLinalgProvider::openblas;
#endif
  }

  void operator()(char transpose_left, std::size_t rows, std::size_t columns, std::size_t inner,
                  const double* left, const double* right, double* result, double beta) const {
#ifdef __EMSCRIPTEN__
    constexpr int row_major = 101, no_transpose = 111, transpose = 112;
    const bool transposed = transpose_left == 'T';
    (*wasm_)(row_major, transposed ? transpose : no_transpose, no_transpose, rows, columns, inner,
             1.0, left, transposed ? rows : inner, right, columns, beta, result, columns);
#else
    tensor::cpu_gemm(transpose_left, 'N', rows, columns, inner, left, right, result, 1.0, beta);
#endif
  }

 private:
#ifdef __EMSCRIPTEN__
  std::optional<tensor::cpu::GemmBinding> wasm_;
#endif
};

template <class Evaluator>
XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source, unsigned ingredient_mask,
                                   Evaluator&& evaluate, const char* method,
                                   RestrictedSemilocalPointEvaluator restricted, bool allow_panel,
                                   const RksAoCache* cache,
                                   RksGgaFeatureCache* retained_features) try {
  const std::size_t n = basis.nao;
  validate_density_matrix(basis, grid, density, tile_points);
  const bool need_first = (ingredient_mask & 14U) != 0;
  const bool need_tau = (ingredient_mask & 8U) != 0;
  if (cache) validate_rks_ao_cache(basis, grid, *cache, need_first ? 1U : 0U);

  XcIntegral result;
  result.potential.assign(n * n, 0.0);
  result.points = grid.point_count();
  if (retained_features) {
    if (result.points > std::numeric_limits<std::size_t>::max() / 4)
      throw std::invalid_argument("RKS GGA feature cache size overflow");
    retained_features->points = result.points;
    retained_features->nao = n;
    retained_features->values.assign(4 * result.points, 0.0);
  }
  auto& record = result.density_diagnostic;
  record.npoint = result.points;
  record.ingredient_mask = ingredient_mask;
  const auto* factor = resolve_density_source(n, density, source, record);
  std::vector<double> ao;
  RksGgaGemm gemm;
  std::vector<double> panel;
  std::optional<double> projection_norm;
  const auto panel_bytes =
      ingredient_mask == 7U ? gga_panel_bytes(n, std::min(tile_points, result.points), 1) : 0;
  if (allow_panel && panel_bytes && gemm.prepare()) {
    // Retry from an empty potential if caller or GEMM packing storage fails.
    panel.resize(panel_bytes / sizeof(double));
    if (!factor) projection_norm = gga_projection_norm(density, n);
  } else
    allow_panel = false;
  runtime::df_progress::Scope trace("cpu_rks_semilocal_xc");
  std::size_t field_points = 0;
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const std::size_t tile_count = (result.points + tile_points - 1) / tile_points;
  const std::size_t tile_ao_bytes =
      cache ? 0
            : host_xc_ao_tile_elements(n, std::min(tile_points, result.points),
                                       need_first ? 1U : 0U) *
                  sizeof(double);
  const std::size_t per_thread_bytes =
      tile_ao_bytes + (allow_panel ? panel_bytes : 0) + n * n * sizeof(double);
  const unsigned mem_cap =
      per_thread_bytes > 0
          ? static_cast<unsigned>(std::max<std::size_t>(1, (24U << 20) / per_thread_bytes))
          : 8U;
  const unsigned nthreads = runtime::web_threads::worker_count(tile_count, mem_cap);
  if (nthreads > 1U) {
    struct LocalAccum {
      double energy{};
      double electrons{};
      std::size_t field_points{};
      std::vector<double> potential;
    };
    std::vector<LocalAccum> locals(nthreads);
    for (auto& local : locals) local.potential.assign(n * n, 0.0);
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned total_workers) {
      std::vector<double> local_ao;
      std::vector<double> local_panel;
      if (allow_panel && panel_bytes) local_panel.resize(panel_bytes / sizeof(double));
      auto& acc = locals[tid];
      for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
        const std::size_t begin = tile_idx * tile_points;
        const std::size_t count = std::min(tile_points, result.points - begin);
        const double* phi_tile = nullptr;
        if (cache) {
          phi_tile = cache->jets.data() + begin * n;
        } else {
          local_ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
          basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n,
                         local_ao.data(), local_ao.size());
          phi_tile = local_ao.data();
        }
        if (projection_norm && !local_panel.empty())
          gemm('N', count, n, n, phi_tile, density.data(), local_panel.data(), 0.0);
        for (std::size_t point = 0; point < count; ++point) {
          const double* phi = phi_tile + point * n;
          std::array<const double*, 3> jets{};
          if (need_first)
            for (unsigned k = 0; k < 3; ++k)
              jets[k] = cache ? cache->jets.data() + ((k + 1) * cache->points + begin + point) * n
                              : local_ao.data() + ((k + 1) * count + point) * n;
          std::array<double, 5> total{};
          if (projection_norm && !local_panel.empty() &&
              gga_projected_features(phi, jets, local_panel.data() + point * n, n, *projection_norm,
                                     total))
            ++acc.field_points;
          else
            total = rks_features(phi, jets, n, density, factor, ingredient_mask);
          if (retained_features) {
            std::copy_n(total.begin(), 4, retained_features->values.begin() + 4 * (begin + point));
          }
          double energy{};
          double rho_coefficient{};
          double kinetic_coefficient{};
          double gradient_coefficient[3]{};
          if (restricted) {
            const double gradient[3]{need_first ? total[1] : 0.0, need_first ? total[2] : 0.0,
                                     need_first ? total[3] : 0.0};
            const auto xc = restricted(total[0], gradient, need_tau ? total[4] : 0.0);
            energy = xc.energy;
            rho_coefficient = xc.rho;
            kinetic_coefficient = need_tau ? xc.kinetic : 0.0;
            if (need_first)
              for (unsigned axis = 0; axis < 3; ++axis)
                gradient_coefficient[axis] = xc.gradient[axis];
          } else {
            const double rho[2]{0.5 * total[0], 0.5 * total[0]};
            double gradient[2][3]{};
            if (need_first)
              for (unsigned axis = 0; axis < 3; ++axis)
                gradient[0][axis] = gradient[1][axis] = 0.5 * total[axis + 1];
            const double tau[2]{need_tau ? 0.5 * total[4] : 0.0, need_tau ? 0.5 * total[4] : 0.0};
            const auto xc = evaluate(rho, gradient, tau);
            energy = xc.energy;
            rho_coefficient = 0.5 * (xc.rho[0] + xc.rho[1]);
            kinetic_coefficient = need_tau ? 0.5 * (xc.kinetic[0] + xc.kinetic[1]) : 0.0;
            if (need_first)
              for (unsigned axis = 0; axis < 3; ++axis)
                gradient_coefficient[axis] = 0.5 * (xc.gradient[0][axis] + xc.gradient[1][axis]);
          }
          const double weight = grid.weights()[begin + point];
          acc.energy += weight * energy;
          acc.electrons += weight * total[0];
          if (!local_panel.empty()) {
            write_gga_weighted_jet(local_panel.data() + point * n, phi, jets, n, weight,
                                   rho_coefficient, gradient_coefficient);
            continue;
          }
          for (std::size_t mu = 0; mu < n; ++mu)
            for (std::size_t nu = 0; nu < n; ++nu) {
              double value = rho_coefficient * phi[mu] * phi[nu];
              if (need_first)
                for (unsigned k = 0; k < 3; ++k) {
                  value +=
                      gradient_coefficient[k] * (jets[k][mu] * phi[nu] + phi[mu] * jets[k][nu]);
                  if (need_tau) value += kinetic_coefficient * jets[k][mu] * jets[k][nu];
                }
              acc.potential[mu * n + nu] += weight * value;
            }
        }
        if (!local_panel.empty())
          gemm('T', n, n, count, phi_tile, local_panel.data(), acc.potential.data(), 1.0);
      }
    });
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      result.energy += locals[tid].energy;
      result.electrons += locals[tid].electrons;
      field_points += locals[tid].field_points;
      for (std::size_t idx = 0; idx < n * n; ++idx)
        result.potential[idx] += locals[tid].potential[idx];
    }
    if (!panel.empty()) finish_gga_potential(result.potential, n);
    trace.number("grid_points", result.points);
    trace.number("potential_panel_points", panel.empty() ? 0 : result.points);
    trace.number("field_panel_points", field_points);
    if (!std::isfinite(result.energy))
      throw std::runtime_error(std::string("nonfinite ") + method + " RKS semilocal energy");
    return result;
  }
#endif
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    const double* phi_tile = nullptr;
    if (cache) {
      phi_tile = cache->jets.data() + begin * n;
    } else {
      ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
      sample_xc_capacity(result, ao, count);
      basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n, ao.data(),
                     ao.size());
      phi_tile = ao.data();
    }
    if (!panel.empty())
      record.owned_numeric_bytes = std::max(
          record.owned_numeric_bytes, runtime::vector_capacities(ao, panel, result.potential));
    if (projection_norm) gemm('N', count, n, n, phi_tile, density.data(), panel.data(), 0.0);
    for (std::size_t point = 0; point < count; ++point) {
      const double* phi = phi_tile + point * n;
      std::array<const double*, 3> jets{};
      if (need_first)
        for (unsigned k = 0; k < 3; ++k)
          jets[k] = cache ? cache->jets.data() + ((k + 1) * cache->points + begin + point) * n
                          : ao.data() + ((k + 1) * count + point) * n;
      std::array<double, 5> total{};
      if (projection_norm &&
          gga_projected_features(phi, jets, panel.data() + point * n, n, *projection_norm, total))
        ++field_points;
      else
        total = rks_features(phi, jets, n, density, factor, ingredient_mask);
      if (retained_features) {
        std::copy_n(total.begin(), 4, retained_features->values.begin() + 4 * (begin + point));
      }
      double energy{};
      double rho_coefficient{};
      double kinetic_coefficient{};
      double gradient_coefficient[3]{};
      if (restricted) {
        const double gradient[3]{need_first ? total[1] : 0.0, need_first ? total[2] : 0.0,
                                 need_first ? total[3] : 0.0};
        const auto xc = restricted(total[0], gradient, need_tau ? total[4] : 0.0);
        energy = xc.energy;
        rho_coefficient = xc.rho;
        kinetic_coefficient = need_tau ? xc.kinetic : 0.0;
        if (need_first)
          for (unsigned axis = 0; axis < 3; ++axis) gradient_coefficient[axis] = xc.gradient[axis];
      } else {
        const double rho[2]{0.5 * total[0], 0.5 * total[0]};
        double gradient[2][3]{};
        if (need_first)
          for (unsigned axis = 0; axis < 3; ++axis)
            gradient[0][axis] = gradient[1][axis] = 0.5 * total[axis + 1];
        const double tau[2]{need_tau ? 0.5 * total[4] : 0.0, need_tau ? 0.5 * total[4] : 0.0};
        const auto xc = evaluate(rho, gradient, tau);
        energy = xc.energy;
        rho_coefficient = 0.5 * (xc.rho[0] + xc.rho[1]);
        kinetic_coefficient = need_tau ? 0.5 * (xc.kinetic[0] + xc.kinetic[1]) : 0.0;
        if (need_first)
          for (unsigned axis = 0; axis < 3; ++axis)
            gradient_coefficient[axis] = 0.5 * (xc.gradient[0][axis] + xc.gradient[1][axis]);
      }
      const double weight = grid.weights()[begin + point];
      result.energy += weight * energy;
      result.electrons += weight * total[0];

      if (!panel.empty()) {
        // Phi D has already been consumed for this row, so W can overwrite it.
        write_gga_weighted_jet(panel.data() + point * n, phi, jets, n, weight, rho_coefficient,
                               gradient_coefficient);
        continue;
      }
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          double value = rho_coefficient * phi[mu] * phi[nu];
          if (need_first)
            for (unsigned k = 0; k < 3; ++k) {
              value += gradient_coefficient[k] * (jets[k][mu] * phi[nu] + phi[mu] * jets[k][nu]);
              if (need_tau) value += kinetic_coefficient * jets[k][mu] * jets[k][nu];
            }
          result.potential[mu * n + nu] += weight * value;
        }
    }
    if (!panel.empty())
      gemm('T', n, n, count, phi_tile, panel.data(), result.potential.data(), 1.0);
  }
  if (!panel.empty()) finish_gga_potential(result.potential, n);
  trace.number("grid_points", result.points);
  trace.number("potential_panel_points", panel.empty() ? 0 : result.points);
  trace.number("field_panel_points", field_points);
  if (!std::isfinite(result.energy))
    throw std::runtime_error(std::string("nonfinite ") + method + " RKS semilocal energy");
  return result;
} catch (const std::bad_alloc&) {
  if (!allow_panel) throw;
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, ingredient_mask,
                                 std::forward<Evaluator>(evaluate), method, restricted, false,
                                 cache, retained_features);
}

template <class Evaluator>
SpinXcIntegral integrate_semilocal_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points, unsigned ingredient_mask,
                                       Evaluator&& evaluate, const char* method) {
  validate_density_matrix(basis, grid, alpha_density, tile_points);
  validate_density_matrix(basis, grid, beta_density, tile_points);
  const bool need_first = (ingredient_mask & 14U) != 0;
  const bool need_tau = (ingredient_mask & 8U) != 0;
  const std::size_t n = basis.nao;
  SpinXcIntegral result;
  for (auto& potential : result.potential) potential.assign(n * n, 0.0);
  result.points = grid.point_count();
  std::vector<double> ao;
  std::vector<double> weighted;
  const std::size_t max_points = std::min(tile_points, result.points);
  const auto panel_bytes = ingredient_mask == 7U ? gga_panel_bytes(n, max_points, 2) : 0;
  // Optional GGA workspace: two weighted AO panels, never a full grid cache.
  // Keep the scalar path for small tiles, other ingredient sets, and builds
  // without BLAS. Allocation failure changes only the contraction schedule.
  if (panel_bytes &&
      tensor::resolve_cpu_linalg_provider({}) == tensor::CpuLinalgProvider::openblas) {
    try {
      weighted.resize(panel_bytes / sizeof(double));
    } catch (const std::bad_alloc&) {
      // No panel means the scalar quadrature remains the complete provider.
    }
  }
  const std::vector<double>* densities[2]{&alpha_density, &beta_density};
  std::array<std::optional<double>, 2> projection_norm{};
  if (!weighted.empty())
    for (unsigned spin = 0; spin < 2; ++spin)
      projection_norm[spin] = gga_projection_norm(*densities[spin], n);
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const std::size_t uks_tile_count = (result.points + tile_points - 1) / tile_points;
  const std::size_t uks_ao_bytes =
      host_xc_ao_tile_elements(n, max_points, need_first ? 1U : 0U) * sizeof(double);
  const std::size_t uks_thread_bytes = uks_ao_bytes + 2 * n * n * sizeof(double);
  const unsigned uks_cap =
      uks_thread_bytes > 0
          ? static_cast<unsigned>(std::max<std::size_t>(1, (24U << 20) / uks_thread_bytes))
          : 8U;
  const unsigned uks_threads =
      weighted.empty() ? runtime::web_threads::worker_count(uks_tile_count, uks_cap) : 1U;
  if (uks_threads > 1U) {
    struct LocalUks {
      double energy{};
      std::array<double, 2> electrons{};
      std::array<std::vector<double>, 2> potential;
    };
    std::vector<LocalUks> locals(uks_threads);
    for (auto& local : locals)
      for (auto& pot : local.potential) pot.assign(n * n, 0.0);
    runtime::web_threads::run_parallel(uks_threads, [&](unsigned tid, unsigned total_workers) {
      std::vector<double> local_ao;
      auto& acc = locals[tid];
      for (std::size_t tile_idx = tid; tile_idx < uks_tile_count; tile_idx += total_workers) {
        const std::size_t begin = tile_idx * tile_points;
        const std::size_t count = std::min(tile_points, result.points - begin);
        local_ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
        basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n,
                       local_ao.data(), local_ao.size());
        for (std::size_t point = 0; point < count; ++point) {
          const double* phi = local_ao.data() + point * n;
          std::array<const double*, 3> jets{};
          if (need_first)
            for (unsigned k = 0; k < 3; ++k)
              jets[k] = local_ao.data() + ((k + 1) * count + point) * n;
          double rho[2]{}, gradient[2][3]{}, tau[2]{};
          for (unsigned spin = 0; spin < 2; ++spin) {
            const auto features =
                rks_features(phi, jets, n, *densities[spin], nullptr, ingredient_mask);
            rho[spin] = features[0];
            if (need_first)
              for (unsigned k = 0; k < 3; ++k) gradient[spin][k] = features[k + 1];
            if (need_tau) tau[spin] = features[4];
          }
          const auto xc = evaluate(rho, gradient, tau);
          const double weight = grid.weights()[begin + point];
          acc.energy += weight * xc.energy;
          for (unsigned spin = 0; spin < 2; ++spin) {
            acc.electrons[spin] += weight * rho[spin];
            for (std::size_t mu = 0; mu < n; ++mu)
              for (std::size_t nu = 0; nu < n; ++nu) {
                double value = xc.rho[spin] * phi[mu] * phi[nu];
                if (need_first)
                  for (unsigned k = 0; k < 3; ++k) {
                    value += xc.gradient[spin][k] * (jets[k][mu] * phi[nu] + phi[mu] * jets[k][nu]);
                    if (need_tau) value += xc.kinetic[spin] * jets[k][mu] * jets[k][nu];
                  }
                acc.potential[spin][mu * n + nu] += weight * value;
              }
          }
        }
      }
    });
    for (unsigned tid = 0; tid < uks_threads; ++tid) {
      result.energy += locals[tid].energy;
      for (unsigned spin = 0; spin < 2; ++spin) {
        result.electrons[spin] += locals[tid].electrons[spin];
        for (std::size_t idx = 0; idx < n * n; ++idx)
          result.potential[spin][idx] += locals[tid].potential[spin][idx];
      }
    }
    if (!std::isfinite(result.energy))
      throw std::runtime_error(std::string("nonfinite ") + method + " UKS semilocal energy");
    return result;
  }
#endif
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
    basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n, ao.data(),
                   ao.size());
    // Before a point is evaluated its workspace row holds Phi D; afterward
    // it holds the weighted AO jet for that point's potential contribution.
    for (unsigned spin = 0; spin < 2; ++spin)
      if (projection_norm[spin])
        tensor::cpu_gemm('N', 'N', count, n, n, ao.data(), densities[spin]->data(),
                         weighted.data() + spin * count * n);
    for (std::size_t point = 0; point < count; ++point) {
      const double* phi = ao.data() + point * n;
      std::array<const double*, 3> jets{};
      if (need_first)
        for (unsigned k = 0; k < 3; ++k) jets[k] = ao.data() + ((k + 1) * count + point) * n;
      double rho[2]{}, gradient[2][3]{}, tau[2]{};
      for (unsigned spin = 0; spin < 2; ++spin) {
        std::array<double, 5> features{};
        if (!projection_norm[spin] ||
            !gga_projected_features(phi, jets, weighted.data() + (spin * count + point) * n, n,
                                    *projection_norm[spin], features))
          features = rks_features(phi, jets, n, *densities[spin], nullptr, ingredient_mask);
        rho[spin] = features[0];
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) gradient[spin][k] = features[k + 1];
        if (need_tau) tau[spin] = features[4];
      }
      const auto xc = evaluate(rho, gradient, tau);
      const double weight = grid.weights()[begin + point];
      result.energy += weight * xc.energy;
      for (unsigned spin = 0; spin < 2; ++spin) {
        result.electrons[spin] += weight * rho[spin];
        if (!weighted.empty()) {
          write_gga_weighted_jet(weighted.data() + (spin * count + point) * n, phi, jets, n, weight,
                                 xc.rho[spin], xc.gradient[spin]);
          continue;
        }
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu) {
            double value = xc.rho[spin] * phi[mu] * phi[nu];
            if (need_first)
              for (unsigned k = 0; k < 3; ++k) {
                value += xc.gradient[spin][k] * (jets[k][mu] * phi[nu] + phi[mu] * jets[k][nu]);
                if (need_tau) value += xc.kinetic[spin] * jets[k][mu] * jets[k][nu];
              }
            result.potential[spin][mu * n + nu] += weight * value;
          }
      }
    }
    if (!weighted.empty())
      for (unsigned spin = 0; spin < 2; ++spin)
        tensor::cpu_gemm('T', 'N', n, n, count, ao.data(), weighted.data() + spin * count * n,
                         result.potential[spin].data(), 1.0, 1.0);
    runtime::sample_cpu_capacity(
        runtime::vector_capacities(ao, weighted, result.potential[0], result.potential[1]));
  }
  if (!weighted.empty())
    for (auto& potential : result.potential) finish_gga_potential(potential, n);
  if (!std::isfinite(result.energy))
    throw std::runtime_error(std::string("nonfinite ") + method + " UKS semilocal energy");
  return result;
}

}  // namespace

void validate_semilocal_point_program(const SemilocalPointProgram& program) {
  if (!program.identifier || !*program.identifier || !program.expression_identity ||
      !*program.expression_identity || !program.evaluate)
    throw std::invalid_argument("semilocal point program requires complete identity and evaluator");
  if (program.ingredient_mask != 1U && program.ingredient_mask != 7U &&
      program.ingredient_mask != 15U)
    throw std::invalid_argument("semilocal point program has unsupported ingredient mask");
  if (program.domain_version == 0U)
    throw std::invalid_argument("semilocal point program requires a domain version");
}

void validate_semilocal_point_program(const RestrictedSemilocalPointProgram& program) {
  if (!program.identifier || !*program.identifier || !program.expression_identity ||
      !*program.expression_identity || !program.evaluate)
    throw std::invalid_argument(
        "restricted semilocal point program requires identity and evaluator");
  if (program.ingredient_mask != 1U && program.ingredient_mask != 7U &&
      program.ingredient_mask != 15U)
    throw std::invalid_argument("restricted semilocal point program has unsupported ingredients");
  if (program.domain_version == 0U)
    throw std::invalid_argument("restricted semilocal point program requires a domain version");
}

XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   const SemilocalPointProgram& program, std::size_t tile_points,
                                   XcDensitySource source) {
  validate_semilocal_point_program(program);
  if (program.domain_version == 5U)
    throw std::invalid_argument("density-work RKS requires an explicit restricted point program");
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, program.ingredient_mask,
                                 program.evaluate, program.identifier);
}

XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   const RestrictedSemilocalPointProgram& program,
                                   std::size_t tile_points, XcDensitySource source) {
  validate_semilocal_point_program(program);
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, program.ingredient_mask,
                                 static_cast<SemilocalPointEvaluator>(nullptr), program.identifier,
                                 program.evaluate);
}

SpinXcIntegral integrate_semilocal_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       const SemilocalPointProgram& program,
                                       std::size_t tile_points) {
  validate_semilocal_point_program(program);
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points,
                                 program.ingredient_mask, program.evaluate, program.identifier);
}

B3lypPointValue evaluate_b3lyp_point(const double rho[2], const double (&gradient)[2][3]) {
  const auto sigma = validate_b3lyp_production_point(rho, gradient);
  return map_gga_point(generated::b3lyp_polarized(rho[0], rho[1], sigma[0], sigma[1], sigma[2]),
                       gradient, "B3LYP");
}

CamB3lypPointValue evaluate_cam_b3lyp_point(const double rho[2], const double (&gradient)[2][3]) {
  const auto sigma = validate_gga_interior_point(rho, gradient, "CAM-B3LYP");
  constexpr double pi = 3.141592653589793238462643383279502884;
  constexpr double beta_b88 = 0.0042;
  constexpr double gamma_b88 = 6.0;
  const double cx = 0.375 * std::pow(3.0 / pi, 1.0 / 3.0) * std::pow(4.0, 2.0 / 3.0);
  for (unsigned spin = 0; spin < 2; ++spin) {
    const double same_sigma = sigma[spin == 0 ? 0 : 2];
    const double x2 = same_sigma * std::pow(rho[spin], -8.0 / 3.0);
    const double x = std::sqrt(x2);
    const double enhancement =
        1.0 + beta_b88 / cx * x2 / (1.0 + gamma_b88 * beta_b88 * x * std::asinh(x));
    const double k_gga = std::sqrt(9.0 * pi / (2.0 * cx * enhancement)) * std::cbrt(rho[spin]);
    if (!std::isfinite(k_gga) || generated::kCamB3lypOmega / (2.0 * k_gga) >= 1.35)
      throw std::domain_error("CAM-B3LYP ITYH attenuation exceeds rsh-interior-v1");
  }
  return map_gga_point(generated::cam_b3lyp_polarized(rho[0], rho[1], sigma[0], sigma[1], sigma[2]),
                       gradient, "CAM-B3LYP");
}

Pw91PointValue evaluate_pw91_point(const double rho[2], const double (&gradient)[2][3]) {
  const auto sigma = validate_gga_interior_point(rho, gradient, "PW91");
  return map_gga_point(generated::pw91_polarized(rho[0], rho[1], sigma[0], sigma[1], sigma[2]),
                       gradient, "PW91");
}

namespace {
SemilocalPointValue evaluate_b3lyp_semilocal(const double rho[2], const double (&gradient)[2][3],
                                             const double[2]) {
  return evaluate_b3lyp_point(rho, gradient);
}
SemilocalPointValue evaluate_cam_b3lyp_semilocal(const double rho[2],
                                                 const double (&gradient)[2][3], const double[2]) {
  return evaluate_cam_b3lyp_point(rho, gradient);
}
SemilocalPointValue evaluate_pw91_semilocal(const double rho[2], const double (&gradient)[2][3],
                                            const double[2]) {
  return evaluate_pw91_point(rho, gradient);
}
}  // namespace

XcIntegral integrate_b3lyp_rks(const AoBasis& basis, const MolecularGrid& grid,
                               const std::vector<double>& density, std::size_t tile_points,
                               XcDensitySource source) {
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 7U,
                                 evaluate_b3lyp_semilocal, "B3LYP");
}

SpinXcIntegral integrate_b3lyp_uks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& alpha_density,
                                   const std::vector<double>& beta_density,
                                   std::size_t tile_points) {
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points, 7U,
                                 evaluate_b3lyp_semilocal, "B3LYP");
}

XcIntegral integrate_cam_b3lyp_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source) {
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 7U,
                                 evaluate_cam_b3lyp_semilocal, "CAM-B3LYP");
}

SpinXcIntegral integrate_cam_b3lyp_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points) {
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points, 7U,
                                 evaluate_cam_b3lyp_semilocal, "CAM-B3LYP");
}

XcIntegral integrate_pw91_rks(const AoBasis& basis, const MolecularGrid& grid,
                              const std::vector<double>& density, std::size_t tile_points,
                              XcDensitySource source) {
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 7U,
                                 evaluate_pw91_semilocal, "PW91");
}

SpinXcIntegral integrate_pw91_uks(const AoBasis& basis, const MolecularGrid& grid,
                                  const std::vector<double>& alpha_density,
                                  const std::vector<double>& beta_density,
                                  std::size_t tile_points) {
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points, 7U,
                                 evaluate_pw91_semilocal, "PW91");
}

Wb97mvPointValue evaluate_wb97mv_point(const double rho[2], const double (&gradient)[2][3],
                                       const double tau[2]) {
  for (unsigned spin = 0; spin < 2; ++spin) {
    if (!std::isfinite(rho[spin]) || !std::isfinite(tau[spin]) || rho[spin] < 0.0 ||
        tau[spin] < 0.0)
      throw std::domain_error("omegaB97M-V requires finite nonnegative rho/tau");
    for (double component : gradient[spin])
      if (!std::isfinite(component))
        throw std::domain_error("omegaB97M-V requires finite density gradients");
  }

  // Reproduce the pinned Libxc 7.0.0 work_mgga input policy before entering
  // the Maple-generated functional. This is an audited definition-domain
  // continuation, not a GenerativeQC density clip: total density below the functional
  // threshold is zeroed, while surviving spin features use Libxc's floors.
  const double total_density = rho[0] + rho[1];
  if (total_density < generated::kWb97mvDensityThreshold) return {};

  double sigma[3]{};
  generated::sigma(gradient, sigma);
  double work_rho[2]{
      std::max(generated::kWb97mvDensityThreshold, rho[0]),
      std::max(generated::kWb97mvDensityThreshold, rho[1]),
  };
  const double sigma_floor = generated::kWb97mvSigmaThreshold * generated::kWb97mvSigmaThreshold;
  double work_sigma[3]{
      std::max(sigma_floor, sigma[0]),
      sigma[1],
      std::max(sigma_floor, sigma[2]),
  };
  const double sigma_average = 0.5 * (work_sigma[0] + work_sigma[2]);
  work_sigma[1] = std::clamp(work_sigma[1], -sigma_average, sigma_average);
  double work_tau[2]{
      std::max(generated::kWb97mvTauThreshold, tau[0]),
      std::max(generated::kWb97mvTauThreshold, tau[1]),
  };
  const auto raw =
      generated::wb97mv_polarized(work_rho[0], work_rho[1], work_sigma[0], work_sigma[1],
                                  work_sigma[2], work_tau[0], work_tau[1]);
  if (!std::isfinite(raw.energy_density))
    throw std::domain_error("omegaB97M-V production semilocal energy is nonfinite");
  for (double derivative : raw.feature_derivative)
    if (!std::isfinite(derivative))
      throw std::domain_error("omegaB97M-V production semilocal derivative is nonfinite");

  Wb97mvPointValue out;
  out.energy = raw.energy_density;
  out.rho[0] = raw.feature_derivative[0];
  out.rho[1] = raw.feature_derivative[1];
  for (unsigned k = 0; k < 3; ++k) {
    out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                         raw.feature_derivative[3] * gradient[1][k];
    out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                         2.0 * raw.feature_derivative[4] * gradient[1][k];
  }
  out.kinetic[0] = 0.5 * raw.feature_derivative[5];
  out.kinetic[1] = 0.5 * raw.feature_derivative[6];
  return out;
}

Wb97mvPointValue evaluate_gqc_rxn3c_point(const double rho[2], const double (&gradient)[2][3],
                                          const double tau[2]) {
  for (unsigned spin = 0; spin < 2; ++spin) {
    if (!std::isfinite(rho[spin]) || !std::isfinite(tau[spin]) || rho[spin] < 0.0 ||
        tau[spin] < 0.0)
      throw std::domain_error("GQC-Rxn-3c requires finite nonnegative rho/tau");
    for (double component : gradient[spin])
      if (!std::isfinite(component))
        throw std::domain_error("GQC-Rxn-3c requires finite density gradients");
  }
  const double total_density = rho[0] + rho[1];
  if (total_density < generated::kGqcRxn3cDensityThreshold) return {};

  double sigma[3]{};
  generated::sigma(gradient, sigma);
  double work_rho[2]{
      std::max(generated::kGqcRxn3cDensityThreshold, rho[0]),
      std::max(generated::kGqcRxn3cDensityThreshold, rho[1]),
  };
  const double sigma_floor =
      generated::kGqcRxn3cSigmaThreshold * generated::kGqcRxn3cSigmaThreshold;
  double work_sigma[3]{
      std::max(sigma_floor, sigma[0]),
      sigma[1],
      std::max(sigma_floor, sigma[2]),
  };
  const double sigma_average = 0.5 * (work_sigma[0] + work_sigma[2]);
  work_sigma[1] = std::clamp(work_sigma[1], -sigma_average, sigma_average);
  double work_tau[2]{
      std::max(generated::kGqcRxn3cTauThreshold, tau[0]),
      std::max(generated::kGqcRxn3cTauThreshold, tau[1]),
  };
  const auto raw =
      generated::gqc_rxn3c_polarized(work_rho[0], work_rho[1], work_sigma[0], work_sigma[1],
                                     work_sigma[2], work_tau[0], work_tau[1]);
  if (!std::isfinite(raw.energy_density))
    throw std::domain_error("GQC-Rxn-3c production semilocal energy is nonfinite");
  for (double derivative : raw.feature_derivative)
    if (!std::isfinite(derivative))
      throw std::domain_error("GQC-Rxn-3c production semilocal derivative is nonfinite");

  Wb97mvPointValue out;
  out.energy = raw.energy_density;
  out.rho[0] = raw.feature_derivative[0];
  out.rho[1] = raw.feature_derivative[1];
  for (unsigned k = 0; k < 3; ++k) {
    out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                         raw.feature_derivative[3] * gradient[1][k];
    out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                         2.0 * raw.feature_derivative[4] * gradient[1][k];
  }
  out.kinetic[0] = 0.5 * raw.feature_derivative[5];
  out.kinetic[1] = 0.5 * raw.feature_derivative[6];
  return out;
}

R2scanPointValue evaluate_r2scan_point(const double rho[2], const double (&gradient)[2][3],
                                       const double tau[2]) {
  for (unsigned spin = 0; spin < 2; ++spin) {
    if (!std::isfinite(rho[spin]) || !std::isfinite(tau[spin]) || rho[spin] < 0.0 ||
        tau[spin] < 0.0)
      throw std::domain_error("r2SCAN requires finite nonnegative rho/tau");
    for (double component : gradient[spin])
      if (!std::isfinite(component))
        throw std::domain_error("r2SCAN requires finite density gradients");
  }
  const double total_density = rho[0] + rho[1];
  constexpr double tail_low = 1.0e-56;
  constexpr double tail_high = 1.0e-52;
  if (total_density <= tail_low) return {};

  double sigma[3]{};
  generated::sigma(gradient, sigma);
  auto raw =
      generated::r2scan_polarized(rho[0], rho[1], sigma[0], sigma[1], sigma[2], tau[0], tau[1]);
  if (!std::isfinite(raw.energy_density)) {
    char detail[512];
    std::snprintf(detail, sizeof(detail),
                  "r2SCAN nonfinite energy: rho=%.17e,%.17e tau=%.17e,%.17e "
                  "sigma=%.17e,%.17e,%.17e",
                  rho[0], rho[1], tau[0], tau[1], sigma[0], sigma[1], sigma[2]);
    throw std::domain_error(detail);
  }
  for (double derivative : raw.feature_derivative)
    if (!std::isfinite(derivative)) {
      char detail[512];
      std::snprintf(detail, sizeof(detail),
                    "r2SCAN nonfinite derivative: rho=%.17e,%.17e tau=%.17e,%.17e "
                    "sigma=%.17e,%.17e,%.17e",
                    rho[0], rho[1], tau[0], tau[1], sigma[0], sigma[1], sigma[2]);
      throw std::domain_error(detail);
    }
  if (total_density < tail_high) {
    point::detail::apply_r2scan_tail(total_density, raw.energy_density, raw.feature_derivative);
  }

  R2scanPointValue out;
  out.energy = raw.energy_density;
  out.rho[0] = raw.feature_derivative[0];
  out.rho[1] = raw.feature_derivative[1];
  for (unsigned k = 0; k < 3; ++k) {
    out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                         raw.feature_derivative[3] * gradient[1][k];
    out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                         2.0 * raw.feature_derivative[4] * gradient[1][k];
  }
  // tau_s = 1/2 sum_mn D_s,mn grad(phi_m).grad(phi_n).
  out.kinetic[0] = 0.5 * raw.feature_derivative[5];
  out.kinetic[1] = 0.5 * raw.feature_derivative[6];
  return out;
}

XcIntegral integrate_wb97mv_rks(const AoBasis& basis, const MolecularGrid& grid,
                                const std::vector<double>& density, std::size_t tile_points,
                                XcDensitySource source) {
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 15U,
                                 evaluate_wb97mv_point, "omegaB97M-V");
}

SpinXcIntegral integrate_wb97mv_uks(const AoBasis& basis, const MolecularGrid& grid,
                                    const std::vector<double>& alpha_density,
                                    const std::vector<double>& beta_density,
                                    std::size_t tile_points) {
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points, 15U,
                                 evaluate_wb97mv_point, "omegaB97M-V");
}

XcIntegral integrate_gqc_rxn3c_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source) {
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 15U,
                                 evaluate_gqc_rxn3c_point, "GQC-Rxn-3c");
}

SpinXcIntegral integrate_gqc_rxn3c_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points) {
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points, 15U,
                                 evaluate_gqc_rxn3c_point, "GQC-Rxn-3c");
}

XcIntegral integrate_r2scan_rks(const AoBasis& basis, const MolecularGrid& grid,
                                const std::vector<double>& density, std::size_t tile_points,
                                XcDensitySource source) {
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 15U,
                                 evaluate_r2scan_point, "r2SCAN");
}

SpinXcIntegral integrate_r2scan_uks(const AoBasis& basis, const MolecularGrid& grid,
                                    const std::vector<double>& alpha_density,
                                    const std::vector<double>& beta_density,
                                    std::size_t tile_points) {
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points, 15U,
                                 evaluate_r2scan_point, "r2SCAN");
}

XcIntegral integrate_pbe_rks_impl(const AoBasis& basis, const MolecularGrid& grid,
                                  const std::vector<double>& density, std::size_t tile_points,
                                  bool allow_tail, XcDensitySource source,
                                  double exchange_scale = 1.0, double correlation_scale = 1.0,
                                  const RksAoCache* cache = nullptr,
                                  RksGgaFeatureCache* retained_features = nullptr) {
#ifdef __EMSCRIPTEN__
  // Full-range PBE and hybrids such as PBE0 use this legacy entry point (both
  // cached and uncached, including feature-retaining anchor builds). Always
  // route through integrate_semilocal_rks on Emscripten so both small bases
  // (nao < 32, scalar quadrature) and larger bases (FP64 GEMM panel path) get
  // Web Worker parallelism without changing the point program, low-density
  // tail, or scaling.
  if (allow_tail) {
    const auto evaluate = [&](const double spin_rho[2], const double spin_gradient[2][3],
                              const double*) {
      const auto xc =
          evaluate_generated_pbe_point(spin_rho, spin_gradient, exchange_scale, correlation_scale);
      if (!xc.valid) throw std::domain_error("invalid or unrepresentable PBE features");
      SemilocalPointValue result;
      result.energy = xc.energy;
      for (unsigned spin = 0; spin < 2; ++spin) {
        result.rho[spin] = xc.rho[spin];
        std::copy_n(xc.gradient[spin], 3, result.gradient[spin]);
      }
      return result;
    };
    auto result = integrate_semilocal_rks(basis, grid, density, tile_points, source, 7U, evaluate,
                                          "PBE", nullptr, true, cache, retained_features);
    result.density_diagnostic.ingredient_mask = 3U;
    return result;
  }
#endif
  const std::size_t n = basis.nao;
  validate_density_matrix(basis, grid, density, tile_points);
  if (cache) validate_rks_ao_cache(basis, grid, *cache, 1U);

  XcIntegral result;
  result.potential.assign(n * n, 0.0);
  result.points = grid.point_count();
  if (retained_features) {
    if (result.points > std::numeric_limits<std::size_t>::max() / 4)
      throw std::invalid_argument("RKS GGA feature cache size overflow");
    retained_features->points = result.points;
    retained_features->nao = n;
    retained_features->values.assign(4 * result.points, 0.0);
  }
  auto& record = result.density_diagnostic;
  record.npoint = result.points;
  record.ingredient_mask = 3;
  const auto* factor = resolve_density_source(n, density, source, record);
  std::vector<double> ao;
  const auto& points = grid.points();
  const auto& weights = grid.weights();
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    if (!cache) {
      ao.resize(4 * count * n);
      basis.evaluate(points.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    }
    sample_xc_capacity(result, ao, count);
    const double* ao_data = cache ? cache->jets.data() : ao.data();
    const std::size_t point_stride = cache ? cache->points : count;
    for (std::size_t point = 0; point < count; ++point) {
      const std::size_t stored_point = cache ? begin + point : point;
      const double* phi = ao_data + stored_point * n;
      const double* grad_x = ao_data + (point_stride + stored_point) * n;
      const double* grad_y = ao_data + (2 * point_stride + stored_point) * n;
      const double* grad_z = ao_data + (3 * point_stride + stored_point) * n;
      const auto features = rks_features(phi, {grad_x, grad_y, grad_z}, n, density, factor, 7U);
      if (retained_features) {
        const std::size_t feature_offset = 4 * (begin + point);
        std::copy_n(features.begin(), 4, retained_features->values.begin() + feature_offset);
      }
      const double rho = features[0];
      const std::array<double, 3> gradient{features[1], features[2], features[3]};
      const double sigma =
          gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2];
      if (!allow_tail && rho > 0.0 &&
          (rho < 1.0e-12 || rho > 1.0e12 || std::sqrt(sigma) / std::pow(rho, 4.0 / 3.0) > 1.0e6))
        throw std::domain_error("PBE features outside interior-v1");
      const double spin_rho[2]{rho / 2.0, rho / 2.0};
      const double spin_gradient[2][3]{{gradient[0] / 2.0, gradient[1] / 2.0, gradient[2] / 2.0},
                                       {gradient[0] / 2.0, gradient[1] / 2.0, gradient[2] / 2.0}};
      const auto xc =
          evaluate_generated_pbe_point(spin_rho, spin_gradient, exchange_scale, correlation_scale);
      if (!xc.valid) throw std::domain_error("invalid or unrepresentable PBE features");
      const double weight = weights[begin + point];
      result.energy += weight * xc.energy;
      result.electrons += weight * rho;
      for (std::size_t mu = 0; mu < n; ++mu) {
        for (std::size_t nu = mu; nu < n; ++nu) {
          double value = xc.rho[0] * phi[mu] * phi[nu];
          value += xc.gradient[0][0] * (grad_x[mu] * phi[nu] + phi[mu] * grad_x[nu]) +
                   xc.gradient[0][1] * (grad_y[mu] * phi[nu] + phi[mu] * grad_y[nu]) +
                   xc.gradient[0][2] * (grad_z[mu] * phi[nu] + phi[mu] * grad_z[nu]);
          const double contribution = weight * value;
          result.potential[mu * n + nu] += contribution;
          if (nu != mu) result.potential[nu * n + mu] += contribution;
        }
      }
    }
  }
  if (!std::isfinite(result.energy)) throw std::runtime_error("nonfinite PBE energy");
  return result;
}

XcIntegral integrate_pbe_rks(const AoBasis& basis, const MolecularGrid& grid,
                             const std::vector<double>& density, std::size_t tile_points,
                             XcDensitySource source) {
  return integrate_pbe_rks_impl(basis, grid, density, tile_points, false, source);
}

ExactIncrementalXcIntegral integrate_pbe_rks_incremental_exact(
    const AoBasis& basis, const MolecularGrid& grid, const std::vector<double>& anchor_density,
    const std::vector<double>& delta_density, std::size_t tile_points, double exchange_scale,
    double correlation_scale, const RksGgaFeatureCache* anchor_features, const RksAoCache* cache) {
  const std::size_t n = basis.nao;
  validate_density_matrix(basis, grid, anchor_density, tile_points);
  if (anchor_features) validate_rks_gga_feature_cache(basis, grid, *anchor_features);
  if (cache) validate_rks_ao_cache(basis, grid, *cache, 1U);
  // delta-D is intentionally allowed to be indefinite; only shape, symmetry
  // and finiteness are required here. Physical-domain validation is applied to
  // the reconstructed total features before nonlinear XC evaluation.
  validate_density_matrix(basis, grid, delta_density, tile_points);
  if (!std::isfinite(exchange_scale) || !std::isfinite(correlation_scale) || exchange_scale < 0.0 ||
      correlation_scale < 0.0)
    throw std::invalid_argument("incremental PBE scales must be finite and nonnegative");

  ExactIncrementalXcIntegral result;
  result.total.potential.assign(n * n, 0.0);
  result.total.points = grid.point_count();
  result.total.density_diagnostic.npoint = result.total.points;
  result.total.density_diagnostic.ingredient_mask = 3U;
  result.total.density_diagnostic.active_ao = n;
  result.total.density_diagnostic.borrowed_density_bytes = runtime::add_capacity(
      runtime::vector_bytes(anchor_density), runtime::vector_bytes(delta_density));
  result.potential_difference.assign(n * n, 0.0);

  std::vector<double> ao;
  const auto& points = grid.points();
  const auto& weights = grid.weights();
#ifdef __EMSCRIPTEN__
  RksGgaGemm gemm;
  const auto panel_bytes = gga_panel_bytes(n, std::min(tile_points, result.total.points), 1);
  const bool use_panel = panel_bytes && gemm.prepare();
#if defined(__EMSCRIPTEN_PTHREADS__)
  const std::size_t tile_count = (result.total.points + tile_points - 1) / tile_points;
  const std::size_t tile_ao_bytes =
      cache ? 0 : 4 * std::min(tile_points, result.total.points) * n * sizeof(double);
  const std::size_t per_thread_bytes =
      tile_ao_bytes + (use_panel ? 2 * panel_bytes : 0) + 2 * n * n * sizeof(double);
  const unsigned mem_cap =
      per_thread_bytes > 0
          ? static_cast<unsigned>(std::max<std::size_t>(1, (24U << 20) / per_thread_bytes))
          : 8U;
  const unsigned nthreads = runtime::web_threads::worker_count(tile_count, mem_cap);
#else
  const std::size_t tile_count = (result.total.points + tile_points - 1) / tile_points;
  const unsigned nthreads = 1U;
#endif
  if (use_panel || nthreads > 1U) {
    const auto delta_projection_norm =
        use_panel ? gga_projection_norm(delta_density, n) : std::nullopt;
    const auto anchor_projection_norm =
        (use_panel && !anchor_features) ? gga_projection_norm(anchor_density, n) : std::nullopt;
    struct LocalIncAccum {
      double anchor_energy{0.0};
      double total_energy{0.0};
      double electrons{0.0};
      std::vector<double> total_potential;
      std::vector<double> diff_potential;
    };
    std::vector<LocalIncAccum> locals(nthreads);
    for (auto& local : locals) {
      local.total_potential.assign(n * n, 0.0);
      local.diff_potential.assign(n * n, 0.0);
    }
    const auto run_worker = [&](unsigned tid, unsigned total_workers) {
      auto& acc = locals[tid];
      std::vector<double> local_ao;
      std::vector<double> panel_total;
      std::vector<double> panel_diff;
      std::vector<double> panel_anchor;
      if (use_panel) {
        panel_total.resize(panel_bytes / sizeof(double));
        panel_diff.resize(panel_bytes / sizeof(double));
        if (anchor_projection_norm) panel_anchor.resize(panel_bytes / sizeof(double));
      }
      for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
        const std::size_t begin = tile_idx * tile_points;
        const std::size_t count = std::min(tile_points, result.total.points - begin);
        const double* phi_tile = nullptr;
        if (cache) {
          phi_tile = cache->jets.data() + begin * n;
        } else {
          local_ao.resize(4 * count * n);
          basis.evaluate(points.data() + 3 * begin, count, 1, 0, n, local_ao.data(),
                         local_ao.size());
          phi_tile = local_ao.data();
        }
        if (delta_projection_norm)
          gemm('N', count, n, n, phi_tile, delta_density.data(), panel_diff.data(), 0.0);
        if (anchor_projection_norm)
          gemm('N', count, n, n, phi_tile, anchor_density.data(), panel_anchor.data(), 0.0);
        for (std::size_t point = 0; point < count; ++point) {
          const double* phi = phi_tile + point * n;
          std::array<const double*, 3> jets{};
          for (unsigned k = 0; k < 3; ++k)
            jets[k] = cache ? cache->jets.data() + ((k + 1) * cache->points + begin + point) * n
                            : local_ao.data() + ((k + 1) * count + point) * n;
          std::array<double, 5> anchor{};
          if (anchor_features) {
            std::copy_n(anchor_features->values.begin() + 4 * (begin + point), 4, anchor.begin());
          } else if (!anchor_projection_norm ||
                     !gga_projected_features(phi, jets, panel_anchor.data() + point * n, n,
                                             *anchor_projection_norm, anchor)) {
            anchor = rks_features(phi, jets, n, anchor_density, nullptr, 7U);
          }
          std::array<double, 5> delta{};
          if (!delta_projection_norm ||
              !gga_projected_features(phi, jets, panel_diff.data() + point * n, n,
                                      *delta_projection_norm, delta)) {
            delta = rks_features(phi, jets, n, delta_density, nullptr, 7U);
          }
          std::array<double, 4> total{};
          for (unsigned i = 0; i < 4; ++i) total[i] = anchor[i] + delta[i];
          const double anchor_rho[2]{0.5 * anchor[0], 0.5 * anchor[0]};
          const double total_rho[2]{0.5 * total[0], 0.5 * total[0]};
          double anchor_gradient[2][3]{};
          double total_gradient[2][3]{};
          for (unsigned axis = 0; axis < 3; ++axis) {
            anchor_gradient[0][axis] = anchor_gradient[1][axis] = 0.5 * anchor[axis + 1];
            total_gradient[0][axis] = total_gradient[1][axis] = 0.5 * total[axis + 1];
          }
          const auto anchor_xc = evaluate_generated_pbe_point(anchor_rho, anchor_gradient,
                                                              exchange_scale, correlation_scale);
          const auto total_xc = evaluate_generated_pbe_point(total_rho, total_gradient,
                                                             exchange_scale, correlation_scale);
          if (!anchor_xc.valid || !total_xc.valid)
            throw std::domain_error("invalid or unrepresentable incremental PBE features");
          const double weight = weights[begin + point];
          acc.anchor_energy += weight * anchor_xc.energy;
          acc.total_energy += weight * total_xc.energy;
          acc.electrons += weight * total[0];
          const double diff_rho = total_xc.rho[0] - anchor_xc.rho[0];
          const double diff_grad[3]{total_xc.gradient[0][0] - anchor_xc.gradient[0][0],
                                    total_xc.gradient[0][1] - anchor_xc.gradient[0][1],
                                    total_xc.gradient[0][2] - anchor_xc.gradient[0][2]};
          if (use_panel) {
            write_gga_weighted_jet(panel_total.data() + point * n, phi, jets, n, weight,
                                   total_xc.rho[0], total_xc.gradient[0]);
            write_gga_weighted_jet(panel_diff.data() + point * n, phi, jets, n, weight, diff_rho,
                                   diff_grad);
          } else {
            for (std::size_t mu = 0; mu < n; ++mu) {
              for (std::size_t nu = mu; nu < n; ++nu) {
                const double phi_pair = phi[mu] * phi[nu];
                const double grad_x_pair = jets[0][mu] * phi[nu] + phi[mu] * jets[0][nu];
                const double grad_y_pair = jets[1][mu] * phi[nu] + phi[mu] * jets[1][nu];
                const double grad_z_pair = jets[2][mu] * phi[nu] + phi[mu] * jets[2][nu];
                const double total_contrib =
                    weight *
                    (total_xc.rho[0] * phi_pair + total_xc.gradient[0][0] * grad_x_pair +
                     total_xc.gradient[0][1] * grad_y_pair + total_xc.gradient[0][2] * grad_z_pair);
                const double diff_contrib =
                    weight * (diff_rho * phi_pair + diff_grad[0] * grad_x_pair +
                              diff_grad[1] * grad_y_pair + diff_grad[2] * grad_z_pair);
                acc.total_potential[mu * n + nu] += total_contrib;
                acc.diff_potential[mu * n + nu] += diff_contrib;
                if (nu != mu) {
                  acc.total_potential[nu * n + mu] += total_contrib;
                  acc.diff_potential[nu * n + mu] += diff_contrib;
                }
              }
            }
          }
        }
        if (use_panel) {
          gemm('T', n, n, count, phi_tile, panel_total.data(), acc.total_potential.data(), 1.0);
          gemm('T', n, n, count, phi_tile, panel_diff.data(), acc.diff_potential.data(), 1.0);
        }
      }
    };
#if defined(__EMSCRIPTEN_PTHREADS__)
    if (nthreads > 1U)
      runtime::web_threads::run_parallel(nthreads,
                                         [&](unsigned tid, unsigned w) { run_worker(tid, w); });
    else
#endif
      run_worker(0U, 1U);
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      result.anchor_energy += locals[tid].anchor_energy;
      result.total.energy += locals[tid].total_energy;
      result.total.electrons += locals[tid].electrons;
      for (std::size_t idx = 0; idx < n * n; ++idx) {
        result.total.potential[idx] += locals[tid].total_potential[idx];
        result.potential_difference[idx] += locals[tid].diff_potential[idx];
      }
    }
    if (use_panel) {
      finish_gga_potential(result.total.potential, n);
      finish_gga_potential(result.potential_difference, n);
    }
    result.energy_difference = result.total.energy - result.anchor_energy;
    const auto finite = [](double value) { return std::isfinite(value); };
    if (!std::isfinite(result.total.energy) || !std::isfinite(result.anchor_energy) ||
        !std::isfinite(result.energy_difference) || !std::isfinite(result.total.electrons) ||
        !std::all_of(result.total.potential.begin(), result.total.potential.end(), finite) ||
        !std::all_of(result.potential_difference.begin(), result.potential_difference.end(),
                     finite))
      throw std::runtime_error("nonfinite incremental PBE result");
    return result;
  }
#endif
  for (std::size_t begin = 0; begin < result.total.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.total.points - begin);
    if (!cache) {
      ao.resize(4 * count * n);
      basis.evaluate(points.data() + 3 * begin, count, 1, 0, n, ao.data(), ao.size());
    }
    sample_xc_capacity(result.total, ao, count);
    const double* ao_data = cache ? cache->jets.data() : ao.data();
    const std::size_t point_stride = cache ? cache->points : count;
    for (std::size_t point = 0; point < count; ++point) {
      const std::size_t stored_point = cache ? begin + point : point;
      const double* phi = ao_data + stored_point * n;
      const double* grad_x = ao_data + (point_stride + stored_point) * n;
      const double* grad_y = ao_data + (2 * point_stride + stored_point) * n;
      const double* grad_z = ao_data + (3 * point_stride + stored_point) * n;
      const std::array<const double*, 3> jets{grad_x, grad_y, grad_z};

      std::array<double, 5> anchor{};
      if (anchor_features) {
        const std::size_t feature_offset = 4 * (begin + point);
        std::copy_n(anchor_features->values.begin() + feature_offset, 4, anchor.begin());
      } else {
        anchor = rks_features(phi, jets, n, anchor_density, nullptr, 7U);
      }
      const auto delta = rks_features(phi, jets, n, delta_density, nullptr, 7U);
      std::array<double, 4> total{};
      for (unsigned i = 0; i < 4; ++i) total[i] = anchor[i] + delta[i];

      const double anchor_rho[2]{0.5 * anchor[0], 0.5 * anchor[0]};
      const double total_rho[2]{0.5 * total[0], 0.5 * total[0]};
      double anchor_gradient[2][3]{};
      double total_gradient[2][3]{};
      for (unsigned axis = 0; axis < 3; ++axis) {
        anchor_gradient[0][axis] = anchor_gradient[1][axis] = 0.5 * anchor[axis + 1];
        total_gradient[0][axis] = total_gradient[1][axis] = 0.5 * total[axis + 1];
      }
      const auto anchor_xc = evaluate_generated_pbe_point(anchor_rho, anchor_gradient,
                                                          exchange_scale, correlation_scale);
      const auto total_xc = evaluate_generated_pbe_point(total_rho, total_gradient, exchange_scale,
                                                         correlation_scale);
      if (!anchor_xc.valid || !total_xc.valid)
        throw std::domain_error("invalid or unrepresentable incremental PBE features");

      const double weight = weights[begin + point];
      result.anchor_energy += weight * anchor_xc.energy;
      result.total.energy += weight * total_xc.energy;
      result.total.electrons += weight * total[0];

      const double anchor_rho_coefficient = anchor_xc.rho[0];
      const double total_rho_coefficient = total_xc.rho[0];
      for (std::size_t mu = 0; mu < n; ++mu) {
        for (std::size_t nu = 0; nu < n; ++nu) {
          const double phi_pair = phi[mu] * phi[nu];
          double anchor_value = anchor_rho_coefficient * phi_pair;
          double total_value = total_rho_coefficient * phi_pair;
          for (unsigned axis = 0; axis < 3; ++axis) {
            const double derivative_pair = jets[axis][mu] * phi[nu] + phi[mu] * jets[axis][nu];
            anchor_value += anchor_xc.gradient[0][axis] * derivative_pair;
            total_value += total_xc.gradient[0][axis] * derivative_pair;
          }
          const std::size_t index = mu * n + nu;
          result.total.potential[index] += weight * total_value;
          result.potential_difference[index] += weight * (total_value - anchor_value);
        }
      }
    }
  }
  result.energy_difference = result.total.energy - result.anchor_energy;
  const auto finite = [](double value) { return std::isfinite(value); };
  if (!std::isfinite(result.total.energy) || !std::isfinite(result.anchor_energy) ||
      !std::isfinite(result.energy_difference) || !std::isfinite(result.total.electrons) ||
      !std::all_of(result.total.potential.begin(), result.total.potential.end(), finite) ||
      !std::all_of(result.potential_difference.begin(), result.potential_difference.end(), finite))
    throw std::runtime_error("nonfinite incremental PBE result");
  return result;
}

XcIntegral integrate_pbe_rks_with_tail_scaled(const AoBasis& basis, const MolecularGrid& grid,
                                              const std::vector<double>& density,
                                              std::size_t tile_points, XcDensitySource source,
                                              double exchange_scale, double correlation_scale) {
  return integrate_pbe_rks_impl(basis, grid, density, tile_points, true, source, exchange_scale,
                                correlation_scale);
}

XcIntegral integrate_pbe_rks_with_tail_scaled_cached(
    const AoBasis& basis, const MolecularGrid& grid, const std::vector<double>& density,
    std::size_t tile_points, XcDensitySource source, double exchange_scale,
    double correlation_scale, const RksAoCache& cache) {
  return integrate_pbe_rks_impl(basis, grid, density, tile_points, true, source, exchange_scale,
                                correlation_scale, &cache);
}

XcIntegralWithRksGgaFeatures integrate_pbe_rks_with_tail_scaled_retaining_features(
    const AoBasis& basis, const MolecularGrid& grid, const std::vector<double>& density,
    std::size_t tile_points, XcDensitySource source, double exchange_scale,
    double correlation_scale, const RksAoCache* cache) {
  XcIntegralWithRksGgaFeatures result;
  result.integral =
      integrate_pbe_rks_impl(basis, grid, density, tile_points, true, source, exchange_scale,
                             correlation_scale, cache, &result.features);
  return result;
}

XcIntegral integrate_pbe_rks_with_tail(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& density, std::size_t tile_points,
                                       XcDensitySource source) {
  return integrate_pbe_rks_with_tail_scaled(basis, grid, density, tile_points, source, 1.0, 1.0);
}

// Keep the CPU slice's entry name bound to the same numerical contract.
SpinXcIntegral integrate_pbe_uks_with_tail(const AoBasis& basis, const MolecularGrid& grid,
                                           const std::vector<double>& alpha,
                                           const std::vector<double>& beta,
                                           std::size_t tile_points) {
  return integrate_pbe_uks(basis, grid, alpha, beta, tile_points);
}

std::size_t stationary_xc_component_capacity(std::size_t aos, std::size_t atoms, std::size_t points,
                                             std::size_t tile_points) {
  using runtime::size_add;
  using runtime::size_mul;
  const auto ao = size_mul(10, size_mul(aos, std::min(points, tile_points)));
  const auto geometry =
      size_add(size_mul(15, atoms), atoms == 1 ? 0 : partition_derivative_elements(atoms));
  return size_mul(sizeof(double),
                  size_add(size_add(ao, size_mul(4, aos)), size_add(points, geometry)));
}

static PbeStationaryXcDerivative stationary_gga_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points, bool b3lyp,
    double exchange_scale, double correlation_scale, bool split,
    SemilocalPointEvaluator meta = nullptr) {
  // Shared analytic AO/moving-grid/Becke geometry response; evaluate the
  // same generated point program as SCF. Meta-GGAs also differentiate
  // tau = 1/2 sum D_mu,nu grad(phi_mu).grad(phi_nu) using these Hessian jets.
  if (density.size() != 1 && density.size() != 2)
    throw std::invalid_argument("stationary PBE needs one RKS or two UKS density blocks");
  if (!std::isfinite(exchange_scale) || exchange_scale < 0.0 || !std::isfinite(correlation_scale) ||
      correlation_scale < 0.0)
    throw std::invalid_argument("invalid stationary PBE XC composition scale");
  for (const auto& block : density) validate_density_matrix(basis, grid, block, tile_points);
  const std::size_t n = basis.nao;
  const std::size_t atoms = basis.natom;
  if (atoms > std::numeric_limits<std::size_t>::max() / 3 ||
      n > std::numeric_limits<std::size_t>::max() / 10 ||
      tile_points > std::numeric_limits<std::size_t>::max() / (10 * n))
    throw std::invalid_argument("stationary PBE AO/grid allocation overflow");
  const std::size_t ncoord = 3 * atoms;
  const std::size_t ao_record_start = 3 * atoms + 2 * basis.nprimitive;
  if (ao_record_start > basis.packed.size() || n > (basis.packed.size() - ao_record_start) / 16)
    throw std::invalid_argument("stationary PBE AO center records are invalid");

  PbeStationaryXcDerivative result;
  result.gradient.assign(ncoord, 0.0);
  if (split) result.components.assign(runtime::size_mul(3, ncoord), 0.0);
  std::vector<double> weight_sensitivity(grid.point_count());
  std::vector<double> ao, density_phi(n), density_jet(3 * n);
  const auto sample_owned = [&] {
    runtime::sample_cpu_capacity(runtime::vector_capacities(
        result.gradient, result.components, weight_sensitivity, ao, density_phi, density_jet));
  };
  static constexpr unsigned hessian[3][3]{{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  const auto& points = grid.points();
  const auto& weights = grid.weights();
  const auto& owners = grid.owners();
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const std::size_t npoints = grid.point_count();
  const std::size_t num_tiles = (npoints + tile_points - 1) / tile_points;
  const unsigned web_nthreads = runtime::web_threads::worker_count(num_tiles);
  if (web_nthreads > 1U) {
    struct ThreadXcGradAccum {
      double energy{0.0};
      std::vector<double> gradient;
      std::vector<double> components;
    };
    std::vector<ThreadXcGradAccum> accums(web_nthreads);
    for (auto& acc : accums) {
      acc.gradient.assign(ncoord, 0.0);
      if (split) acc.components.assign(runtime::size_mul(3, ncoord), 0.0);
    }
    runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
      auto& acc = accums[tid];
      std::vector<double> local_ao, local_density_phi(n), local_density_jet(3 * n);
      for (std::size_t tile = tid; tile < num_tiles; tile += active) {
        const std::size_t begin = tile * tile_points;
        const std::size_t count = std::min(tile_points, npoints - begin);
        local_ao.resize(host_xc_ao_tile_elements(n, count, 2));
        basis.evaluate(points.data() + 3 * begin, count, 2, 0, n, local_ao.data(), local_ao.size());
        for (std::size_t local = 0; local < count; ++local) {
          const std::size_t point = begin + local;
          const auto owner = static_cast<std::size_t>(owners[point]);
          if (owner >= atoms) throw std::invalid_argument("invalid stationary PBE grid owner");
          std::array<const double*, 10> jet{};
          for (std::size_t j = 0; j < jet.size(); ++j)
            jet[j] = local_ao.data() + (j * count + local) * n;
          const std::array<const double*, 3> first{jet[1], jet[2], jet[3]};
          double rho[2]{}, grad_rho[2][3]{}, tau[2]{};
          for (std::size_t spin = 0; spin < density.size(); ++spin) {
            const auto features =
                rks_features(jet[0], first, n, density[spin], nullptr, meta ? 15U : 7U);
            const double occupation = density.size() == 1 ? 0.5 : 1.0;
            rho[spin] = occupation * features[0];
            tau[spin] = occupation * features[4];
            for (unsigned axis = 0; axis < 3; ++axis)
              grad_rho[spin][axis] = occupation * features[axis + 1];
          }
          if (density.size() == 1) {
            rho[1] = rho[0];
            tau[1] = tau[0];
            for (unsigned axis = 0; axis < 3; ++axis) grad_rho[1][axis] = grad_rho[0][axis];
          }
          const auto xc = [&]() -> SemilocalPointValue {
            if (meta) return meta(rho, grad_rho, tau);
            if (b3lyp) return evaluate_b3lyp_point(rho, grad_rho);
            const auto generated =
                evaluate_generated_pbe_point(rho, grad_rho, exchange_scale, correlation_scale);
            if (!generated.valid) throw std::runtime_error("nonfinite stationary PBE response");
            SemilocalPointValue response{};
            response.energy = generated.energy;
            for (unsigned spin = 0; spin < 2; ++spin) {
              response.rho[spin] = generated.rho[spin];
              for (unsigned axis = 0; axis < 3; ++axis)
                response.gradient[spin][axis] = generated.gradient[spin][axis];
            }
            return response;
          }();
          if (!std::isfinite(xc.energy)) throw std::runtime_error("nonfinite stationary XC energy");
          for (unsigned spin = 0; spin < 2; ++spin) {
            if (!std::isfinite(xc.rho[spin]) || !std::isfinite(xc.kinetic[spin]))
              throw std::runtime_error("nonfinite stationary XC feature response");
            for (double component : xc.gradient[spin])
              if (!std::isfinite(component))
                throw std::runtime_error("nonfinite stationary XC gradient response");
          }
          const double weight = weights[point];
          acc.energy += weight * xc.energy;
          weight_sensitivity[point] = xc.energy;
          for (std::size_t spin = 0; spin < density.size(); ++spin) {
            const double occupation = density.size() == 1 ? 0.5 : 1.0;
            const auto& matrix = density[spin];
            std::fill(local_density_phi.begin(), local_density_phi.end(), 0.0);
            std::fill(local_density_jet.begin(), local_density_jet.end(), 0.0);
            for (std::size_t mu = 0; mu < n; ++mu)
              for (std::size_t nu = 0; nu < n; ++nu) {
                const double d = occupation * matrix[mu * n + nu];
                local_density_phi[mu] += d * jet[0][nu];
                for (unsigned axis = 0; axis < 3; ++axis)
                  local_density_jet[3 * mu + axis] += d * jet[axis + 1][nu];
              }
            const unsigned repeats = density.size() == 1 ? 2U : 1U;
            for (unsigned duplicate = 0; duplicate < repeats; ++duplicate) {
              const unsigned physical_spin =
                  density.size() == 1 ? duplicate : static_cast<unsigned>(spin);
              for (std::size_t mu = 0; mu < n; ++mu) {
                const auto center =
                    static_cast<std::size_t>(basis.packed[ao_record_start + 16 * mu]);
                if (center >= atoms)
                  throw std::invalid_argument("invalid stationary PBE AO center");
                if (center == owner && !split) continue;
                for (unsigned axis = 0; axis < 3; ++axis) {
                  double derivative =
                      2.0 * xc.rho[physical_spin] * jet[axis + 1][mu] * local_density_phi[mu];
                  for (unsigned k = 0; k < 3; ++k) {
                    derivative += 2.0 * xc.gradient[physical_spin][k] *
                                  (jet[hessian[axis][k]][mu] * local_density_phi[mu] +
                                   jet[axis + 1][mu] * local_density_jet[3 * mu + k]);
                    derivative += 2.0 * xc.kinetic[physical_spin] * jet[hessian[axis][k]][mu] *
                                  local_density_jet[3 * mu + k];
                  }
                  const double contribution = weight * derivative;
                  if (split) {
                    acc.components[3 * center + axis] -= contribution;
                    acc.components[ncoord + 3 * owner + axis] += contribution;
                  }
                  if (center != owner) {
                    acc.gradient[3 * owner + axis] += contribution;
                    acc.gradient[3 * center + axis] -= contribution;
                  }
                }
              }
            }
          }
        }
      }
    });
    for (const auto& acc : accums) {
      result.energy += acc.energy;
      for (std::size_t i = 0; i < ncoord; ++i) result.gradient[i] += acc.gradient[i];
      if (split)
        for (std::size_t i = 0; i < result.components.size(); ++i)
          result.components[i] += acc.components[i];
    }
  } else
#endif
    for (std::size_t begin = 0; begin < grid.point_count(); begin += tile_points) {
      const std::size_t count = std::min(tile_points, grid.point_count() - begin);
      ao.resize(host_xc_ao_tile_elements(n, count, 2));
      sample_owned();
      basis.evaluate(points.data() + 3 * begin, count, 2, 0, n, ao.data(), ao.size());
      for (std::size_t local = 0; local < count; ++local) {
        const std::size_t point = begin + local;
        const auto owner = static_cast<std::size_t>(owners[point]);
        if (owner >= atoms) throw std::invalid_argument("invalid stationary PBE grid owner");
        std::array<const double*, 10> jet{};
        for (std::size_t j = 0; j < jet.size(); ++j) jet[j] = ao.data() + (j * count + local) * n;
        const std::array<const double*, 3> first{jet[1], jet[2], jet[3]};
        double rho[2]{}, grad_rho[2][3]{}, tau[2]{};
        for (std::size_t spin = 0; spin < density.size(); ++spin) {
          const auto features =
              rks_features(jet[0], first, n, density[spin], nullptr, meta ? 15U : 7U);
          const double occupation = density.size() == 1 ? 0.5 : 1.0;
          rho[spin] = occupation * features[0];
          tau[spin] = occupation * features[4];
          for (unsigned axis = 0; axis < 3; ++axis)
            grad_rho[spin][axis] = occupation * features[axis + 1];
        }
        if (density.size() == 1) {
          rho[1] = rho[0];
          tau[1] = tau[0];
          for (unsigned axis = 0; axis < 3; ++axis) grad_rho[1][axis] = grad_rho[0][axis];
        }
        const auto xc = [&]() -> SemilocalPointValue {
          if (meta) return meta(rho, grad_rho, tau);
          if (b3lyp) return evaluate_b3lyp_point(rho, grad_rho);
          const auto generated =
              evaluate_generated_pbe_point(rho, grad_rho, exchange_scale, correlation_scale);
          if (!generated.valid) throw std::runtime_error("nonfinite stationary PBE response");
          SemilocalPointValue response{};
          response.energy = generated.energy;
          for (unsigned spin = 0; spin < 2; ++spin) {
            response.rho[spin] = generated.rho[spin];
            for (unsigned axis = 0; axis < 3; ++axis)
              response.gradient[spin][axis] = generated.gradient[spin][axis];
          }
          return response;
        }();
        if (!std::isfinite(xc.energy)) throw std::runtime_error("nonfinite stationary XC energy");
        for (unsigned spin = 0; spin < 2; ++spin) {
          if (!std::isfinite(xc.rho[spin]) || !std::isfinite(xc.kinetic[spin]))
            throw std::runtime_error("nonfinite stationary XC feature response");
          for (double component : xc.gradient[spin])
            if (!std::isfinite(component))
              throw std::runtime_error("nonfinite stationary XC gradient response");
        }
        const double weight = weights[point];
        result.energy += weight * xc.energy;
        weight_sensitivity[point] = xc.energy;

        // The grid point follows owner O. At fixed global quadrature index,
        // d(phi_mu)/dR_A = (delta_{A,O} - delta_{A,center(mu)}) grad_r(phi_mu).
        // Differentiating grad_r(rho) additionally requires Hessian AO jets.
        for (std::size_t spin = 0; spin < density.size(); ++spin) {
          const double occupation = density.size() == 1 ? 0.5 : 1.0;
          const auto& matrix = density[spin];
          std::fill(density_phi.begin(), density_phi.end(), 0.0);
          std::fill(density_jet.begin(), density_jet.end(), 0.0);
          for (std::size_t mu = 0; mu < n; ++mu)
            for (std::size_t nu = 0; nu < n; ++nu) {
              const double d = occupation * matrix[mu * n + nu];
              density_phi[mu] += d * jet[0][nu];
              for (unsigned axis = 0; axis < 3; ++axis)
                density_jet[3 * mu + axis] += d * jet[axis + 1][nu];
            }
          const unsigned repeats = density.size() == 1 ? 2U : 1U;
          for (unsigned duplicate = 0; duplicate < repeats; ++duplicate) {
            const unsigned physical_spin =
                density.size() == 1 ? duplicate : static_cast<unsigned>(spin);
            for (std::size_t mu = 0; mu < n; ++mu) {
              const auto center = static_cast<std::size_t>(basis.packed[ao_record_start + 16 * mu]);
              if (center >= atoms) throw std::invalid_argument("invalid stationary PBE AO center");
              if (center == owner && !split) continue;
              for (unsigned axis = 0; axis < 3; ++axis) {
                double derivative =
                    2.0 * xc.rho[physical_spin] * jet[axis + 1][mu] * density_phi[mu];
                for (unsigned k = 0; k < 3; ++k) {
                  derivative += 2.0 * xc.gradient[physical_spin][k] *
                                (jet[hessian[axis][k]][mu] * density_phi[mu] +
                                 jet[axis + 1][mu] * density_jet[3 * mu + k]);
                  // kinetic is vtau/2; the two symmetric density legs cancel
                  // tau's 1/2, leaving vtau times Hessian(phi_mu) D grad(phi_nu).
                  derivative += 2.0 * xc.kinetic[physical_spin] * jet[hessian[axis][k]][mu] *
                                density_jet[3 * mu + k];
                }
                const double contribution = weight * derivative;
                // Co-translated terms cancel in the total, but each independent
                // source must still publish its own term, including owner AOs.
                if (split) {
                  result.components[3 * center + axis] -= contribution;
                  result.components[ncoord + 3 * owner + axis] += contribution;
                }
                if (center != owner) {
                  result.gradient[3 * owner + axis] += contribution;
                  result.gradient[3 * center + axis] -= contribution;
                }
              }
            }
          }
        }
      }
    }
  const auto partition = [&] {
    runtime::CpuRetainedCapacity retained(runtime::vector_capacities(
        result.gradient, result.components, weight_sensitivity, ao, density_phi, density_jet));
    return grid.contract_weight_derivative(weight_sensitivity);
  }();
  if (partition.size() != ncoord)
    throw std::runtime_error("stationary PBE Becke derivative shape mismatch");
  if (split) std::copy(partition.begin(), partition.end(), result.components.data() + 2 * ncoord);
  for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
    result.gradient[coordinate] += partition[coordinate];
  if (!std::isfinite(result.energy) || !std::all_of(result.gradient.begin(), result.gradient.end(),
                                                    [](double x) { return std::isfinite(x); }))
    throw std::runtime_error("nonfinite stationary PBE XC geometry response");
  return result;
}

PbeStationaryXcDerivative stationary_pbe_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points, double exchange_scale,
    double correlation_scale, bool split) {
  return stationary_gga_xc_derivative(basis, grid, density, tile_points, false, exchange_scale,
                                      correlation_scale, split);
}

PbeStationaryXcDerivative stationary_b3lyp_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points, bool split) {
  return stationary_gga_xc_derivative(basis, grid, density, tile_points, true, 1.0, 1.0, split);
}

namespace {
using StationaryXcKernel = PbeStationaryXcDerivative (*)(const AoBasis&, const MolecularGrid&,
                                                         const std::vector<std::vector<double>>&,
                                                         std::size_t, double, double, bool);

/** Adapt the SCF LDA program to the common geometry pullback. Its gradient
 * and kinetic cotangents vanish; the moving-grid/partition response does not. */
SemilocalPointValue stationary_lda_point(const double rho[2], const double (&)[2][3],
                                         const double[2]) {
  const auto point = evaluate_generated_lda_point(rho);
  if (!point.valid) throw std::runtime_error("nonfinite stationary LDA response");
  SemilocalPointValue result{};
  result.energy = point.energy;
  std::copy(std::begin(point.rho), std::end(point.rho), result.rho);
  return result;
}

PbeStationaryXcDerivative bound_b3lyp_stationary_xc(const AoBasis& basis, const MolecularGrid& grid,
                                                    const std::vector<std::vector<double>>& density,
                                                    std::size_t tile_points, double exchange_scale,
                                                    double correlation_scale, bool split) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("B3LYP stationary XC requires its canonical composition");
  return stationary_b3lyp_xc_derivative(basis, grid, density, tile_points, split);
}

/** Bind canonical meta-GGA point algebra to the shared moving-grid contraction. */
template <SemilocalPointEvaluator Evaluate>
PbeStationaryXcDerivative bound_meta_stationary_xc(const AoBasis& basis, const MolecularGrid& grid,
                                                   const std::vector<std::vector<double>>& density,
                                                   std::size_t tile_points, double exchange_scale,
                                                   double correlation_scale, bool split) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("meta-GGA stationary XC requires its canonical composition");
  return stationary_gga_xc_derivative(basis, grid, density, tile_points, false, 1.0, 1.0, split,
                                      Evaluate);
}

// Implementation names are registered once, not used for runtime admission.
constexpr auto kStationaryXcKernels = [] {
  std::array<StationaryXcKernel, kSemilocalFamilyMetadata.size()> kernels{};
  kernels[semilocal_family_code(SemilocalFamily::Lda)] =
      bound_meta_stationary_xc<stationary_lda_point>;
  kernels[semilocal_family_code(SemilocalFamily::Pbe)] = stationary_pbe_xc_derivative;
  kernels[semilocal_family_code(SemilocalFamily::B3lyp)] = bound_b3lyp_stationary_xc;
  kernels[semilocal_family_code(SemilocalFamily::R2scan)] =
      bound_meta_stationary_xc<evaluate_r2scan_point>;
  kernels[semilocal_family_code(SemilocalFamily::Wb97mv)] =
      bound_meta_stationary_xc<evaluate_wb97mv_point>;
  kernels[semilocal_family_code(SemilocalFamily::GqcRxn3c)] =
      bound_meta_stationary_xc<evaluate_gqc_rxn3c_point>;
  return kernels;
}();
}  // namespace

bool has_stationary_curated_xc_derivative(SemilocalFamily family) noexcept {
  const auto code = semilocal_family_code(family);
  return code < kStationaryXcKernels.size() && kStationaryXcKernels[code];
}

PbeStationaryXcDerivative stationary_curated_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points,
    SemilocalFamily family, double exchange_scale, double correlation_scale, bool split) {
  if (!has_stationary_curated_xc_derivative(family))
    throw std::invalid_argument("no qualified native stationary XC geometry implementation");
  return kStationaryXcKernels[semilocal_family_code(family)](
      basis, grid, density, tile_points, exchange_scale, correlation_scale, split);
}

PbeStationaryXcDerivative stationary_program_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points,
    const SemilocalPointProgram& program, bool split) {
  validate_semilocal_point_program(program);
  // The program is the immutable compiled SCF point evaluator. Reusing it
  // preserves its vacuum/domain policy and all rho/gradient/tau derivatives.
  return stationary_gga_xc_derivative(basis, grid, density, tile_points, false, 1.0, 1.0, split,
                                      program.evaluate);
}

}  // namespace generativeqc::dft
