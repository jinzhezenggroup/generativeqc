#include "dft/xc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "core/finite_reductions.hpp"
#include "dft/gga_panel_workspace.hpp"
#include "dft/host_force_resources.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc_point.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_phase_profile.hpp"
#include "runtime/web_threads.hpp"
#include "tensor/cpu_linalg.hpp"
#include "xc_cpu_generated.hpp"
#ifdef __EMSCRIPTEN__
#include <atomic>
#include <numeric>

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
                                   RksGgaFeatureCache* retained_features = nullptr
#ifdef __EMSCRIPTEN__
                                   ,
                                   int in_gpu_functional_id = -1
#endif
);

template <class Evaluator>
SpinXcIntegral integrate_semilocal_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points, unsigned ingredient_mask,
                                       Evaluator&& evaluate, const char* method,
                                       bool allow_panel = true);
}  // namespace

XcIntegral integrate_lda_xc_pw_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source) {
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
                                 nullptr, true, nullptr, nullptr
#ifdef __EMSCRIPTEN__
                                 ,
                                 0
#endif
  );
}

namespace {
/** The same tile traversal, density convention and point evaluator serve both
 * spin functionals. Each quadrature weight is applied once to E and V. */
SpinXcIntegral integrate_spin_xc(const AoBasis& basis, const MolecularGrid& grid,
                                 const std::vector<double>& alpha_density,
                                 const std::vector<double>& beta_density, std::size_t tile_points,
                                 bool pbe, double exchange_scale = 1.0,
                                 double correlation_scale = 1.0) {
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
    double scale = 0.0;
    if (!core::finite_max_abs(gradient[spin], scale)) return false;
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

thread_local bool g_xc_fp32_proposal_enabled = false;
#ifdef __EMSCRIPTEN__
ExternalFp32RksXcCallback g_external_fp32_rks_xc_callback = nullptr;
ExternalFp32UksXcCallback g_external_fp32_uks_xc_callback = nullptr;
ExternalWebGpuXcForceCallback g_external_webgpu_xc_force_callback = nullptr;
#endif

/** Self-contained L1-blocked 4x8 row-major FP32 GEMM (`C = beta * C + op(A) * B`).
 * Uses `<wasm_simd128.h>` `f32x4` vector ops on WASM SIMD128 (2x FLOP/s and 2x
 * lower bandwidth than FP64) and an auto-vectorized 4x8 microkernel as portable
 * fallback. Keeps stack usage tiny (~2 KiB) so Emscripten pthread workers never
 * risk stack overflow.
 */
void simd_blocked_sgemm(char transpose_left, std::size_t rows, std::size_t columns,
                        std::size_t inner, const float* left, const float* right, float* result,
                        float beta) noexcept {
  if (rows == 0 || columns == 0) return;
  const std::size_t total = rows * columns;
  if (beta == 0.0f) {
    std::fill_n(result, total, 0.0f);
  } else if (beta != 1.0f) {
    for (std::size_t idx = 0; idx < total; ++idx) result[idx] *= beta;
  }
  if (inner == 0) return;

  const bool trans_a = (transpose_left == 'T' || transpose_left == 't');
  constexpr std::size_t kKc = 64;
  alignas(16) float b_panel[kKc * 8];

  for (std::size_t p0 = 0; p0 < inner; p0 += kKc) {
    const std::size_t kc = std::min(kKc, inner - p0);
    std::size_t j = 0;
    for (; j + 8 <= columns; j += 8) {
      for (std::size_t p = 0; p < kc; ++p)
        std::memcpy(b_panel + p * 8, right + (p0 + p) * columns + j, 8 * sizeof(float));

      std::size_t i = 0;
      for (; i + 4 <= rows; i += 4) {
#if defined(__wasm_simd128__)
        v128_t c00 = wasm_v128_load(result + (i + 0) * columns + j);
        v128_t c01 = wasm_v128_load(result + (i + 0) * columns + j + 4);
        v128_t c10 = wasm_v128_load(result + (i + 1) * columns + j);
        v128_t c11 = wasm_v128_load(result + (i + 1) * columns + j + 4);
        v128_t c20 = wasm_v128_load(result + (i + 2) * columns + j);
        v128_t c21 = wasm_v128_load(result + (i + 2) * columns + j + 4);
        v128_t c30 = wasm_v128_load(result + (i + 3) * columns + j);
        v128_t c31 = wasm_v128_load(result + (i + 3) * columns + j + 4);
        if (!trans_a) {
          const float* a0 = left + (i + 0) * inner + p0;
          const float* a1 = left + (i + 1) * inner + p0;
          const float* a2 = left + (i + 2) * inner + p0;
          const float* a3 = left + (i + 3) * inner + p0;
          for (std::size_t p = 0; p < kc; ++p) {
            const v128_t b0 = wasm_v128_load(b_panel + p * 8);
            const v128_t b1 = wasm_v128_load(b_panel + p * 8 + 4);
            const v128_t va0 = wasm_f32x4_splat(a0[p]);
            const v128_t va1 = wasm_f32x4_splat(a1[p]);
            const v128_t va2 = wasm_f32x4_splat(a2[p]);
            const v128_t va3 = wasm_f32x4_splat(a3[p]);
            c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(va0, b0));
            c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(va0, b1));
            c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(va1, b0));
            c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(va1, b1));
            c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(va2, b0));
            c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(va2, b1));
            c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(va3, b0));
            c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(va3, b1));
          }
        } else {
          for (std::size_t p = 0; p < kc; ++p) {
            const v128_t b0 = wasm_v128_load(b_panel + p * 8);
            const v128_t b1 = wasm_v128_load(b_panel + p * 8 + 4);
            const v128_t va = wasm_v128_load(left + (p0 + p) * rows + i);
            const v128_t va0 = wasm_i32x4_shuffle(va, va, 0, 0, 0, 0);
            const v128_t va1 = wasm_i32x4_shuffle(va, va, 1, 1, 1, 1);
            const v128_t va2 = wasm_i32x4_shuffle(va, va, 2, 2, 2, 2);
            const v128_t va3 = wasm_i32x4_shuffle(va, va, 3, 3, 3, 3);
            c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(va0, b0));
            c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(va0, b1));
            c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(va1, b0));
            c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(va1, b1));
            c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(va2, b0));
            c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(va2, b1));
            c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(va3, b0));
            c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(va3, b1));
          }
        }
        wasm_v128_store(result + (i + 0) * columns + j, c00);
        wasm_v128_store(result + (i + 0) * columns + j + 4, c01);
        wasm_v128_store(result + (i + 1) * columns + j, c10);
        wasm_v128_store(result + (i + 1) * columns + j + 4, c11);
        wasm_v128_store(result + (i + 2) * columns + j, c20);
        wasm_v128_store(result + (i + 2) * columns + j + 4, c21);
        wasm_v128_store(result + (i + 3) * columns + j, c30);
        wasm_v128_store(result + (i + 3) * columns + j + 4, c31);
#else
        float acc[4][8];
        for (std::size_t r = 0; r < 4; ++r)
          std::memcpy(acc[r], result + (i + r) * columns + j, 8 * sizeof(float));
        for (std::size_t p = 0; p < kc; ++p) {
          const float* bp = b_panel + p * 8;
          const float a0 =
              trans_a ? left[(p0 + p) * rows + (i + 0)] : left[(i + 0) * inner + p0 + p];
          const float a1 =
              trans_a ? left[(p0 + p) * rows + (i + 1)] : left[(i + 1) * inner + p0 + p];
          const float a2 =
              trans_a ? left[(p0 + p) * rows + (i + 2)] : left[(i + 2) * inner + p0 + p];
          const float a3 =
              trans_a ? left[(p0 + p) * rows + (i + 3)] : left[(i + 3) * inner + p0 + p];
          for (std::size_t c = 0; c < 8; ++c) {
            const float bv = bp[c];
            acc[0][c] += a0 * bv;
            acc[1][c] += a1 * bv;
            acc[2][c] += a2 * bv;
            acc[3][c] += a3 * bv;
          }
        }
        for (std::size_t r = 0; r < 4; ++r)
          std::memcpy(result + (i + r) * columns + j, acc[r], 8 * sizeof(float));
#endif
      }
      for (; i < rows; ++i) {
#if defined(__wasm_simd128__)
        v128_t c0 = wasm_v128_load(result + i * columns + j);
        v128_t c1 = wasm_v128_load(result + i * columns + j + 4);
        for (std::size_t p = 0; p < kc; ++p) {
          const float av = trans_a ? left[(p0 + p) * rows + i] : left[i * inner + p0 + p];
          const v128_t va = wasm_f32x4_splat(av);
          c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(va, wasm_v128_load(b_panel + p * 8)));
          c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(va, wasm_v128_load(b_panel + p * 8 + 4)));
        }
        wasm_v128_store(result + i * columns + j, c0);
        wasm_v128_store(result + i * columns + j + 4, c1);
#else
        float acc[8];
        std::memcpy(acc, result + i * columns + j, 8 * sizeof(float));
        for (std::size_t p = 0; p < kc; ++p) {
          const float av = trans_a ? left[(p0 + p) * rows + i] : left[i * inner + p0 + p];
          const float* bp = b_panel + p * 8;
          for (std::size_t c = 0; c < 8; ++c) acc[c] += av * bp[c];
        }
        std::memcpy(result + i * columns + j, acc, 8 * sizeof(float));
#endif
      }
    }
    if (j < columns) {
      const std::size_t rem = columns - j;
      for (std::size_t p = 0; p < kc; ++p) {
        std::memcpy(b_panel + p * 8, right + (p0 + p) * columns + j, rem * sizeof(float));
        for (std::size_t c = rem; c < 8; ++c) b_panel[p * 8 + c] = 0.0f;
      }
      for (std::size_t i = 0; i < rows; ++i) {
        float acc[8]{};
        std::memcpy(acc, result + i * columns + j, rem * sizeof(float));
#if defined(__wasm_simd128__)
        v128_t c0 = wasm_v128_load(acc);
        v128_t c1 = wasm_v128_load(acc + 4);
        for (std::size_t p = 0; p < kc; ++p) {
          const float av = trans_a ? left[(p0 + p) * rows + i] : left[i * inner + p0 + p];
          const v128_t va = wasm_f32x4_splat(av);
          c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(va, wasm_v128_load(b_panel + p * 8)));
          c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(va, wasm_v128_load(b_panel + p * 8 + 4)));
        }
        wasm_v128_store(acc, c0);
        wasm_v128_store(acc + 4, c1);
#else
        for (std::size_t p = 0; p < kc; ++p) {
          const float av = trans_a ? left[(p0 + p) * rows + i] : left[i * inner + p0 + p];
          const float* bp = b_panel + p * 8;
          for (std::size_t c = 0; c < rem; ++c) acc[c] += av * bp[c];
        }
#endif
        std::memcpy(result + i * columns + j, acc, rem * sizeof(float));
      }
    }
  }
}

/** Lightweight FP32 GEMM wrapper local to `xc.cpp`.
 * On native POSIX hosts with OpenBLAS local thread control, resolves
 * `cblas_sgemm` (or `scipy_cblas_sgemm`) via `dlsym` so multi-threaded XC
 * workers invoke single-threaded OpenBLAS SGEMM without modifying `cpu_linalg`.
 * On WASM SIMD128 (or if OpenBLAS SGEMM is unavailable), uses `simd_blocked_sgemm`.
 */
class RksGgaSgemm {
 public:
  void prepare() noexcept {
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
    if (tensor::cpu_openblas_built() && tensor::cpu_openblas_local_thread_control_built() &&
        tensor::resolve_cpu_linalg_provider({}) == tensor::CpuLinalgProvider::openblas) {
      const auto resolve_sym = [](const char* name) noexcept -> void* {
        if (void* p = dlsym(RTLD_DEFAULT, name)) return p;
        // When libgenerativeqc.so is loaded with RTLD_LOCAL (e.g. Python ctypes.CDLL),
        // symbols from its DT_NEEDED OpenBLAS library are not in RTLD_DEFAULT;
        // RTLD_NOLOAD searches this DSO's own dependency closure without reloading.
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&xc_fp32_proposal_enabled), &info) &&
            info.dli_fname) {
          if (void* handle = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD)) {
            void* p = dlsym(handle, name);
            dlclose(handle);
            if (p) return p;
          }
        }
        return nullptr;
      };
      sgemm_ = reinterpret_cast<SgemmFn>(resolve_sym("cblas_sgemm"));
      if (!sgemm_) sgemm_ = reinterpret_cast<SgemmFn>(resolve_sym("scipy_cblas_sgemm"));
      set_local_threads_ =
          reinterpret_cast<SetLocalThreadsFn>(resolve_sym("openblas_set_num_threads_local"));
      if (!set_local_threads_)
        set_local_threads_ = reinterpret_cast<SetLocalThreadsFn>(
            resolve_sym("scipy_openblas_set_num_threads_local"));
      if (!sgemm_ || !set_local_threads_) {
        sgemm_ = nullptr;
        set_local_threads_ = nullptr;
      }
    }
#endif
  }

  bool uses_blas() const noexcept {
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
    return sgemm_ != nullptr && set_local_threads_ != nullptr;
#else
    return false;
#endif
  }

  void operator()(char transpose_left, std::size_t rows, std::size_t columns, std::size_t inner,
                  const float* left, const float* right, float* result, float beta) const {
    if (rows == 0 || columns == 0) return;
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
    constexpr auto kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (sgemm_ && set_local_threads_ && rows <= kIntMax && columns <= kIntMax && inner <= kIntMax) {
      struct LocalThreadsGuard {
        SetLocalThreadsFn fn;
        int previous;
        LocalThreadsGuard(SetLocalThreadsFn f) : fn(f), previous(f(1)) {}
        ~LocalThreadsGuard() { (void)fn(previous); }
      } guard(set_local_threads_);
      constexpr int row_major = 101, no_transpose = 111, transpose = 112;
      const bool transposed = (transpose_left == 'T' || transpose_left == 't');
      sgemm_(row_major, transposed ? transpose : no_transpose, no_transpose, static_cast<int>(rows),
             static_cast<int>(columns), static_cast<int>(inner), 1.0f, left,
             static_cast<int>(transposed ? rows : inner), right, static_cast<int>(columns), beta,
             result, static_cast<int>(columns));
      return;
    }
#endif
    simd_blocked_sgemm(transpose_left, rows, columns, inner, left, right, result, beta);
  }

 private:
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
  using SgemmFn = void (*)(int, int, int, int, int, int, float, const float*, int, const float*,
                           int, float, float*, int);
  using SetLocalThreadsFn = int (*)(int);
  SgemmFn sgemm_{nullptr};
  SetLocalThreadsFn set_local_threads_{nullptr};
#endif
};

/** Pre-evaluation spatial AABB screener over `AoBasis::packed` records.
 * Computes exact per-AO squared-distance cutoffs once per XC call so spatially
 * localized grid tiles skip distant shells entirely via `AoBasis::evaluate`'s
 * native `ao_ids` selector.
 */
double ao_primitive_r2_cutoff(double alpha, double coeff, double max_weight, unsigned order,
                              double target_exp) {
  if (coeff == 0.0 || max_weight == 0.0) return -1.0;
  if (!(alpha > 0.0)) return std::numeric_limits<double>::infinity();
  double alpha_scale = 1.0;
  const double factor = 1.0 + 2.0 * alpha;
  for (unsigned d = 0; d < order; ++d) alpha_scale *= factor;
  const double pre = std::abs(coeff) * max_weight * alpha_scale;
  const double log_pre = pre > 1.0 ? std::log(pre) : 0.0;
  const double base = std::max(4.0, target_exp + log_pre);
  double u = base / alpha;
  u = std::max(4.0, base + 3.0 * std::log(1.0 + u)) / alpha;
  u = std::max(4.0, base + 3.0 * std::log(1.0 + u)) / alpha;
  return u;
}

class AoTileScreener {
 public:
  bool init(const AoBasis& basis, unsigned order, double target_exp) {
    const std::size_t expected_packed = 3 * basis.natom + 2 * basis.nprimitive + 16 * basis.nao;
    if (basis.natom == 0 || basis.nao == 0 || basis.packed.size() != expected_packed) return false;
    centers_ = basis.packed.data();
    natom_ = basis.natom;
    nao_ = basis.nao;
    const double* primitives = centers_ + 3 * basis.natom;
    const double* aos = primitives + 2 * basis.nprimitive;
    ao_atom_.resize(nao_);
    ao_r2_cut_.resize(nao_);
    for (std::size_t mu = 0; mu < nao_; ++mu) {
      const double* rec = aos + 16 * mu;
      const auto atom = static_cast<std::size_t>(rec[0]);
      const auto prim_begin = static_cast<std::size_t>(rec[1]);
      const auto prim_count = static_cast<std::size_t>(rec[2]);
      const auto term_count = static_cast<unsigned>(rec[3]);
      if (atom >= natom_ || prim_begin + prim_count > basis.nprimitive || term_count > 3U) {
        valid_ = false;
        return false;
      }
      double max_weight = 0.0;
      for (unsigned t = 0; t < term_count; ++t)
        (void)core::update_finite_max_abs(max_weight, rec[7 + 4 * t]);
      double r2_cut = -1.0;
      for (std::size_t p = prim_begin; p < prim_begin + prim_count; ++p) {
        const double cut = ao_primitive_r2_cutoff(primitives[2 * p], primitives[2 * p + 1],
                                                  max_weight, order, target_exp);
        if (cut > r2_cut) r2_cut = cut;
      }
      ao_atom_[mu] = static_cast<std::uint32_t>(atom);
      ao_r2_cut_[mu] = r2_cut;
    }
    valid_ = true;
    return true;
  }

  bool valid() const noexcept { return valid_; }

  void screen_tile(const double* points, std::size_t count, std::vector<double>& atom_min_r2,
                   std::vector<std::size_t>& active_ids) const {
    active_ids.clear();
    if (!valid_ || count == 0) return;
    double min_x = points[0], max_x = points[0];
    double min_y = points[1], max_y = points[1];
    double min_z = points[2], max_z = points[2];
    for (std::size_t p = 1; p < count; ++p) {
      const double x = points[3 * p + 0];
      const double y = points[3 * p + 1];
      const double z = points[3 * p + 2];
      if (x < min_x) min_x = x;
      if (x > max_x) max_x = x;
      if (y < min_y) min_y = y;
      if (y > max_y) max_y = y;
      if (z < min_z) min_z = z;
      if (z > max_z) max_z = z;
    }
    atom_min_r2.resize(natom_);
    for (std::size_t a = 0; a < natom_; ++a) {
      const double cx = centers_[3 * a + 0];
      const double cy = centers_[3 * a + 1];
      const double cz = centers_[3 * a + 2];
      const double dx = cx < min_x ? (min_x - cx) : (cx > max_x ? (cx - max_x) : 0.0);
      const double dy = cy < min_y ? (min_y - cy) : (cy > max_y ? (cy - max_y) : 0.0);
      const double dz = cz < min_z ? (min_z - cz) : (cz > max_z ? (cz - max_z) : 0.0);
      atom_min_r2[a] = dx * dx + dy * dy + dz * dz;
    }
    for (std::size_t mu = 0; mu < nao_; ++mu) {
      if (atom_min_r2[ao_atom_[mu]] < ao_r2_cut_[mu]) active_ids.push_back(mu);
    }
  }

 private:
  const double* centers_{nullptr};
  std::size_t natom_{};
  std::size_t nao_{};
  std::vector<std::uint32_t> ao_atom_;
  std::vector<double> ao_r2_cut_;
  bool valid_{false};
};

/** Exact FP64 pair-sum feature evaluation on a compressed active-AO subset.
 * When a contiguous symmetric `m x m` density submatrix `d_sub` is already
 * available, reads it directly without indirect indexing; otherwise indexes
 * `full_density` via `ids`. Skips identically-zero basis functions on sparse
 * tail points.
 */
std::array<double, 5> rks_features_indexed(
    const double* phi, const std::array<const double*, 3>& derivatives, const std::size_t* ids,
    const double* d_sub, std::size_t m, const std::vector<double>& full_density, std::size_t full_n,
    const scf::OccupiedDensityFactor* factor, unsigned ingredient_mask) {
  if (!ids) return rks_features(phi, derivatives, m, full_density, factor, ingredient_mask);
  std::array<double, 5> features{};
  const bool need_first = (ingredient_mask & 14U) != 0;
  const bool need_tau = (ingredient_mask & 8U) != 0;
  for (std::size_t a = 0; a < m; ++a) {
    const double phi_a = phi[a];
    const double dx_a = need_first ? derivatives[0][a] : 0.0;
    const double dy_a = need_first ? derivatives[1][a] : 0.0;
    const double dz_a = need_first ? derivatives[2][a] : 0.0;
    if (phi_a == 0.0 && dx_a == 0.0 && dy_a == 0.0 && dz_a == 0.0) continue;
    const double* d_row = d_sub ? (d_sub + a * m) : nullptr;
    const std::size_t ga = d_sub ? 0 : ids[a];
    const double* full_row_a = d_sub ? nullptr : (full_density.data() + ga * full_n);
    const double diag = d_sub ? d_row[a] : full_row_a[ga];
    features[0] += phi_a * diag * phi_a;
    if (need_first) {
      const double two_phi_diag = 2.0 * phi_a * diag;
      features[1] += dx_a * two_phi_diag;
      features[2] += dy_a * two_phi_diag;
      features[3] += dz_a * two_phi_diag;
    }
    if (need_tau) features[4] += 0.5 * (dx_a * dx_a + dy_a * dy_a + dz_a * dz_a) * diag;
    for (std::size_t b = a + 1; b < m; ++b) {
      const double phi_b = phi[b];
      const double pair_density =
          d_sub ? (2.0 * d_row[b]) : (full_row_a[ids[b]] + full_density[ids[b] * full_n + ga]);
      features[0] += phi_a * pair_density * phi_b;
      if (need_first) {
        const double dx_b = derivatives[0][b];
        const double dy_b = derivatives[1][b];
        const double dz_b = derivatives[2][b];
        features[1] += (dx_a * phi_b + phi_a * dx_b) * pair_density;
        features[2] += (dy_a * phi_b + phi_a * dy_b) * pair_density;
        features[3] += (dz_a * phi_b + phi_a * dz_b) * pair_density;
        if (need_tau) features[4] += 0.5 * (dx_a * dx_b + dy_a * dy_b + dz_a * dz_b) * pair_density;
      }
    }
  }
  return features;
}

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
constexpr std::size_t kHostXcParallelMinWork = 4096;

constexpr std::size_t host_xc_parallel_scratch_budget() noexcept {
#ifdef __EMSCRIPTEN__
  return 24U << 20;
#else
  return 256U << 20;
#endif
}
#endif

/** Project (rho, grad rho, tau) for a tile of `count` grid points using a single
 * reusable `count x n` GEMM panel buffer.
 *
 * Uses exact symmetric-density identities:
 *   rho(r)    = sum_mu phi_mu(r) (Phi D)_{r, mu}
 *   grad_k(r) = 2 * sum_mu (d_k phi_mu)(r) (Phi D)_{r, mu}
 *   tau(r)    = 0.5 * sum_{k=0}^2 sum_mu (d_k phi_mu)(r) (d_k Phi D)_{r, mu}
 *
 * `projected_ok[p]` codes:
 *   0 = roundoff-guarded fallback required (caller runs scalar FP64 `rks_features`)
 *   1 = valid nonzero projected features
 *   2 = exact zero AO point (`phi == 0` and `dphi == 0`), avoiding O(N^2) fallback
 */
void project_semilocal_tile_features(const RksGgaGemm& gemm, const double* phi_tile,
                                     const std::array<const double*, 3>& jet_tiles,
                                     std::size_t count, std::size_t n, const double* density_ptr,
                                     double density_norm, bool need_first, bool need_tau,
                                     double* panel, double* features_out,
                                     std::uint8_t* projected_ok, double* dphi_norm2) {
  constexpr double eps = std::numeric_limits<double>::epsilon();
  gemm('N', count, n, n, phi_tile, density_ptr, panel, 0.0);
  bool any_ok = false;
  for (std::size_t p = 0; p < count; ++p) {
    const double* phi = phi_tile + p * n;
    const double* proj = panel + p * n;
    double rho = 0.0;
    double phi_norm_sq = 0.0;
    for (std::size_t mu = 0; mu < n; ++mu) {
      rho += phi[mu] * proj[mu];
      phi_norm_sq += phi[mu] * phi[mu];
    }
    if (phi_norm_sq == 0.0) {
      bool zero_dphi = true;
      if (need_first) {
        const double* dx = jet_tiles[0] + p * n;
        const double* dy = jet_tiles[1] + p * n;
        const double* dz = jet_tiles[2] + p * n;
        for (std::size_t mu = 0; mu < n; ++mu) {
          if (dx[mu] != 0.0 || dy[mu] != 0.0 || dz[mu] != 0.0) {
            zero_dphi = false;
            break;
          }
        }
      }
      if (zero_dphi) {
        projected_ok[p] = 2;
        double* feat = features_out + 5 * p;
        feat[0] = feat[1] = feat[2] = feat[3] = feat[4] = 0.0;
        continue;
      }
    }
    const double roundoff = 64.0 * eps * static_cast<double>(n) * density_norm * phi_norm_sq;
    if (!std::isfinite(roundoff) || !std::isfinite(rho) || rho <= std::max(1.0e-100, roundoff)) {
      projected_ok[p] = 0;
      continue;
    }
    projected_ok[p] = 1;
    any_ok = true;
    double* feat = features_out + 5 * p;
    feat[0] = rho;
    if (need_first) {
      const double* dx = jet_tiles[0] + p * n;
      const double* dy = jet_tiles[1] + p * n;
      const double* dz = jet_tiles[2] + p * n;
      double gx = 0.0;
      double gy = 0.0;
      double gz = 0.0;
      for (std::size_t mu = 0; mu < n; ++mu) {
        const double pr = proj[mu];
        gx += dx[mu] * pr;
        gy += dy[mu] * pr;
        gz += dz[mu] * pr;
      }
      feat[1] = 2.0 * gx;
      feat[2] = 2.0 * gy;
      feat[3] = 2.0 * gz;
    } else {
      feat[1] = feat[2] = feat[3] = 0.0;
    }
    feat[4] = 0.0;
  }
  if (!need_tau || !any_ok) return;

  std::fill_n(dphi_norm2, count, 0.0);
  for (unsigned axis = 0; axis < 3; ++axis) {
    const double* dk_tile = jet_tiles[axis];
    gemm('N', count, n, n, dk_tile, density_ptr, panel, 0.0);
    for (std::size_t p = 0; p < count; ++p) {
      if (projected_ok[p] != 1) continue;
      const double* dk = dk_tile + p * n;
      const double* pk = panel + p * n;
      double dot_k = 0.0;
      double norm2_k = 0.0;
      for (std::size_t mu = 0; mu < n; ++mu) {
        dot_k += dk[mu] * pk[mu];
        norm2_k += dk[mu] * dk[mu];
      }
      features_out[5 * p + 4] += 0.5 * dot_k;
      dphi_norm2[p] += norm2_k;
    }
  }
  for (std::size_t p = 0; p < count; ++p) {
    if (projected_ok[p] != 1) continue;
    const double tau = features_out[5 * p + 4];
    // tau carries a 1/2 factor relative to sum_k dphi_k^T D dphi_k.
    const double tau_roundoff = 32.0 * eps * static_cast<double>(n) * density_norm * dphi_norm2[p];
    if (!std::isfinite(tau_roundoff) || !std::isfinite(tau) ||
        tau <= std::max(1.0e-100, tau_roundoff))
      projected_ok[p] = 0;
  }
}

/** FP32-proposal variant of `project_semilocal_tile_features`.
 * Runs the `count x n` x `n x n` matrix products in FP32 (`sgemm`), accumulates
 * dot products and density features in FP64, and enforces strict FP32 roundoff
 * and Weizsacker (`tau >= tau_W`) guards so any cancellation-prone point falls
 * back individually to exact FP64 `rks_features_indexed`.
 */
void project_semilocal_tile_features_fp32(const RksGgaSgemm& sgemm, const float* phi_f32,
                                          const std::array<const float*, 3>& jet_f32,
                                          const std::uint8_t* point_exact_zero, std::size_t count,
                                          std::size_t n, const float* density_f32,
                                          double density_norm, bool need_first, bool need_tau,
                                          float* panel_f32, double* features_out,
                                          std::uint8_t* projected_ok, double* dphi_norm2) {
  constexpr double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
  sgemm('N', count, n, n, phi_f32, density_f32, panel_f32, 0.0f);
  bool any_ok = false;
  for (std::size_t p = 0; p < count; ++p) {
    if (point_exact_zero[p]) {
      projected_ok[p] = 2;
      double* feat = features_out + 5 * p;
      feat[0] = feat[1] = feat[2] = feat[3] = feat[4] = 0.0;
      continue;
    }
    const float* phi = phi_f32 + p * n;
    const float* proj = panel_f32 + p * n;
    double rho = 0.0;
    double phi_norm_sq = 0.0;
    for (std::size_t mu = 0; mu < n; ++mu) {
      const double ph = static_cast<double>(phi[mu]);
      rho += ph * static_cast<double>(proj[mu]);
      phi_norm_sq += ph * ph;
    }
    // Only take the vacuum shortcut when FP32 norms prove both rho and (for
    // meta-GGAs) tau are strictly below every XC functional's 1e-56 cutoff,
    // accounting for FP32 subnormal underflow (FLT_TRUE_MIN^2 ~ 2e-90).
    // Any other tiny-phi point falls back to exact FP64 scalar evaluation so
    // nonzero density tails or nodal-plane kinetic density are never zeroed.
    if (phi_norm_sq <= 1.0e-30) {
      constexpr double kF32UnderflowSq = 1.0e-88;
      const double rho_upper =
          density_norm * (phi_norm_sq + static_cast<double>(n) * kF32UnderflowSq);
      bool vacuum_proven = std::isfinite(rho_upper) && rho_upper <= 1.0e-56;
      if (vacuum_proven && need_tau) {
        double dphi_norm_sq = 0.0;
        for (unsigned axis = 0; axis < 3; ++axis) {
          const float* dk = jet_f32[axis] + p * n;
          for (std::size_t mu = 0; mu < n; ++mu) {
            const double dv = static_cast<double>(dk[mu]);
            dphi_norm_sq += dv * dv;
          }
        }
        const double tau_upper =
            0.5 * density_norm * (dphi_norm_sq + 3.0 * static_cast<double>(n) * kF32UnderflowSq);
        vacuum_proven = std::isfinite(tau_upper) && tau_upper <= 1.0e-56;
      }
      if (vacuum_proven) {
        projected_ok[p] = 2;
        double* feat = features_out + 5 * p;
        feat[0] = feat[1] = feat[2] = feat[3] = feat[4] = 0.0;
      } else {
        projected_ok[p] = 0;
      }
      continue;
    }
    const double roundoff =
        4.0 * flt_eps * std::sqrt(static_cast<double>(n)) * density_norm * phi_norm_sq;
    if (!std::isfinite(roundoff) || !std::isfinite(rho) || rho <= std::max(1.0e-24, roundoff)) {
      projected_ok[p] = 0;
      continue;
    }
    projected_ok[p] = 1;
    any_ok = true;
    double* feat = features_out + 5 * p;
    feat[0] = rho;
    if (need_first) {
      const float* dx = jet_f32[0] + p * n;
      const float* dy = jet_f32[1] + p * n;
      const float* dz = jet_f32[2] + p * n;
      double gx = 0.0;
      double gy = 0.0;
      double gz = 0.0;
      for (std::size_t mu = 0; mu < n; ++mu) {
        const double pr = static_cast<double>(proj[mu]);
        gx += static_cast<double>(dx[mu]) * pr;
        gy += static_cast<double>(dy[mu]) * pr;
        gz += static_cast<double>(dz[mu]) * pr;
      }
      feat[1] = 2.0 * gx;
      feat[2] = 2.0 * gy;
      feat[3] = 2.0 * gz;
    } else {
      feat[1] = feat[2] = feat[3] = 0.0;
    }
    feat[4] = 0.0;
  }
  if (!need_tau || !any_ok) return;

  std::fill_n(dphi_norm2, count, 0.0);
  for (unsigned axis = 0; axis < 3; ++axis) {
    const float* dk_tile = jet_f32[axis];
    sgemm('N', count, n, n, dk_tile, density_f32, panel_f32, 0.0f);
    for (std::size_t p = 0; p < count; ++p) {
      if (projected_ok[p] != 1) continue;
      const float* dk = dk_tile + p * n;
      const float* pk = panel_f32 + p * n;
      double dot_k = 0.0;
      double norm2_k = 0.0;
      for (std::size_t mu = 0; mu < n; ++mu) {
        const double dv = static_cast<double>(dk[mu]);
        dot_k += dv * static_cast<double>(pk[mu]);
        norm2_k += dv * dv;
      }
      features_out[5 * p + 4] += 0.5 * dot_k;
      dphi_norm2[p] += norm2_k;
    }
  }
  for (std::size_t p = 0; p < count; ++p) {
    if (projected_ok[p] != 1) continue;
    const double* feat = features_out + 5 * p;
    const double tau = feat[4];
    const double tau_roundoff =
        4.0 * flt_eps * std::sqrt(static_cast<double>(n)) * density_norm * dphi_norm2[p];
    const double g2 = feat[1] * feat[1] + feat[2] * feat[2] + feat[3] * feat[3];
    const double tau_w = g2 / (8.0 * feat[0]);
    // Fall back to exact FP64 if tau is near cancellation or dips below the
    // physical Weizsacker lower bound (preventing false meta-GGA domain errors).
    if (!std::isfinite(tau_roundoff) || !std::isfinite(tau) || !std::isfinite(tau_w) ||
        tau <= std::max(1.0e-24, tau_roundoff) || tau < tau_w)
      projected_ok[p] = 0;
  }
}

/** Assemble a tile's XC potential contribution into an unsymmetrized accumulator
 * `potential` that will be finalized by `finish_gga_potential` (V <- V + V^T).
 *
 * Uses a single reusable `count x n` workspace `panel`:
 *   - W0[p, mu] = 0.5 * w_rho[p] * phi[p, mu] + sum_k w_grad[p, k] * d_k phi[p, mu]
 *     -> V += Phi^T W0  (after V + V^T: w_rho phi phi^T + w_grad (phi dphi^T + dphi phi^T))
 *   - Wk[p, mu] = 0.5 * w_kin[p] * d_k phi[p, mu]
 *     -> V += (d_k Phi)^T Wk  (after V + V^T: w_kin (d_k phi) (d_k phi)^T)
 */
void assemble_semilocal_tile_potential(const RksGgaGemm& gemm, const double* phi_tile,
                                       const std::array<const double*, 3>& jet_tiles,
                                       std::size_t count, std::size_t n, bool need_first,
                                       bool need_tau, const double* w_rho, const double* w_grad,
                                       const double* w_kin, bool any_rho_grad, bool any_kin,
                                       double* panel, double* potential, double beta_init = 1.0) {
  bool first_write = (beta_init == 0.0);
  if (any_rho_grad) {
    for (std::size_t p = 0; p < count; ++p) {
      const double* phi = phi_tile + p * n;
      double* row = panel + p * n;
      const double half_rho = 0.5 * w_rho[p];
      if (need_first) {
        const double gx = w_grad[3 * p + 0];
        const double gy = w_grad[3 * p + 1];
        const double gz = w_grad[3 * p + 2];
        const double* dx = jet_tiles[0] + p * n;
        const double* dy = jet_tiles[1] + p * n;
        const double* dz = jet_tiles[2] + p * n;
        for (std::size_t mu = 0; mu < n; ++mu)
          row[mu] = half_rho * phi[mu] + gx * dx[mu] + gy * dy[mu] + gz * dz[mu];
      } else {
        for (std::size_t mu = 0; mu < n; ++mu) row[mu] = half_rho * phi[mu];
      }
    }
    gemm('T', n, n, count, phi_tile, panel, potential, first_write ? 0.0 : 1.0);
    first_write = false;
  }
  if (need_tau && any_kin) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      const double* dk_tile = jet_tiles[axis];
      for (std::size_t p = 0; p < count; ++p) {
        const double half_kin = 0.5 * w_kin[p];
        const double* dk = dk_tile + p * n;
        double* row = panel + p * n;
        if (half_kin == 0.0) {
          std::fill_n(row, n, 0.0);
        } else {
          for (std::size_t mu = 0; mu < n; ++mu) row[mu] = half_kin * dk[mu];
        }
      }
      gemm('T', n, n, count, dk_tile, panel, potential, first_write ? 0.0 : 1.0);
      first_write = false;
    }
  }
  if (first_write) std::fill_n(potential, n * n, 0.0);
}

/** FP32-proposal variant of `assemble_semilocal_tile_potential`.
 * Returns `false` (leaving `acc_potential` untouched) if any weight exceeds
 * safe FP32 range (`1e15`), signaling the caller to run exact FP64 assembly.
 */
bool assemble_semilocal_tile_potential_fp32(
    const RksGgaSgemm& sgemm, const float* phi_f32, const std::array<const float*, 3>& jet_f32,
    std::size_t count, std::size_t m, bool need_first, bool need_tau, const double* w_rho,
    const double* w_grad, const double* w_kin, bool any_rho_grad, bool any_kin, float* panel_f32,
    float* v_f32, const std::size_t* active_ids, std::size_t full_n, double* acc_potential) {
  if (!any_rho_grad && !(need_tau && any_kin)) return true;
  constexpr double kMaxSafeWeight = 1.0e15;
  for (std::size_t p = 0; p < count; ++p) {
    if (!std::isfinite(w_rho[p]) || std::abs(w_rho[p]) > kMaxSafeWeight) return false;
    if (need_first) {
      for (unsigned k = 0; k < 3; ++k)
        if (!std::isfinite(w_grad[3 * p + k]) || std::abs(w_grad[3 * p + k]) > kMaxSafeWeight)
          return false;
    }
    if (need_tau && (!std::isfinite(w_kin[p]) || std::abs(w_kin[p]) > kMaxSafeWeight)) return false;
  }
  bool first_write = true;
  if (any_rho_grad) {
    for (std::size_t p = 0; p < count; ++p) {
      const float* phi = phi_f32 + p * m;
      float* row = panel_f32 + p * m;
      const float half_rho = static_cast<float>(0.5 * w_rho[p]);
      if (need_first) {
        const float gx = static_cast<float>(w_grad[3 * p + 0]);
        const float gy = static_cast<float>(w_grad[3 * p + 1]);
        const float gz = static_cast<float>(w_grad[3 * p + 2]);
        const float* dx = jet_f32[0] + p * m;
        const float* dy = jet_f32[1] + p * m;
        const float* dz = jet_f32[2] + p * m;
        for (std::size_t mu = 0; mu < m; ++mu)
          row[mu] = half_rho * phi[mu] + gx * dx[mu] + gy * dy[mu] + gz * dz[mu];
      } else {
        for (std::size_t mu = 0; mu < m; ++mu) row[mu] = half_rho * phi[mu];
      }
    }
    sgemm('T', m, m, count, phi_f32, panel_f32, v_f32, first_write ? 0.0f : 1.0f);
    first_write = false;
  }
  if (need_tau && any_kin) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      const float* dk_tile = jet_f32[axis];
      for (std::size_t p = 0; p < count; ++p) {
        const float half_kin = static_cast<float>(0.5 * w_kin[p]);
        const float* dk = dk_tile + p * m;
        float* row = panel_f32 + p * m;
        if (half_kin == 0.0f) {
          std::fill_n(row, m, 0.0f);
        } else {
          for (std::size_t mu = 0; mu < m; ++mu) row[mu] = half_kin * dk[mu];
        }
      }
      sgemm('T', m, m, count, dk_tile, panel_f32, v_f32, first_write ? 0.0f : 1.0f);
      first_write = false;
    }
  }
  if (first_write) return true;
  if (active_ids) {
    for (std::size_t a = 0; a < m; ++a) {
      double* dst_row = acc_potential + active_ids[a] * full_n;
      const float* src_row = v_f32 + a * m;
      for (std::size_t b = 0; b < m; ++b) dst_row[active_ids[b]] += static_cast<double>(src_row[b]);
    }
  } else {
    const std::size_t nn = m * m;
    for (std::size_t idx = 0; idx < nn; ++idx)
      acc_potential[idx] += static_cast<double>(v_f32[idx]);
  }
  return true;
}

/** Scatter an `m x m` compressed-AO potential submatrix back into `full_n x full_n`. */
void scatter_active_potential(const double* v_sub, const std::size_t* active_ids, std::size_t m,
                              std::size_t full_n, double* acc_potential) noexcept {
  for (std::size_t a = 0; a < m; ++a) {
    double* dst_row = acc_potential + active_ids[a] * full_n;
    const double* src_row = v_sub + a * m;
    for (std::size_t b = 0; b < m; ++b) dst_row[active_ids[b]] += src_row[b];
  }
}

/** Gather an `m x m` symmetric density submatrix in FP64 or FP32. */
template <typename Real>
void gather_active_density(const std::vector<double>& full_density, std::size_t full_n,
                           const std::size_t* active_ids, std::size_t m, std::vector<Real>& d_sub) {
  d_sub.resize(m * m);
  for (std::size_t a = 0; a < m; ++a) {
    const double* src_row = full_density.data() + active_ids[a] * full_n;
    Real* dst_row = d_sub.data() + a * m;
    for (std::size_t b = 0; b < m; ++b) dst_row[b] = static_cast<Real>(src_row[active_ids[b]]);
  }
}

/** Convert an FP64 `(n_jets x count x m)` AO tile to FP32 and mark exact-zero
 * points. Returns `false` if any entry is nonfinite or exceeds `1e18` (safe
 * FP32 squaring limit), signaling an exact FP64 fallback for the tile.
 */
bool pack_tile_ao_f32(const double* phi_tile, const std::array<const double*, 3>& jet_tiles,
                      std::size_t count, std::size_t m, bool need_first, std::vector<float>& ao_f32,
                      std::vector<std::uint8_t>& point_exact_zero) {
  constexpr double kMaxSafeAo = 1.0e18;
  const std::size_t n_jets = need_first ? 4U : 1U;
  ao_f32.resize(n_jets * count * m);
  point_exact_zero.assign(count, 1U);
  for (std::size_t p = 0; p < count; ++p) {
    const double* src = phi_tile + p * m;
    float* dst = ao_f32.data() + p * m;
    double row_sum_abs = 0.0;
    for (std::size_t mu = 0; mu < m; ++mu) {
      const double v = src[mu];
      row_sum_abs += std::abs(v);
      dst[mu] = static_cast<float>(v);
    }
    if (!(row_sum_abs <= kMaxSafeAo * static_cast<double>(m))) return false;
    if (row_sum_abs != 0.0) point_exact_zero[p] = 0U;
  }
  if (need_first) {
    for (unsigned k = 0; k < 3; ++k) {
      float* jet_dst_base = ao_f32.data() + (k + 1) * count * m;
      for (std::size_t p = 0; p < count; ++p) {
        const double* src = jet_tiles[k] + p * m;
        float* dst = jet_dst_base + p * m;
        double row_sum_abs = 0.0;
        for (std::size_t mu = 0; mu < m; ++mu) {
          const double v = src[mu];
          row_sum_abs += std::abs(v);
          dst[mu] = static_cast<float>(v);
        }
        if (!(row_sum_abs <= kMaxSafeAo * static_cast<double>(m))) return false;
        if (row_sum_abs != 0.0) point_exact_zero[p] = 0U;
      }
    }
  }
  return true;
}

/** Select active AO columns for a tile and pack compact `(count x m)` jets
 * when compression is beneficial (`n_eval < full_n || m < 3/4 * full_n`).
 * Returns `m` (0 means exact-zero tile). If uncompressed, `out_active_ids` is
 * set to `nullptr` and `out_phi`/`out_jets` alias the input tile directly.
 */
std::size_t prepare_active_ao_tile(
    const double* eval_phi, const std::array<const double*, 3>& eval_jets, std::size_t count,
    std::size_t n_eval, std::size_t full_n, const std::size_t* eval_ids, bool need_first,
    bool need_tau, bool fp32_tol, std::vector<double>& col_max,
    std::vector<std::size_t>& local_keep, std::vector<std::size_t>& active_ids,
    std::vector<double>& ao_compact, const double*& out_phi, std::array<const double*, 3>& out_jets,
    const std::size_t*& out_active_ids) {
  col_max.assign(n_eval, 0.0);
  double global_max = 0.0;
  for (std::size_t p = 0; p < count; ++p) {
    const double* phi = eval_phi + p * n_eval;
    for (std::size_t c = 0; c < n_eval; ++c) {
      const double a = std::abs(phi[c]);
      if (a > col_max[c]) col_max[c] = a;
    }
    if (need_first) {
      for (unsigned k = 0; k < 3; ++k) {
        const double* dk = eval_jets[k] + p * n_eval;
        for (std::size_t c = 0; c < n_eval; ++c) {
          const double a = std::abs(dk[c]);
          if (a > col_max[c]) col_max[c] = a;
        }
      }
    }
  }
  for (std::size_t c = 0; c < n_eval; ++c)
    if (col_max[c] > global_max) global_max = col_max[c];

  if (global_max == 0.0) {
    active_ids.clear();
    out_phi = nullptr;
    out_jets = {};
    out_active_ids = nullptr;
    return 0;
  }

  const double base_tol = fp32_tol ? 1.0e-7 : 1.0e-14;
  const double col_tol = std::min(base_tol, base_tol * global_max);
  local_keep.clear();
  active_ids.clear();
  for (std::size_t c = 0; c < n_eval; ++c) {
    if (col_max[c] > col_tol) {
      local_keep.push_back(c);
      active_ids.push_back(eval_ids ? eval_ids[c] : c);
    }
  }
  const std::size_t m = active_ids.size();
  if (m == 0) {
    out_phi = nullptr;
    out_jets = {};
    out_active_ids = nullptr;
    return 0;
  }

  // If pre-screening already evaluated the tile, only repack when the dropped
  // columns save enough GEMM FLOPs to beat the repack copy (8 GEMMs/tile for
  // meta-GGA vs 2 GEMMs/tile for GGA/LDA).
  const std::size_t eval_keep_threshold = need_tau ? (7 * n_eval) / 8 : (3 * n_eval) / 4;
  if (eval_ids && m >= eval_keep_threshold) {
    out_phi = eval_phi;
    out_jets = eval_jets;
    out_active_ids = eval_ids;
    return n_eval;
  }

  // If no pre-screening happened and >= 75% of AOs remain active, skip packing
  // and run directly on the full contiguous `count x full_n` tile.
  if (!eval_ids && m >= (3 * full_n) / 4) {
    out_phi = eval_phi;
    out_jets = eval_jets;
    out_active_ids = nullptr;
    return full_n;
  }

  // Pack surviving columns into contiguous `(n_jets x count x m)`.
  const std::size_t n_jets = need_first ? 4U : 1U;
  ao_compact.resize(n_jets * count * m);
  for (std::size_t p = 0; p < count; ++p) {
    const double* src = eval_phi + p * n_eval;
    double* dst = ao_compact.data() + p * m;
    for (std::size_t j = 0; j < m; ++j) dst[j] = src[local_keep[j]];
  }
  out_phi = ao_compact.data();
  if (need_first) {
    for (unsigned k = 0; k < 3; ++k) {
      double* dst_base = ao_compact.data() + (k + 1) * count * m;
      for (std::size_t p = 0; p < count; ++p) {
        const double* src = eval_jets[k] + p * n_eval;
        double* dst = dst_base + p * m;
        for (std::size_t j = 0; j < m; ++j) dst[j] = src[local_keep[j]];
      }
      out_jets[k] = dst_base;
    }
  } else {
    out_jets = {};
  }
  out_active_ids = active_ids.data();
  return m;
}

bool convert_density_to_f32(const std::vector<double>& density, std::vector<float>& out) {
  constexpr double kMaxSafeDensity = 1.0e18;
  out.resize(density.size());
  for (std::size_t i = 0; i < density.size(); ++i) {
    const double v = density[i];
    if (!std::isfinite(v) || std::abs(v) > kMaxSafeDensity) return false;
    out[i] = static_cast<float>(v);
  }
  return true;
}

struct RksTileScratch {
  std::vector<double> ao;
  std::vector<double> panel;
  std::vector<double> features;
  std::vector<std::uint8_t> projected;
  std::vector<double> dphi_norm2;
  std::vector<double> w_rho;
  std::vector<double> w_grad;
  std::vector<double> w_kin;
  // Active-AO screening / compression scratch (only used when !cpu_resource_observation.active).
  std::vector<double> atom_min_r2;
  std::vector<std::size_t> pre_active;
  std::vector<double> col_max;
  std::vector<std::size_t> local_keep;
  std::vector<std::size_t> active_ids;
  std::vector<double> ao_compact;
  std::vector<double> d_sub;
  std::vector<double> v_sub;
  // FP32 proposal scratch (only used when use_fp32 == true).
  std::vector<float> ao_f32;
  std::vector<float> panel_f32;
  std::vector<float> d_sub_f32;
  std::vector<float> v_f32;
  std::vector<std::uint8_t> point_exact_zero;

  void prepare(std::size_t max_points, std::size_t panel_elems, bool use_panel, bool has_projection,
               bool need_first, bool need_tau, bool use_fp32) {
    if (!use_panel) return;
    if (use_fp32) {
      panel_f32.resize(panel_elems);
    } else {
      panel.resize(panel_elems);
    }
    w_rho.resize(max_points);
    if (need_first) w_grad.resize(3 * max_points);
    if (need_tau) w_kin.resize(max_points);
    if (has_projection) {
      features.resize(5 * max_points);
      projected.resize(max_points);
      if (need_tau) dphi_norm2.resize(max_points);
    }
  }
};

struct UksTileScratch {
  std::vector<double> ao;
  std::vector<double> panel;
  std::array<std::vector<double>, 2> features;
  std::array<std::vector<std::uint8_t>, 2> projected;
  std::vector<double> dphi_norm2;
  std::array<std::vector<double>, 2> w_rho;
  std::array<std::vector<double>, 2> w_grad;
  std::array<std::vector<double>, 2> w_kin;
  // Active-AO screening / compression scratch.
  std::vector<double> atom_min_r2;
  std::vector<std::size_t> pre_active;
  std::vector<double> col_max;
  std::vector<std::size_t> local_keep;
  std::vector<std::size_t> active_ids;
  std::vector<double> ao_compact;
  std::array<std::vector<double>, 2> d_sub;
  std::vector<double> v_sub;
  // FP32 proposal scratch.
  std::vector<float> ao_f32;
  std::vector<float> panel_f32;
  std::array<std::vector<float>, 2> d_sub_f32;
  std::vector<float> v_f32;
  std::vector<std::uint8_t> point_exact_zero;

  void prepare(std::size_t max_points, std::size_t panel_elems, bool use_panel,
               const std::array<std::optional<double>, 2>& projection_norm, bool need_first,
               bool need_tau, bool use_fp32) {
    if (!use_panel) return;
    if (use_fp32) {
      panel_f32.resize(panel_elems);
    } else {
      panel.resize(panel_elems);
    }
    if (need_tau && (projection_norm[0] || projection_norm[1])) dphi_norm2.resize(max_points);
    for (unsigned spin = 0; spin < 2; ++spin) {
      w_rho[spin].resize(max_points);
      if (need_first) w_grad[spin].resize(3 * max_points);
      if (need_tau) w_kin[spin].resize(max_points);
      if (projection_norm[spin]) {
        features[spin].resize(5 * max_points);
        projected[spin].resize(max_points);
      }
    }
  }
};

#ifdef __EMSCRIPTEN__
template <class EvalType, class InScalar, class OutScalar>
bool run_external_rks_point_xc(const EvalType& eval,
                               RestrictedSemilocalPointEvaluator restricted_fn, bool need_first,
                               bool need_tau, std::size_t npts, const InScalar* features,
                               const double* grid_weights, OutScalar* out_xc_weights,
                               double& out_energy, double& out_electrons) noexcept {
  try {
    constexpr std::size_t kChunk = 512;
    const std::size_t nchunks = (npts + kChunk - 1) / kChunk;
    const unsigned nthreads = runtime::web_threads::worker_count(nchunks);
    std::vector<double> thread_e(nthreads, 0.0);
    std::vector<double> thread_n(nthreads, 0.0);
    std::atomic<bool> failed{false};
    const auto worker_body = [&](unsigned tid, unsigned total_workers) {
      try {
        double local_e = 0.0;
        double local_n = 0.0;
        for (std::size_t c = tid; c < nchunks; c += total_workers) {
          if (failed.load(std::memory_order_relaxed)) return;
          const std::size_t begin = c * kChunk;
          const std::size_t end = std::min(begin + kChunk, npts);
          for (std::size_t g = begin; g < end; ++g) {
            const double w = grid_weights[g];
            const double raw_rho = static_cast<double>(features[5 * g + 0]);
            const double gx = need_first ? static_cast<double>(features[5 * g + 1]) : 0.0;
            const double gy = need_first ? static_cast<double>(features[5 * g + 2]) : 0.0;
            const double gz = need_first ? static_cast<double>(features[5 * g + 3]) : 0.0;
            const double raw_tau = need_tau ? static_cast<double>(features[5 * g + 4]) : 0.0;
            // Reject any nonfinite input feature used by the functional before
            // applying the finite negative-tail clamp so invalid GPU Pass-A
            // features always fail closed to CPU fallback.
            if (!std::isfinite(w) || !std::isfinite(raw_rho) ||
                (need_first && (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz))) ||
                (need_tau && !std::isfinite(raw_tau))) {
              failed.store(true, std::memory_order_relaxed);
              return;
            }
            const double rho_tot = raw_rho > 0.0 ? raw_rho : 0.0;
            const double tau_tot = raw_tau > 0.0 ? raw_tau : 0.0;
            local_n += w * rho_tot;

            double e = 0.0, vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vk = 0.0;
            if (rho_tot > 0.0) {
              if (restricted_fn) {
                const double grad[3]{gx, gy, gz};
                const auto xc = restricted_fn(rho_tot, grad, tau_tot);
                e = xc.energy;
                vr = xc.rho;
                if (need_first) {
                  vgx = xc.gradient[0];
                  vgy = xc.gradient[1];
                  vgz = xc.gradient[2];
                }
                if (need_tau) vk = xc.kinetic;
              } else {
                const double rho[2]{0.5 * rho_tot, 0.5 * rho_tot};
                const double grad[2][3]{
                    {0.5 * gx, 0.5 * gy, 0.5 * gz},
                    {0.5 * gx, 0.5 * gy, 0.5 * gz},
                };
                const double tau[2]{0.5 * tau_tot, 0.5 * tau_tot};
                const auto xc = eval(rho, grad, tau);
                e = xc.energy;
                vr = 0.5 * (xc.rho[0] + xc.rho[1]);
                if (need_first) {
                  vgx = 0.5 * (xc.gradient[0][0] + xc.gradient[1][0]);
                  vgy = 0.5 * (xc.gradient[0][1] + xc.gradient[1][1]);
                  vgz = 0.5 * (xc.gradient[0][2] + xc.gradient[1][2]);
                }
                if (need_tau) vk = 0.5 * (xc.kinetic[0] + xc.kinetic[1]);
              }
            }
            if (!std::isfinite(e) || !std::isfinite(vr) || !std::isfinite(vgx) ||
                !std::isfinite(vgy) || !std::isfinite(vgz) || !std::isfinite(vk)) {
              failed.store(true, std::memory_order_relaxed);
              return;
            }
            local_e += w * e;
            out_xc_weights[5 * g + 0] = static_cast<OutScalar>(w * vr);
            out_xc_weights[5 * g + 1] = static_cast<OutScalar>(w * vgx);
            out_xc_weights[5 * g + 2] = static_cast<OutScalar>(w * vgy);
            out_xc_weights[5 * g + 3] = static_cast<OutScalar>(w * vgz);
            out_xc_weights[5 * g + 4] = static_cast<OutScalar>(w * vk);
          }
        }
        thread_e[tid] = local_e;
        thread_n[tid] = local_n;
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
      }
    };
    if (nthreads > 1U) {
      runtime::web_threads::run_parallel(nthreads, worker_body);
    } else {
      worker_body(0U, 1U);
    }
    if (failed.load(std::memory_order_relaxed)) return false;
    out_energy = std::accumulate(thread_e.begin(), thread_e.end(), 0.0);
    out_electrons = std::accumulate(thread_n.begin(), thread_n.end(), 0.0);
    return std::isfinite(out_energy) && std::isfinite(out_electrons);
  } catch (...) {
    return false;
  }
}

template <class Evaluator, class InScalar, class OutScalar>
bool run_external_uks_point_xc(const Evaluator& eval, bool need_first, bool need_tau,
                               std::size_t npts, const InScalar* alpha_features,
                               const InScalar* beta_features, const double* grid_weights,
                               OutScalar* out_alpha_weights, OutScalar* out_beta_weights,
                               double& out_energy, double& out_alpha_electrons,
                               double& out_beta_electrons) noexcept {
  try {
    constexpr std::size_t kChunk = 512;
    const std::size_t nchunks = (npts + kChunk - 1) / kChunk;
    const unsigned nthreads = runtime::web_threads::worker_count(nchunks);
    std::vector<double> thread_e(nthreads, 0.0);
    std::vector<double> thread_na(nthreads, 0.0);
    std::vector<double> thread_nb(nthreads, 0.0);
    std::atomic<bool> failed{false};
    const auto worker_body = [&](unsigned tid, unsigned total_workers) {
      try {
        double local_e = 0.0;
        double local_na = 0.0;
        double local_nb = 0.0;
        for (std::size_t c = tid; c < nchunks; c += total_workers) {
          if (failed.load(std::memory_order_relaxed)) return;
          const std::size_t begin = c * kChunk;
          const std::size_t end = std::min(begin + kChunk, npts);
          for (std::size_t g = begin; g < end; ++g) {
            const double w = grid_weights[g];
            if (!std::isfinite(w)) {
              failed.store(true, std::memory_order_relaxed);
              return;
            }
            const InScalar* feat_ptr[2]{alpha_features + 5 * g, beta_features + 5 * g};
            double rho[2]{0.0, 0.0};
            double grad[2][3]{};
            double tau[2]{0.0, 0.0};
            for (unsigned spin = 0; spin < 2; ++spin) {
              const double raw_r = static_cast<double>(feat_ptr[spin][0]);
              const double gx = need_first ? static_cast<double>(feat_ptr[spin][1]) : 0.0;
              const double gy = need_first ? static_cast<double>(feat_ptr[spin][2]) : 0.0;
              const double gz = need_first ? static_cast<double>(feat_ptr[spin][3]) : 0.0;
              const double raw_t = need_tau ? static_cast<double>(feat_ptr[spin][4]) : 0.0;
              if (!std::isfinite(raw_r) ||
                  (need_first &&
                   (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz))) ||
                  (need_tau && !std::isfinite(raw_t))) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
              rho[spin] = raw_r > 0.0 ? raw_r : 0.0;
              if (need_first && rho[spin] > 0.0) {
                grad[spin][0] = gx;
                grad[spin][1] = gy;
                grad[spin][2] = gz;
              }
              if (need_tau && rho[spin] > 0.0) {
                tau[spin] = raw_t > 0.0 ? raw_t : 0.0;
              }
            }
            local_na += w * rho[0];
            local_nb += w * rho[1];
            const auto xc = eval(rho, grad, tau);
            if (!std::isfinite(xc.energy)) {
              failed.store(true, std::memory_order_relaxed);
              return;
            }
            local_e += w * xc.energy;
            OutScalar* out_ptr[2]{out_alpha_weights + 5 * g, out_beta_weights + 5 * g};
            for (unsigned spin = 0; spin < 2; ++spin) {
              const double vr = xc.rho[spin];
              const double vgx = need_first ? xc.gradient[spin][0] : 0.0;
              const double vgy = need_first ? xc.gradient[spin][1] : 0.0;
              const double vgz = need_first ? xc.gradient[spin][2] : 0.0;
              const double vk = need_tau ? xc.kinetic[spin] : 0.0;
              if (!std::isfinite(vr) || !std::isfinite(vgx) || !std::isfinite(vgy) ||
                  !std::isfinite(vgz) || !std::isfinite(vk)) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
              out_ptr[spin][0] = static_cast<OutScalar>(w * vr);
              out_ptr[spin][1] = static_cast<OutScalar>(w * vgx);
              out_ptr[spin][2] = static_cast<OutScalar>(w * vgy);
              out_ptr[spin][3] = static_cast<OutScalar>(w * vgz);
              out_ptr[spin][4] = static_cast<OutScalar>(w * vk);
            }
          }
        }
        thread_e[tid] = local_e;
        thread_na[tid] = local_na;
        thread_nb[tid] = local_nb;
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
      }
    };
    if (nthreads > 1U) {
      runtime::web_threads::run_parallel(nthreads, worker_body);
    } else {
      worker_body(0U, 1U);
    }
    if (failed.load(std::memory_order_relaxed)) return false;
    out_energy = std::accumulate(thread_e.begin(), thread_e.end(), 0.0);
    out_alpha_electrons = std::accumulate(thread_na.begin(), thread_na.end(), 0.0);
    out_beta_electrons = std::accumulate(thread_nb.begin(), thread_nb.end(), 0.0);
    return std::isfinite(out_energy) && std::isfinite(out_alpha_electrons) &&
           std::isfinite(out_beta_electrons);
  } catch (...) {
    return false;
  }
}

bool webgpu_xc_basis_supported(const AoBasis& basis) noexcept {
  const std::size_t n = basis.nao;
  const std::size_t expected_packed = 3 * basis.natom + 2 * basis.nprimitive + 16 * n;
  if (basis.natom == 0 || basis.nprimitive == 0 || basis.packed.size() != expected_packed)
    return false;
  const double* aos = basis.packed.data() + 3 * basis.natom + 2 * basis.nprimitive;
  for (std::size_t mu = 0; mu < n; ++mu) {
    const double* rec = aos + 16 * mu;
    const auto term_count = static_cast<unsigned>(rec[3]);
    if (term_count > 3U) return false;
    for (unsigned t = 0; t < term_count; ++t) {
      const unsigned lx = static_cast<unsigned>(rec[4 + 4 * t]);
      const unsigned ly = static_cast<unsigned>(rec[5 + 4 * t]);
      const unsigned lz = static_cast<unsigned>(rec[6 + 4 * t]);
      if (lx + ly + lz > 3U) return false;
    }
  }
  return true;
}
#endif

template <class Evaluator>
XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density, std::size_t tile_points,
                                   XcDensitySource source, unsigned ingredient_mask,
                                   Evaluator&& evaluate, const char* method,
                                   RestrictedSemilocalPointEvaluator restricted, bool allow_panel,
                                   const RksAoCache* cache, RksGgaFeatureCache* retained_features
#ifdef __EMSCRIPTEN__
                                   ,
                                   int in_gpu_functional_id
#endif
                                   ) try {
#ifdef __EMSCRIPTEN__
  auto& xc_prof = runtime::web_phase_profile::active();
  ++xc_prof.xc_calls;
  runtime::web_phase_profile::ScopedTimer xc_timer(xc_prof.xc_total_seconds);
#endif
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

#ifdef __EMSCRIPTEN__
  ExternalRksXcAnchorCapture anchor_capture;
  bool capture_cpu_anchor = false;
  // Optional Resident-VRAM WebGPU offload for both early FP32 proposals
  // (`high_precision == false`) and mid/late polish + final closure
  // (`high_precision == true`, handled via Dekker Double-Single WebGPU anchor +
  // exact-by-linearity Delta-FP32 polish, or CPU FP64 exact anchor capture +
  // GPU Delta-FP32 polish when GPU DS is disabled on mobile/iGPU devices).
  // Fails closed to WASM CPU on any error.
  if (allow_panel && !runtime::cpu_resource_observation.active && !retained_features &&
      g_external_fp32_rks_xc_callback != nullptr && n >= 64 && result.points >= 8192 &&
      (ingredient_mask == 1U || ingredient_mask == 7U || ingredient_mask == 15U)) {
    const std::size_t expected_packed = 3 * basis.natom + 2 * basis.nprimitive + 16 * n;
    bool basis_ok =
        (basis.natom > 0 && basis.nprimitive > 0 && basis.packed.size() == expected_packed);
    if (basis_ok) {
      const double* aos = basis.packed.data() + 3 * basis.natom + 2 * basis.nprimitive;
      for (std::size_t mu = 0; mu < n && basis_ok; ++mu) {
        const double* rec = aos + 16 * mu;
        const auto term_count = static_cast<unsigned>(rec[3]);
        if (term_count > 3U) {
          basis_ok = false;
          break;
        }
        for (unsigned t = 0; t < term_count; ++t) {
          const unsigned lx = static_cast<unsigned>(rec[4 + 4 * t]);
          const unsigned ly = static_cast<unsigned>(rec[5 + 4 * t]);
          const unsigned lz = static_cast<unsigned>(rec[6 + 4 * t]);
          if (lx + ly + lz > 3U) {
            basis_ok = false;
            break;
          }
        }
      }
    }
    if (basis_ok) {
      struct PointCtx {
        const std::remove_reference_t<Evaluator>& eval;
        RestrictedSemilocalPointEvaluator restricted_fn;
        bool need_first;
        bool need_tau;
      } point_ctx{evaluate, restricted, need_first, need_tau};
      const ExternalRksPointXcEval point_eval{
          [](const void* raw_ctx, std::size_t npts, const float* features_f32,
             const double* grid_weights, float* out_xc_weights_f32, double& out_energy,
             double& out_electrons) noexcept -> bool {
            const auto* ctx = static_cast<const PointCtx*>(raw_ctx);
            return run_external_rks_point_xc(ctx->eval, ctx->restricted_fn, ctx->need_first,
                                             ctx->need_tau, npts, features_f32, grid_weights,
                                             out_xc_weights_f32, out_energy, out_electrons);
          },
          [](const void* raw_ctx, std::size_t npts, const double* features_f64,
             const double* grid_weights, double* out_xc_weights_f64, double& out_energy,
             double& out_electrons) noexcept -> bool {
            const auto* ctx = static_cast<const PointCtx*>(raw_ctx);
            return run_external_rks_point_xc(ctx->eval, ctx->restricted_fn, ctx->need_first,
                                             ctx->need_tau, npts, features_f64, grid_weights,
                                             out_xc_weights_f64, out_energy, out_electrons);
          },
          &point_ctx};

      const bool high_precision = !xc_fp32_proposal_enabled();
      // Pass an isolated candidate so a failed or partial GPU callback cannot
      // contaminate `result.potential` before CPU fallback accumulation.
      XcIntegral candidate;
      candidate.potential.assign(n * n, 0.0);
      candidate.points = result.points;
      if (g_external_fp32_rks_xc_callback(basis, grid, density, factor, ingredient_mask,
                                          in_gpu_functional_id, high_precision, point_eval,
                                          candidate, &anchor_capture)) {
        if (std::isfinite(candidate.energy) && std::isfinite(candidate.electrons) &&
            candidate.potential.size() == n * n) {
          result.energy = candidate.energy;
          result.electrons = candidate.electrons;
          result.potential = std::move(candidate.potential);
          return result;
        }
      } else if (high_precision && anchor_capture.commit != nullptr) {
        try {
          anchor_capture.features_f64.assign(5 * result.points, 0.0);
          anchor_capture.weights_f64.assign(5 * result.points, 0.0);
          capture_cpu_anchor = true;
        } catch (...) {
          anchor_capture.features_f64.clear();
          anchor_capture.weights_f64.clear();
          anchor_capture.commit = nullptr;
        }
      }
    }
  }
#endif
  const std::size_t max_points = std::min(tile_points, result.points);
  RksGgaGemm gemm;
  std::optional<double> projection_norm;
  // GGA (7) and mGGA (15) share the single-panel allowance already reserved in
  // ks_host_resources.hpp; LDA (1) also uses the GEMM panel outside strict
  // host-resource observation where no panel was reserved for order-0 tiles.
  const bool panel_allowed_for_mask =
      (ingredient_mask == 7U || ingredient_mask == 15U) ||
      (ingredient_mask == 1U && !runtime::cpu_resource_observation.active);
  const auto panel_bytes = panel_allowed_for_mask ? gga_panel_bytes(n, max_points, 1) : 0;
  const bool use_panel = allow_panel && panel_bytes && gemm.prepare();
  if (use_panel && !factor) projection_norm = gga_projection_norm(density, n);

  const bool fp32_requested = xc_fp32_proposal_enabled();
  bool use_fp32 = fp32_requested && use_panel && projection_norm.has_value() && !factor &&
                  n >= 32 && !runtime::cpu_resource_observation.active && !retained_features;
  RksGgaSgemm sgemm;
  std::vector<float> full_density_f32;
  if (use_fp32) {
    sgemm.prepare();
    if (!convert_density_to_f32(density, full_density_f32)) use_fp32 = false;
  }

  const bool use_active_ao = use_panel && projection_norm.has_value() && !factor && n >= 24 &&
                             !runtime::cpu_resource_observation.active;
  AoTileScreener screener;
  if (use_active_ao) {
    // Rigorous AABB pre-eval cutoff: exp(-56) ~ 4.8e-25 (FP64), exp(-34) ~ 1.7e-15 (FP32).
    screener.init(basis, need_first ? 1U : 0U, use_fp32 ? 34.0 : 56.0);
  }

  runtime::df_progress::Scope trace("cpu_rks_semilocal_xc");
  std::size_t field_points = 0;
  std::size_t active_ao_point_sum = 0;

  const auto run_tile = [&](std::size_t begin, std::size_t count, RksTileScratch& s,
                            double& acc_energy, double& acc_electrons, std::size_t& acc_field_pts,
                            std::size_t& acc_active_ao_pts, std::vector<double>& acc_potential,
                            bool sample_record) {
    const double* eval_phi = nullptr;
    std::array<const double*, 3> eval_jets{};
    std::size_t n_eval = n;
    const std::size_t* eval_ids = nullptr;
    bool zero_tile = false;

    bool skip_col_scan = false;
    if (cache) {
      eval_phi = cache->jets.data() + begin * n;
      if (need_first)
        for (unsigned k = 0; k < 3; ++k)
          eval_jets[k] = cache->jets.data() + ((k + 1) * cache->points + begin) * n;
      if (use_active_ao && screener.valid()) {
        screener.screen_tile(grid.points().data() + 3 * begin, count, s.atom_min_r2, s.pre_active);
        if (s.pre_active.empty()) {
          zero_tile = true;
          n_eval = 0;
        } else if (s.pre_active.size() >= (3 * n) / 4 && n < 192) {
          skip_col_scan = true;
        }
      }
    } else if (use_active_ao && screener.valid()) {
      screener.screen_tile(grid.points().data() + 3 * begin, count, s.atom_min_r2, s.pre_active);
      if (s.pre_active.empty()) {
        zero_tile = true;
        n_eval = 0;
      } else if (s.pre_active.size() < (7 * n) / 8) {
        n_eval = s.pre_active.size();
        eval_ids = s.pre_active.data();
        s.ao.resize(host_xc_ao_tile_elements(n_eval, count, need_first ? 1U : 0U));
        if (sample_record) sample_xc_capacity(result, s.ao, count);
        basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n_eval,
                       s.ao.data(), s.ao.size(), eval_ids);
        eval_phi = s.ao.data();
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) eval_jets[k] = s.ao.data() + ((k + 1) * count) * n_eval;
      } else {
        s.ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
        if (sample_record) sample_xc_capacity(result, s.ao, count);
        basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n,
                       s.ao.data(), s.ao.size());
        eval_phi = s.ao.data();
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) eval_jets[k] = s.ao.data() + ((k + 1) * count) * n;
      }
    } else {
      s.ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
      if (sample_record) sample_xc_capacity(result, s.ao, count);
      basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n, s.ao.data(),
                     s.ao.size());
      eval_phi = s.ao.data();
      if (need_first)
        for (unsigned k = 0; k < 3; ++k) eval_jets[k] = s.ao.data() + ((k + 1) * count) * n;
    }

    if (sample_record && !s.panel.empty())
      record.owned_numeric_bytes = std::max(
          record.owned_numeric_bytes, runtime::vector_capacities(s.ao, s.panel, acc_potential));

    // Active-AO column compression (value-based on top of AABB pre-screening).
    // When AABB pre-screening already determined >= 7/8 of AOs are spatially
    // within cutoff on a compact basis (n < 192), skip the O(count * n) col_max
    // scan to avoid wasted memory bandwidth on small/dense molecules.
    const double* phi_tile = eval_phi;
    std::array<const double*, 3> jet_tiles = eval_jets;
    std::size_t m = n_eval;
    const std::size_t* active_ids = eval_ids;
    if (zero_tile) {
      m = 0;
      active_ids = nullptr;
    } else if (use_active_ao && !skip_col_scan &&
               (eval_ids != nullptr || cache != nullptr || n >= 192)) {
      m = prepare_active_ao_tile(eval_phi, eval_jets, count, n_eval, n, eval_ids, need_first,
                                 need_tau, use_fp32, s.col_max, s.local_keep, s.active_ids,
                                 s.ao_compact, phi_tile, jet_tiles, active_ids);
      if (m == 0) zero_tile = true;
    }
    acc_active_ao_pts += count * m;

    // Fast path for exact-zero tiles (all AOs screened to 0): skip all GEMMs and assembly.
    if (zero_tile) {
      if (sample_record) record.max_tile_points = std::max(record.max_tile_points, count);
      const double zero_grad[3]{0.0, 0.0, 0.0};
      const double zero_rho2[2]{0.0, 0.0};
      const double zero_grad2[2][3]{};
      const double zero_tau2[2]{0.0, 0.0};
      for (std::size_t point = 0; point < count; ++point) {
        if (retained_features)
          std::fill_n(retained_features->values.begin() + 4 * (begin + point), 4, 0.0);
        const double energy = restricted ? restricted(0.0, zero_grad, 0.0).energy
                                         : evaluate(zero_rho2, zero_grad2, zero_tau2).energy;
        acc_energy += grid.weights()[begin + point] * energy;
      }
      acc_field_pts += count;
      return;
    }

    bool tile_fp32 = false;
    std::array<const float*, 3> jet_f32{};
    if (use_fp32) {
      if (pack_tile_ao_f32(phi_tile, jet_tiles, count, m, need_first, s.ao_f32,
                           s.point_exact_zero)) {
        tile_fp32 = true;
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) jet_f32[k] = s.ao_f32.data() + (k + 1) * count * m;
      }
    }

    if (projection_norm && use_panel) {
      if (tile_fp32) {
        const float* d_ptr = full_density_f32.data();
        if (active_ids) {
          gather_active_density(density, n, active_ids, m, s.d_sub_f32);
          d_ptr = s.d_sub_f32.data();
        }
        project_semilocal_tile_features_fp32(
            sgemm, s.ao_f32.data(), jet_f32, s.point_exact_zero.data(), count, m, d_ptr,
            *projection_norm, need_first, need_tau, s.panel_f32.data(), s.features.data(),
            s.projected.data(), s.dphi_norm2.data());
      } else {
        if (s.panel.size() < count * m) s.panel.resize(count * m);
        const double* d_ptr = density.data();
        if (active_ids) {
          gather_active_density(density, n, active_ids, m, s.d_sub);
          d_ptr = s.d_sub.data();
        }
        project_semilocal_tile_features(gemm, phi_tile, jet_tiles, count, m, d_ptr,
                                        *projection_norm, need_first, need_tau, s.panel.data(),
                                        s.features.data(), s.projected.data(), s.dphi_norm2.data());
      }
    }

    bool any_rho_grad = false;
    bool any_kin = false;
    for (std::size_t point = 0; point < count; ++point) {
      const double* phi = phi_tile + point * m;
      std::array<const double*, 3> jets{};
      if (need_first)
        for (unsigned k = 0; k < 3; ++k) jets[k] = jet_tiles[k] + point * m;

      std::array<double, 5> total{};
      if (projection_norm && use_panel && s.projected[point] != 0) {
        std::copy_n(s.features.data() + 5 * point, 5, total.begin());
        ++acc_field_pts;
      } else {
        const double* d_sub_ptr = (!tile_fp32 && active_ids) ? s.d_sub.data() : nullptr;
        total = rks_features_indexed(phi, jets, active_ids, d_sub_ptr, m, density, n, factor,
                                     ingredient_mask);
      }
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
      acc_energy += weight * energy;
      acc_electrons += weight * total[0];
#ifdef __EMSCRIPTEN__
      if (capture_cpu_anchor) {
        // Each tile owns a disjoint point range [begin, begin + count), so writing
        // into the pre-sized FP64 anchor arrays is lock-free and race-free.
        const std::size_t base = 5 * (begin + point);
        anchor_capture.features_f64[base + 0] = total[0];
        anchor_capture.features_f64[base + 1] = need_first ? total[1] : 0.0;
        anchor_capture.features_f64[base + 2] = need_first ? total[2] : 0.0;
        anchor_capture.features_f64[base + 3] = need_first ? total[3] : 0.0;
        anchor_capture.features_f64[base + 4] = need_tau ? total[4] : 0.0;
        anchor_capture.weights_f64[base + 0] = weight * rho_coefficient;
        anchor_capture.weights_f64[base + 1] = need_first ? weight * gradient_coefficient[0] : 0.0;
        anchor_capture.weights_f64[base + 2] = need_first ? weight * gradient_coefficient[1] : 0.0;
        anchor_capture.weights_f64[base + 3] = need_first ? weight * gradient_coefficient[2] : 0.0;
        anchor_capture.weights_f64[base + 4] = need_tau ? weight * kinetic_coefficient : 0.0;
      }
#endif
      if (use_panel) {
        const double wr = weight * rho_coefficient;
        s.w_rho[point] = wr;
        if (wr != 0.0) any_rho_grad = true;
        if (need_first) {
          for (unsigned k = 0; k < 3; ++k) {
            const double wg = weight * gradient_coefficient[k];
            s.w_grad[3 * point + k] = wg;
            if (wg != 0.0) any_rho_grad = true;
          }
        }
        if (need_tau) {
          const double wk = weight * kinetic_coefficient;
          s.w_kin[point] = wk;
          if (wk != 0.0) any_kin = true;
        }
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
          acc_potential[mu * n + nu] += weight * value;
        }
    }
    if (use_panel && (any_rho_grad || (need_tau && any_kin))) {
      bool assembled = false;
      if (tile_fp32) {
        s.v_f32.resize(m * m);
        assembled = assemble_semilocal_tile_potential_fp32(
            sgemm, s.ao_f32.data(), jet_f32, count, m, need_first, need_tau, s.w_rho.data(),
            s.w_grad.data(), s.w_kin.data(), any_rho_grad, any_kin, s.panel_f32.data(),
            s.v_f32.data(), active_ids, n, acc_potential.data());
      }
      if (!assembled) {
        if (s.panel.size() < count * m) s.panel.resize(count * m);
        if (active_ids) {
          s.v_sub.resize(m * m);
          assemble_semilocal_tile_potential(gemm, phi_tile, jet_tiles, count, m, need_first,
                                            need_tau, s.w_rho.data(), s.w_grad.data(),
                                            s.w_kin.data(), any_rho_grad, any_kin, s.panel.data(),
                                            s.v_sub.data(), 0.0);
          scatter_active_potential(s.v_sub.data(), active_ids, m, n, acc_potential.data());
        } else {
          assemble_semilocal_tile_potential(gemm, phi_tile, jet_tiles, count, n, need_first,
                                            need_tau, s.w_rho.data(), s.w_grad.data(),
                                            s.w_kin.data(), any_rho_grad, any_kin, s.panel.data(),
                                            acc_potential.data(), 1.0);
        }
      }
    }
  };

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t tile_count = (result.points + tile_points - 1) / tile_points;
  const std::size_t full_ao_bytes =
      host_xc_ao_tile_elements(n, max_points, need_first ? 1U : 0U) * sizeof(double);
  const std::size_t tile_ao_bytes = cache ? 0 : full_ao_bytes;
  // Charge worst-case simultaneously live per-worker buffers (including FP32
  // panel + fallback FP64 panel, FP32 AO/potential scratch, and active-AO
  // submatrix scratch). Note: when cpu_resource_observation.active is true,
  // both use_fp32 and use_active_ao are false so strict observation stays exact.
  const std::size_t active_panel_bytes =
      use_panel ? (use_fp32 ? (panel_bytes + panel_bytes / 2) : panel_bytes) : 0;
  const std::size_t matrix_bytes_f64 = n * n * sizeof(double);
  const std::size_t matrix_bytes_f32 = n * n * sizeof(float);
  const std::size_t fp32_worker_extra =
      use_fp32 ? (full_ao_bytes / 2 + matrix_bytes_f32 + (use_active_ao ? matrix_bytes_f32 : 0))
               : 0;
  const std::size_t active_ao_worker_extra =
      use_active_ao ? (2 * matrix_bytes_f64) : 0;  // d_sub + v_sub
  const std::size_t worker_scratch_bytes =
      tile_ao_bytes + active_panel_bytes + fp32_worker_extra + active_ao_worker_extra;
  const std::size_t per_thread_bytes = worker_scratch_bytes + matrix_bytes_f64;
  const unsigned mem_cap = per_thread_bytes > 0
                               ? static_cast<unsigned>(std::max<std::size_t>(
                                     1, host_xc_parallel_scratch_budget() / per_thread_bytes))
                               : 8U;
  const bool parallel_work =
      tile_count > 1U && result.points >= (kHostXcParallelMinWork + n - 1) / n;
  const unsigned nthreads =
      parallel_work ? runtime::web_threads::worker_count(tile_count, mem_cap) : 1U;
  if (nthreads > 1U) {
    struct LocalAccum {
      double energy{};
      double electrons{};
      std::size_t field_points{};
      std::size_t active_ao_point_sum{};
      std::vector<double> potential;
    };
    std::vector<LocalAccum> locals(nthreads);
    for (auto& local : locals) local.potential.assign(n * n, 0.0);
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned total_workers) {
      RksTileScratch scratch;
      scratch.prepare(max_points, panel_bytes / sizeof(double), use_panel,
                      projection_norm.has_value(), need_first, need_tau, use_fp32);
      auto& acc = locals[tid];
      for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
        const std::size_t begin = tile_idx * tile_points;
        const std::size_t count = std::min(tile_points, result.points - begin);
        run_tile(begin, count, scratch, acc.energy, acc.electrons, acc.field_points,
                 acc.active_ao_point_sum, acc.potential, false);
      }
    });
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      result.energy += locals[tid].energy;
      result.electrons += locals[tid].electrons;
      field_points += locals[tid].field_points;
      active_ao_point_sum += locals[tid].active_ao_point_sum;
      for (std::size_t idx = 0; idx < n * n; ++idx)
        result.potential[idx] += locals[tid].potential[idx];
    }
    record.max_tile_points = std::max(record.max_tile_points, max_points);
    record.owned_numeric_bytes = std::max(
        record.owned_numeric_bytes,
        runtime::add_capacity(worker_scratch_bytes, runtime::vector_bytes(result.potential)));
    if (use_panel) finish_gga_potential(result.potential, n);
    trace.number("grid_points", result.points);
    trace.number("potential_panel_points", use_panel ? result.points : 0);
    trace.number("field_panel_points", field_points);
    trace.number("fp32_panel", use_fp32 ? 1U : 0U);
    if (use_fp32) trace.number("fp32_blas", sgemm.uses_blas() ? 1U : 0U);
    if (result.points > 0) trace.number("mean_active_ao", active_ao_point_sum / result.points);
    if (!std::isfinite(result.energy))
      throw std::runtime_error(std::string("nonfinite ") + method + " RKS semilocal energy");
#ifdef __EMSCRIPTEN__
    if (capture_cpu_anchor && anchor_capture.commit != nullptr) {
      anchor_capture.commit(anchor_capture.ctx, basis, grid, density, ingredient_mask,
                            in_gpu_functional_id, std::move(anchor_capture.features_f64),
                            std::move(anchor_capture.weights_f64), result);
    }
#endif
    return result;
  }
#endif
  RksTileScratch scratch;
  scratch.prepare(max_points, panel_bytes / sizeof(double), use_panel, projection_norm.has_value(),
                  need_first, need_tau, use_fp32);
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    run_tile(begin, count, scratch, result.energy, result.electrons, field_points,
             active_ao_point_sum, result.potential, true);
  }
  if (use_panel) finish_gga_potential(result.potential, n);
  trace.number("grid_points", result.points);
  trace.number("potential_panel_points", use_panel ? result.points : 0);
  trace.number("field_panel_points", field_points);
  trace.number("fp32_panel", use_fp32 ? 1U : 0U);
  if (result.points > 0) trace.number("mean_active_ao", active_ao_point_sum / result.points);
  if (!std::isfinite(result.energy))
    throw std::runtime_error(std::string("nonfinite ") + method + " RKS semilocal energy");
#ifdef __EMSCRIPTEN__
  if (capture_cpu_anchor && anchor_capture.commit != nullptr) {
    anchor_capture.commit(anchor_capture.ctx, basis, grid, density, ingredient_mask,
                          in_gpu_functional_id, std::move(anchor_capture.features_f64),
                          std::move(anchor_capture.weights_f64), result);
  }
#endif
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
                                       Evaluator&& evaluate, const char* method,
                                       bool allow_panel) try {
#ifdef __EMSCRIPTEN__
  auto& xc_prof = runtime::web_phase_profile::active();
  ++xc_prof.xc_calls;
  ++xc_prof.uks_xc_calls;
  runtime::web_phase_profile::ScopedTimer xc_timer(xc_prof.xc_total_seconds);
#endif
  validate_density_matrix(basis, grid, alpha_density, tile_points);
  validate_density_matrix(basis, grid, beta_density, tile_points);
  const bool need_first = (ingredient_mask & 14U) != 0;
  const bool need_tau = (ingredient_mask & 8U) != 0;
  const std::size_t n = basis.nao;
  SpinXcIntegral result;
  for (auto& potential : result.potential) potential.assign(n * n, 0.0);
  result.points = grid.point_count();
#ifdef __EMSCRIPTEN__
  ExternalUksXcAnchorCapture anchor_capture;
  bool capture_cpu_anchor = false;
  if (allow_panel && !runtime::cpu_resource_observation.active &&
      g_external_fp32_uks_xc_callback != nullptr && n >= 64 && result.points >= 8192 &&
      (ingredient_mask == 1U || ingredient_mask == 7U || ingredient_mask == 15U) &&
      webgpu_xc_basis_supported(basis)) {
    struct UksPointCtx {
      const std::remove_reference_t<Evaluator>& eval;
      bool need_first;
      bool need_tau;
    } point_ctx{evaluate, need_first, need_tau};
    const ExternalUksPointXcEval point_eval{
        [](const void* raw_ctx, std::size_t npts, const float* alpha_features_f32,
           const float* beta_features_f32, const double* grid_weights, float* out_alpha_weights_f32,
           float* out_beta_weights_f32, double& out_energy, double& out_alpha_electrons,
           double& out_beta_electrons) noexcept -> bool {
          const auto* ctx = static_cast<const UksPointCtx*>(raw_ctx);
          return run_external_uks_point_xc(ctx->eval, ctx->need_first, ctx->need_tau, npts,
                                           alpha_features_f32, beta_features_f32, grid_weights,
                                           out_alpha_weights_f32, out_beta_weights_f32, out_energy,
                                           out_alpha_electrons, out_beta_electrons);
        },
        [](const void* raw_ctx, std::size_t npts, const double* alpha_features_f64,
           const double* beta_features_f64, const double* grid_weights,
           double* out_alpha_weights_f64, double* out_beta_weights_f64, double& out_energy,
           double& out_alpha_electrons, double& out_beta_electrons) noexcept -> bool {
          const auto* ctx = static_cast<const UksPointCtx*>(raw_ctx);
          return run_external_uks_point_xc(ctx->eval, ctx->need_first, ctx->need_tau, npts,
                                           alpha_features_f64, beta_features_f64, grid_weights,
                                           out_alpha_weights_f64, out_beta_weights_f64, out_energy,
                                           out_alpha_electrons, out_beta_electrons);
        },
        &point_ctx};

    const bool high_precision = !xc_fp32_proposal_enabled();
    // Pass an isolated candidate so a failed or partial GPU callback cannot
    // contaminate `result.potential` before CPU fallback accumulation.
    SpinXcIntegral candidate;
    for (auto& potential : candidate.potential) potential.assign(n * n, 0.0);
    candidate.points = result.points;
    if (g_external_fp32_uks_xc_callback(basis, grid, alpha_density, beta_density, ingredient_mask,
                                        high_precision, point_eval, candidate, &anchor_capture)) {
      if (std::isfinite(candidate.energy) && std::isfinite(candidate.electrons[0]) &&
          std::isfinite(candidate.electrons[1]) && candidate.potential[0].size() == n * n &&
          candidate.potential[1].size() == n * n) {
        result.energy = candidate.energy;
        result.electrons = candidate.electrons;
        result.potential = std::move(candidate.potential);
        return result;
      }
    } else if (high_precision && anchor_capture.commit != nullptr) {
      try {
        for (unsigned spin = 0; spin < 2; ++spin) {
          anchor_capture.features_f64[spin].assign(5 * result.points, 0.0);
          anchor_capture.weights_f64[spin].assign(5 * result.points, 0.0);
        }
        capture_cpu_anchor = true;
      } catch (...) {
        for (unsigned spin = 0; spin < 2; ++spin) {
          anchor_capture.features_f64[spin].clear();
          anchor_capture.weights_f64[spin].clear();
        }
        anchor_capture.commit = nullptr;
      }
    }
  }
#endif
  const std::size_t max_points = std::min(tile_points, result.points);
  RksGgaGemm gemm;
  const bool panel_allowed_for_mask =
      (ingredient_mask == 7U || ingredient_mask == 15U) ||
      (ingredient_mask == 1U && !runtime::cpu_resource_observation.active);
  // Reuse a single `max_points x n` panel sequentially across alpha and beta
  // spin channels (half the workspace of a 2-spin panel, well within
  // ks_host_resources.hpp's `gga_panel_bytes(n, tile, 2)` allowance).
  const auto panel_bytes = panel_allowed_for_mask ? gga_panel_bytes(n, max_points, 1) : 0;
  const bool use_panel = allow_panel && panel_bytes && gemm.prepare();

  const std::vector<double>* densities[2]{&alpha_density, &beta_density};
  std::array<std::optional<double>, 2> projection_norm{};
  if (use_panel)
    for (unsigned spin = 0; spin < 2; ++spin)
      projection_norm[spin] = gga_projection_norm(*densities[spin], n);

  const bool both_projected = projection_norm[0].has_value() && projection_norm[1].has_value();
  const bool fp32_requested = xc_fp32_proposal_enabled();
  bool use_fp32 = fp32_requested && use_panel && both_projected && n >= 32 &&
                  !runtime::cpu_resource_observation.active;
  RksGgaSgemm sgemm;
  std::array<std::vector<float>, 2> full_density_f32;
  if (use_fp32) {
    sgemm.prepare();
    if (!convert_density_to_f32(alpha_density, full_density_f32[0]) ||
        !convert_density_to_f32(beta_density, full_density_f32[1]))
      use_fp32 = false;
  }

  const bool use_active_ao =
      use_panel && both_projected && n >= 24 && !runtime::cpu_resource_observation.active;
  AoTileScreener screener;
  if (use_active_ao) {
    screener.init(basis, need_first ? 1U : 0U, use_fp32 ? 34.0 : 56.0);
  }

  runtime::df_progress::Scope trace("cpu_uks_semilocal_xc");
  std::size_t active_ao_point_sum = 0;

  const auto run_uks_tile = [&](std::size_t begin, std::size_t count, UksTileScratch& s,
                                double& acc_energy, std::array<double, 2>& acc_electrons,
                                std::size_t& acc_active_ao_pts,
                                std::array<std::vector<double>, 2>& acc_potential,
                                bool sample_capacity) {
    const double* eval_phi = nullptr;
    std::array<const double*, 3> eval_jets{};
    std::size_t n_eval = n;
    const std::size_t* eval_ids = nullptr;
    bool zero_tile = false;

    if (use_active_ao && screener.valid()) {
      screener.screen_tile(grid.points().data() + 3 * begin, count, s.atom_min_r2, s.pre_active);
      if (s.pre_active.empty()) {
        zero_tile = true;
        n_eval = 0;
      } else if (s.pre_active.size() < (7 * n) / 8) {
        n_eval = s.pre_active.size();
        eval_ids = s.pre_active.data();
        s.ao.resize(host_xc_ao_tile_elements(n_eval, count, need_first ? 1U : 0U));
        basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n_eval,
                       s.ao.data(), s.ao.size(), eval_ids);
        eval_phi = s.ao.data();
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) eval_jets[k] = s.ao.data() + ((k + 1) * count) * n_eval;
      } else {
        s.ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
        basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n,
                       s.ao.data(), s.ao.size());
        eval_phi = s.ao.data();
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) eval_jets[k] = s.ao.data() + ((k + 1) * count) * n;
      }
    } else {
      s.ao.resize(host_xc_ao_tile_elements(n, count, need_first ? 1U : 0U));
      basis.evaluate(grid.points().data() + 3 * begin, count, need_first ? 1 : 0, 0, n, s.ao.data(),
                     s.ao.size());
      eval_phi = s.ao.data();
      if (need_first)
        for (unsigned k = 0; k < 3; ++k) eval_jets[k] = s.ao.data() + ((k + 1) * count) * n;
    }

    const double* phi_tile = eval_phi;
    std::array<const double*, 3> jet_tiles = eval_jets;
    std::size_t m = n_eval;
    const std::size_t* active_ids = eval_ids;
    if (zero_tile) {
      m = 0;
      active_ids = nullptr;
    } else if (use_active_ao && (eval_ids != nullptr || n >= 192)) {
      m = prepare_active_ao_tile(eval_phi, eval_jets, count, n_eval, n, eval_ids, need_first,
                                 need_tau, use_fp32, s.col_max, s.local_keep, s.active_ids,
                                 s.ao_compact, phi_tile, jet_tiles, active_ids);
      if (m == 0) zero_tile = true;
    }
    acc_active_ao_pts += count * m;

    if (zero_tile) {
      const double zero_rho[2]{0.0, 0.0};
      const double zero_grad[2][3]{};
      const double zero_tau[2]{0.0, 0.0};
      for (std::size_t point = 0; point < count; ++point)
        acc_energy +=
            grid.weights()[begin + point] * evaluate(zero_rho, zero_grad, zero_tau).energy;
      if (sample_capacity)
        runtime::sample_cpu_capacity(
            runtime::vector_capacities(s.ao, s.panel, acc_potential[0], acc_potential[1]));
      return;
    }

    bool tile_fp32 = false;
    std::array<const float*, 3> jet_f32{};
    if (use_fp32) {
      if (pack_tile_ao_f32(phi_tile, jet_tiles, count, m, need_first, s.ao_f32,
                           s.point_exact_zero)) {
        tile_fp32 = true;
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) jet_f32[k] = s.ao_f32.data() + (k + 1) * count * m;
      }
    }

    if (use_panel) {
      for (unsigned spin = 0; spin < 2; ++spin) {
        if (!projection_norm[spin]) continue;
        if (tile_fp32) {
          const float* d_ptr = full_density_f32[spin].data();
          if (active_ids) {
            gather_active_density(*densities[spin], n, active_ids, m, s.d_sub_f32[spin]);
            d_ptr = s.d_sub_f32[spin].data();
          }
          project_semilocal_tile_features_fp32(
              sgemm, s.ao_f32.data(), jet_f32, s.point_exact_zero.data(), count, m, d_ptr,
              *projection_norm[spin], need_first, need_tau, s.panel_f32.data(),
              s.features[spin].data(), s.projected[spin].data(), s.dphi_norm2.data());
        } else {
          if (s.panel.size() < count * m) s.panel.resize(count * m);
          const double* d_ptr = densities[spin]->data();
          if (active_ids) {
            gather_active_density(*densities[spin], n, active_ids, m, s.d_sub[spin]);
            d_ptr = s.d_sub[spin].data();
          }
          project_semilocal_tile_features(gemm, phi_tile, jet_tiles, count, m, d_ptr,
                                          *projection_norm[spin], need_first, need_tau,
                                          s.panel.data(), s.features[spin].data(),
                                          s.projected[spin].data(), s.dphi_norm2.data());
        }
      }
    }

    std::array<bool, 2> any_rho_grad{false, false};
    std::array<bool, 2> any_kin{false, false};
    for (std::size_t point = 0; point < count; ++point) {
      const double* phi = phi_tile + point * m;
      std::array<const double*, 3> jets{};
      if (need_first)
        for (unsigned k = 0; k < 3; ++k) jets[k] = jet_tiles[k] + point * m;
      double rho[2]{}, gradient[2][3]{}, tau[2]{};
      for (unsigned spin = 0; spin < 2; ++spin) {
        std::array<double, 5> features{};
        if (use_panel && projection_norm[spin] && s.projected[spin][point] != 0) {
          std::copy_n(s.features[spin].data() + 5 * point, 5, features.begin());
        } else {
          const double* d_sub_ptr = (!tile_fp32 && active_ids) ? s.d_sub[spin].data() : nullptr;
          features = rks_features_indexed(phi, jets, active_ids, d_sub_ptr, m, *densities[spin], n,
                                          nullptr, ingredient_mask);
        }
        rho[spin] = features[0];
        if (need_first)
          for (unsigned k = 0; k < 3; ++k) gradient[spin][k] = features[k + 1];
        if (need_tau) tau[spin] = features[4];
      }
      const auto xc = evaluate(rho, gradient, tau);
      const double weight = grid.weights()[begin + point];
      acc_energy += weight * xc.energy;
#ifdef __EMSCRIPTEN__
      if (capture_cpu_anchor) {
        const std::size_t g = begin + point;
        for (unsigned spin = 0; spin < 2; ++spin) {
          double* f_dst = anchor_capture.features_f64[spin].data() + 5 * g;
          double* w_dst = anchor_capture.weights_f64[spin].data() + 5 * g;
          f_dst[0] = rho[spin];
          f_dst[1] = need_first ? gradient[spin][0] : 0.0;
          f_dst[2] = need_first ? gradient[spin][1] : 0.0;
          f_dst[3] = need_first ? gradient[spin][2] : 0.0;
          f_dst[4] = need_tau ? tau[spin] : 0.0;
          w_dst[0] = weight * xc.rho[spin];
          w_dst[1] = need_first ? weight * xc.gradient[spin][0] : 0.0;
          w_dst[2] = need_first ? weight * xc.gradient[spin][1] : 0.0;
          w_dst[3] = need_first ? weight * xc.gradient[spin][2] : 0.0;
          w_dst[4] = need_tau ? weight * xc.kinetic[spin] : 0.0;
        }
      }
#endif
      for (unsigned spin = 0; spin < 2; ++spin) {
        acc_electrons[spin] += weight * rho[spin];
        if (use_panel) {
          const double wr = weight * xc.rho[spin];
          s.w_rho[spin][point] = wr;
          if (wr != 0.0) any_rho_grad[spin] = true;
          if (need_first) {
            for (unsigned k = 0; k < 3; ++k) {
              const double wg = weight * xc.gradient[spin][k];
              s.w_grad[spin][3 * point + k] = wg;
              if (wg != 0.0) any_rho_grad[spin] = true;
            }
          }
          if (need_tau) {
            const double wk = weight * xc.kinetic[spin];
            s.w_kin[spin][point] = wk;
            if (wk != 0.0) any_kin[spin] = true;
          }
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
            acc_potential[spin][mu * n + nu] += weight * value;
          }
      }
    }
    if (use_panel) {
      for (unsigned spin = 0; spin < 2; ++spin) {
        if (!any_rho_grad[spin] && !(need_tau && any_kin[spin])) continue;
        bool assembled = false;
        if (tile_fp32) {
          s.v_f32.resize(m * m);
          assembled = assemble_semilocal_tile_potential_fp32(
              sgemm, s.ao_f32.data(), jet_f32, count, m, need_first, need_tau, s.w_rho[spin].data(),
              s.w_grad[spin].data(), s.w_kin[spin].data(), any_rho_grad[spin], any_kin[spin],
              s.panel_f32.data(), s.v_f32.data(), active_ids, n, acc_potential[spin].data());
        }
        if (!assembled) {
          if (s.panel.size() < count * m) s.panel.resize(count * m);
          if (active_ids) {
            s.v_sub.resize(m * m);
            assemble_semilocal_tile_potential(gemm, phi_tile, jet_tiles, count, m, need_first,
                                              need_tau, s.w_rho[spin].data(), s.w_grad[spin].data(),
                                              s.w_kin[spin].data(), any_rho_grad[spin],
                                              any_kin[spin], s.panel.data(), s.v_sub.data(), 0.0);
            scatter_active_potential(s.v_sub.data(), active_ids, m, n, acc_potential[spin].data());
          } else {
            assemble_semilocal_tile_potential(
                gemm, phi_tile, jet_tiles, count, n, need_first, need_tau, s.w_rho[spin].data(),
                s.w_grad[spin].data(), s.w_kin[spin].data(), any_rho_grad[spin], any_kin[spin],
                s.panel.data(), acc_potential[spin].data(), 1.0);
          }
        }
      }
    }
    if (sample_capacity)
      runtime::sample_cpu_capacity(
          runtime::vector_capacities(s.ao, s.panel, acc_potential[0], acc_potential[1]));
  };

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t uks_tile_count = (result.points + tile_points - 1) / tile_points;
  const std::size_t uks_ao_bytes =
      host_xc_ao_tile_elements(n, max_points, need_first ? 1U : 0U) * sizeof(double);
  const std::size_t active_panel_bytes =
      use_panel ? (use_fp32 ? (panel_bytes + panel_bytes / 2) : panel_bytes) : 0;
  const std::size_t uks_matrix_bytes_f64 = n * n * sizeof(double);
  const std::size_t uks_matrix_bytes_f32 = n * n * sizeof(float);
  const std::size_t uks_fp32_extra = use_fp32 ? (uks_ao_bytes / 2 + uks_matrix_bytes_f32 +
                                                 (use_active_ao ? 2 * uks_matrix_bytes_f32 : 0))
                                              : 0;
  const std::size_t uks_active_ao_extra =
      use_active_ao ? (3 * uks_matrix_bytes_f64) : 0;  // d_sub[2] + v_sub
  const std::size_t uks_worker_scratch_bytes =
      uks_ao_bytes + active_panel_bytes + uks_fp32_extra + uks_active_ao_extra;
  const std::size_t uks_thread_bytes = uks_worker_scratch_bytes + 2 * uks_matrix_bytes_f64;
  const unsigned uks_cap = uks_thread_bytes > 0
                               ? static_cast<unsigned>(std::max<std::size_t>(
                                     1, host_xc_parallel_scratch_budget() / uks_thread_bytes))
                               : 8U;
  const bool parallel_work =
      uks_tile_count > 1U && result.points >= (kHostXcParallelMinWork + n - 1) / n;
  const unsigned uks_threads =
      parallel_work ? runtime::web_threads::worker_count(uks_tile_count, uks_cap) : 1U;
  if (uks_threads > 1U) {
    struct LocalUks {
      double energy{};
      std::array<double, 2> electrons{};
      std::size_t active_ao_point_sum{};
      std::array<std::vector<double>, 2> potential;
    };
    std::vector<LocalUks> locals(uks_threads);
    for (auto& local : locals)
      for (auto& pot : local.potential) pot.assign(n * n, 0.0);
    runtime::web_threads::run_parallel(uks_threads, [&](unsigned tid, unsigned total_workers) {
      UksTileScratch scratch;
      scratch.prepare(max_points, panel_bytes / sizeof(double), use_panel, projection_norm,
                      need_first, need_tau, use_fp32);
      auto& acc = locals[tid];
      for (std::size_t tile_idx = tid; tile_idx < uks_tile_count; tile_idx += total_workers) {
        const std::size_t begin = tile_idx * tile_points;
        const std::size_t count = std::min(tile_points, result.points - begin);
        run_uks_tile(begin, count, scratch, acc.energy, acc.electrons, acc.active_ao_point_sum,
                     acc.potential, false);
      }
    });
    for (unsigned tid = 0; tid < uks_threads; ++tid) {
      result.energy += locals[tid].energy;
      active_ao_point_sum += locals[tid].active_ao_point_sum;
      for (unsigned spin = 0; spin < 2; ++spin) {
        result.electrons[spin] += locals[tid].electrons[spin];
        for (std::size_t idx = 0; idx < n * n; ++idx)
          result.potential[spin][idx] += locals[tid].potential[spin][idx];
      }
    }
    if (use_panel)
      for (auto& potential : result.potential) finish_gga_potential(potential, n);
    runtime::sample_cpu_capacity(runtime::add_capacity(
        uks_worker_scratch_bytes,
        runtime::vector_capacities(result.potential[0], result.potential[1])));
    trace.number("grid_points", result.points);
    trace.number("fp32_panel", use_fp32 ? 1U : 0U);
    if (use_fp32) trace.number("fp32_blas", sgemm.uses_blas() ? 1U : 0U);
    if (result.points > 0) trace.number("mean_active_ao", active_ao_point_sum / result.points);
    if (!std::isfinite(result.energy))
      throw std::runtime_error(std::string("nonfinite ") + method + " UKS semilocal energy");
#ifdef __EMSCRIPTEN__
    if (capture_cpu_anchor && anchor_capture.commit != nullptr) {
      anchor_capture.commit(anchor_capture.ctx, basis, grid, alpha_density, beta_density,
                            ingredient_mask, std::move(anchor_capture.features_f64),
                            std::move(anchor_capture.weights_f64), result);
    }
#endif
    return result;
  }
#endif
  UksTileScratch scratch;
  scratch.prepare(max_points, panel_bytes / sizeof(double), use_panel, projection_norm, need_first,
                  need_tau, use_fp32);
  for (std::size_t begin = 0; begin < result.points; begin += tile_points) {
    const std::size_t count = std::min(tile_points, result.points - begin);
    run_uks_tile(begin, count, scratch, result.energy, result.electrons, active_ao_point_sum,
                 result.potential, true);
  }
  if (use_panel)
    for (auto& potential : result.potential) finish_gga_potential(potential, n);
  trace.number("grid_points", result.points);
  trace.number("fp32_panel", use_fp32 ? 1U : 0U);
  if (result.points > 0) trace.number("mean_active_ao", active_ao_point_sum / result.points);
  if (!std::isfinite(result.energy))
    throw std::runtime_error(std::string("nonfinite ") + method + " UKS semilocal energy");
#ifdef __EMSCRIPTEN__
  if (capture_cpu_anchor && anchor_capture.commit != nullptr) {
    anchor_capture.commit(anchor_capture.ctx, basis, grid, alpha_density, beta_density,
                          ingredient_mask, std::move(anchor_capture.features_f64),
                          std::move(anchor_capture.weights_f64), result);
  }
#endif
  return result;
} catch (const std::bad_alloc&) {
  if (!allow_panel) throw;
  return integrate_semilocal_uks(basis, grid, alpha_density, beta_density, tile_points,
                                 ingredient_mask, std::forward<Evaluator>(evaluate), method, false);
}

}  // namespace

ScopedXcFp32Proposal::ScopedXcFp32Proposal(bool enabled) noexcept
    : previous_(g_xc_fp32_proposal_enabled) {
  g_xc_fp32_proposal_enabled = enabled;
}

ScopedXcFp32Proposal::~ScopedXcFp32Proposal() { g_xc_fp32_proposal_enabled = previous_; }

bool xc_fp32_proposal_enabled() noexcept { return g_xc_fp32_proposal_enabled; }

#ifdef __EMSCRIPTEN__
ExternalFp32RksXcCallback set_external_fp32_rks_xc_callback(
    ExternalFp32RksXcCallback callback) noexcept {
  auto previous = g_external_fp32_rks_xc_callback;
  g_external_fp32_rks_xc_callback = callback;
  return previous;
}

ExternalFp32UksXcCallback set_external_fp32_uks_xc_callback(
    ExternalFp32UksXcCallback callback) noexcept {
  auto previous = g_external_fp32_uks_xc_callback;
  g_external_fp32_uks_xc_callback = callback;
  return previous;
}

ExternalWebGpuXcForceCallback set_external_webgpu_xc_force_callback(
    ExternalWebGpuXcForceCallback callback) noexcept {
  auto previous = g_external_webgpu_xc_force_callback;
  g_external_webgpu_xc_force_callback = callback;
  return previous;
}
#endif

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
#ifdef __EMSCRIPTEN__
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 15U,
                                 evaluate_r2scan_point, "r2SCAN", nullptr, true, nullptr, nullptr,
                                 3);
#else
  return integrate_semilocal_rks(basis, grid, density, tile_points, source, 15U,
                                 evaluate_r2scan_point, "r2SCAN");
#endif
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
  // Route both native CPU and Emscripten PBE/PBE0 (cached, uncached, and
  // feature-retaining anchor builds) through the unified panel-GEMM /
  // host-thread-pool RKS integrator while preserving the exact interior-v1
  // domain check, scaled-v1 tail policy, and legacy ingredient_mask=3 diagnostic.
  const auto evaluate = [&](const double spin_rho[2], const double spin_gradient[2][3],
                            const double*) {
    if (!allow_tail) {
      const double rho = spin_rho[0] + spin_rho[1];
      const double gx = spin_gradient[0][0] + spin_gradient[1][0];
      const double gy = spin_gradient[0][1] + spin_gradient[1][1];
      const double gz = spin_gradient[0][2] + spin_gradient[1][2];
      const double sigma = gx * gx + gy * gy + gz * gz;
      if (rho > 0.0 &&
          (rho < 1.0e-12 || rho > 1.0e12 || std::sqrt(sigma) / std::pow(rho, 4.0 / 3.0) > 1.0e6))
        throw std::domain_error("PBE features outside interior-v1");
    }
    const auto xc =
        evaluate_generated_pbe_point(spin_rho, spin_gradient, exchange_scale, correlation_scale);
    if (!xc.valid) throw std::domain_error("invalid or unrepresentable PBE features");
    SemilocalPointValue value;
    value.energy = xc.energy;
    for (unsigned spin = 0; spin < 2; ++spin) {
      value.rho[spin] = xc.rho[spin];
      std::copy_n(xc.gradient[spin], 3, value.gradient[spin]);
    }
    return value;
  };
  auto result = integrate_semilocal_rks(
      basis, grid, density, tile_points, source, 7U, evaluate, "PBE", nullptr, true, cache,
      retained_features
#ifdef __EMSCRIPTEN__
      ,
      (allow_tail && exchange_scale == 1.0 && correlation_scale == 1.0) ? 1 : -1
#endif
  );
  result.density_diagnostic.ingredient_mask = 3U;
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
#if defined(__EMSCRIPTEN__) || GENERATIVEQC_HAS_HOST_THREAD_POOL
  RksGgaGemm gemm;
  const std::size_t max_points = std::min(tile_points, result.total.points);
  const auto panel_bytes = gga_panel_bytes(n, max_points, 1);
  const bool use_panel = panel_bytes && gemm.prepare();
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t tile_count = (result.total.points + tile_points - 1) / tile_points;
  const std::size_t tile_ao_bytes = cache ? 0 : 4 * max_points * n * sizeof(double);
  const std::size_t per_thread_bytes =
      tile_ao_bytes + (use_panel ? 2 * panel_bytes : 0) + 2 * n * n * sizeof(double);
  const unsigned mem_cap = per_thread_bytes > 0
                               ? static_cast<unsigned>(std::max<std::size_t>(
                                     1, host_xc_parallel_scratch_budget() / per_thread_bytes))
                               : 8U;
  const bool parallel_work =
      tile_count > 1U && result.total.points >= (kHostXcParallelMinWork + n - 1) / n;
  const unsigned nthreads =
      parallel_work ? runtime::web_threads::worker_count(tile_count, mem_cap) : 1U;
#else
  const std::size_t tile_count = (result.total.points + tile_points - 1) / tile_points;
  const std::size_t tile_ao_bytes = cache ? 0 : 4 * max_points * n * sizeof(double);
  const unsigned nthreads = 1U;
#endif
  if (use_panel || nthreads > 1U) {
    result.total.density_diagnostic.max_tile_points = max_points;
    result.total.density_diagnostic.owned_numeric_bytes = runtime::add_capacity(
        tile_ao_bytes, runtime::add_capacity(use_panel ? 2 * panel_bytes : 0,
                                             runtime::vector_bytes(result.total.potential)));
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
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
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
    SemilocalPointEvaluator meta = nullptr, bool allow_panel = true) try {
#ifdef __EMSCRIPTEN__
  runtime::web_phase_profile::ScopedTimer xc_force_timer(
      runtime::web_phase_profile::active().xc_force_seconds);
#endif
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
  const std::size_t npoints = grid.point_count();
  std::vector<double> weight_sensitivity(npoints);
  std::vector<double> ao, density_phi(n), density_jet(3 * n);
  const auto sample_owned = [&] {
    runtime::sample_cpu_capacity(runtime::vector_capacities(
        result.gradient, result.components, weight_sensitivity, ao, density_phi, density_jet));
  };
  std::vector<std::size_t> ao_centers(n);
  if (npoints > 0) {
    for (std::size_t mu = 0; mu < n; ++mu) {
      const auto center = static_cast<std::size_t>(basis.packed[ao_record_start + 16 * mu]);
      if (center >= atoms) throw std::invalid_argument("invalid stationary PBE AO center");
      ao_centers[mu] = center;
    }
  }
  static constexpr unsigned hessian[3][3]{{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  const auto& points = grid.points();
  const auto& weights = grid.weights();
  const auto& owners = grid.owners();

#ifdef __EMSCRIPTEN__
  bool used_webgpu_xc_force = false;
  if (!split && !runtime::cpu_resource_observation.active &&
      g_external_webgpu_xc_force_callback != nullptr && n >= 64 && npoints >= 8192 &&
      webgpu_xc_basis_supported(basis)) {
    struct ForcePointCtx {
      bool b3lyp;
      double exchange_scale;
      double correlation_scale;
      SemilocalPointEvaluator meta;
    } force_ctx{b3lyp, exchange_scale, correlation_scale, meta};
    const ExternalXcForcePointEval point_eval{
        [](const void* raw_ctx, std::size_t npts, std::size_t spins,
           const double* alpha_features_f64, const double* beta_features_f64,
           const double* grid_weights, float* out_alpha_derivs_f32, float* out_beta_derivs_f32,
           double* out_weight_sensitivity, double& out_energy) noexcept -> bool {
          const auto* ctx = static_cast<const ForcePointCtx*>(raw_ctx);
          try {
            constexpr std::size_t kChunk = 512;
            const std::size_t nchunks = (npts + kChunk - 1) / kChunk;
            const unsigned nthreads = runtime::web_threads::worker_count(nchunks);
            std::vector<double> thread_e(nthreads, 0.0);
            std::atomic<bool> failed{false};
            const double occ = (spins == 1) ? 0.5 : 1.0;
            const auto worker_body = [&](unsigned tid, unsigned active) {
              try {
                double local_e = 0.0;
                for (std::size_t c = tid; c < nchunks; c += active) {
                  if (failed.load(std::memory_order_relaxed)) return;
                  const std::size_t beg = c * kChunk;
                  const std::size_t end = std::min(beg + kChunk, npts);
                  for (std::size_t g = beg; g < end; ++g) {
                    const double w = grid_weights[g];
                    double rho[2]{0.0, 0.0};
                    double grad_rho[2][3]{};
                    double tau[2]{0.0, 0.0};
                    const double* f_ptrs[2]{
                        alpha_features_f64 + 5 * g,
                        (spins == 2 ? beta_features_f64 : alpha_features_f64) + 5 * g};
                    for (std::size_t s = 0; s < spins; ++s) {
                      const double r_raw = f_ptrs[s][0];
                      rho[s] = (std::isfinite(r_raw) && r_raw > 0.0) ? occ * r_raw : 0.0;
                      if (rho[s] > 0.0) {
                        for (unsigned ax = 0; ax < 3; ++ax)
                          grad_rho[s][ax] = occ * f_ptrs[s][1 + ax];
                        if (ctx->meta) {
                          const double t_raw = f_ptrs[s][4];
                          tau[s] = (std::isfinite(t_raw) && t_raw > 0.0) ? occ * t_raw : 0.0;
                        }
                      }
                    }
                    if (spins == 1) {
                      rho[1] = rho[0];
                      tau[1] = tau[0];
                      for (unsigned ax = 0; ax < 3; ++ax) grad_rho[1][ax] = grad_rho[0][ax];
                    }
                    SemilocalPointValue xc{};
                    if (ctx->meta) {
                      xc = ctx->meta(rho, grad_rho, tau);
                    } else if (ctx->b3lyp) {
                      xc = evaluate_b3lyp_point(rho, grad_rho);
                    } else {
                      const auto gen = evaluate_generated_pbe_point(
                          rho, grad_rho, ctx->exchange_scale, ctx->correlation_scale);
                      if (!gen.valid) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                      }
                      xc.energy = gen.energy;
                      for (unsigned s = 0; s < 2; ++s) {
                        xc.rho[s] = gen.rho[s];
                        for (unsigned ax = 0; ax < 3; ++ax)
                          xc.gradient[s][ax] = gen.gradient[s][ax];
                      }
                    }
                    if (!std::isfinite(xc.energy)) {
                      failed.store(true, std::memory_order_relaxed);
                      return;
                    }
                    local_e += w * xc.energy;
                    out_weight_sensitivity[g] = xc.energy;
                    const double w_occ = w * occ;
                    float* dst_ptrs[2]{
                        out_alpha_derivs_f32 + 5 * g,
                        (spins == 2 ? out_beta_derivs_f32 : out_alpha_derivs_f32) + 5 * g};
                    for (std::size_t s = 0; s < spins; ++s) {
                      const double c_rho = 2.0 * (spins == 1 ? (xc.rho[0] + xc.rho[1]) : xc.rho[s]);
                      const double cg0 = 2.0 * (spins == 1 ? (xc.gradient[0][0] + xc.gradient[1][0])
                                                           : xc.gradient[s][0]);
                      const double cg1 = 2.0 * (spins == 1 ? (xc.gradient[0][1] + xc.gradient[1][1])
                                                           : xc.gradient[s][1]);
                      const double cg2 = 2.0 * (spins == 1 ? (xc.gradient[0][2] + xc.gradient[1][2])
                                                           : xc.gradient[s][2]);
                      const double c_kin =
                          2.0 * (spins == 1 ? (xc.kinetic[0] + xc.kinetic[1]) : xc.kinetic[s]);
                      if (!std::isfinite(c_rho) || !std::isfinite(cg0) || !std::isfinite(cg1) ||
                          !std::isfinite(cg2) || !std::isfinite(c_kin)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                      }
                      dst_ptrs[s][0] = static_cast<float>(w_occ * c_rho);
                      dst_ptrs[s][1] = static_cast<float>(w_occ * cg0);
                      dst_ptrs[s][2] = static_cast<float>(w_occ * cg1);
                      dst_ptrs[s][3] = static_cast<float>(w_occ * cg2);
                      dst_ptrs[s][4] = static_cast<float>(w_occ * c_kin);
                    }
                  }
                }
                thread_e[tid] = local_e;
              } catch (...) {
                failed.store(true, std::memory_order_relaxed);
              }
            };
            if (nthreads > 1U) {
              runtime::web_threads::run_parallel(nthreads, worker_body);
            } else {
              worker_body(0U, 1U);
            }
            if (failed.load(std::memory_order_relaxed)) return false;
            out_energy = std::accumulate(thread_e.begin(), thread_e.end(), 0.0);
            return std::isfinite(out_energy);
          } catch (...) {
            return false;
          }
        },
        &force_ctx};

    double gpu_energy = 0.0;
    std::vector<double> gpu_grad(ncoord, 0.0);
    if (g_external_webgpu_xc_force_callback(basis, grid, density, point_eval, gpu_energy, gpu_grad,
                                            weight_sensitivity) &&
        std::isfinite(gpu_energy) && gpu_grad.size() == ncoord &&
        std::all_of(gpu_grad.begin(), gpu_grad.end(), [](double v) { return std::isfinite(v); })) {
      result.energy = gpu_energy;
      result.gradient = std::move(gpu_grad);
      ++runtime::web_phase_profile::active().xc_force_gpu_calls;
      used_webgpu_xc_force = true;
    } else {
      std::fill(weight_sensitivity.begin(), weight_sensitivity.end(), 0.0);
    }
  }
  if (!used_webgpu_xc_force) {
#endif

    const std::size_t max_points = std::min(tile_points, npoints);
    RksGgaGemm gemm;
    // Optional GEMM panel projection P_j = (d_j Phi) * D for j in {0, x, y, z}.
    // Computes both nonlinear features (rho, grad rho, tau) and the linear
    // D*phi / D*grad(phi) contractions in 4 GEMMs per spin instead of 5 O(N^2)
    // scalar loops per point. Stay strictly scalar under resource observation so
    // cpu_stationary_xc_workspace_bytes remains an exact upper bound.
    const std::size_t single_panel_bytes = gga_panel_bytes(n, max_points, 1);
    const std::size_t grad_panel_bytes =
        single_panel_bytes ? density.size() * 4 * single_panel_bytes : 0;
    constexpr std::size_t kStationaryGradPanelBudget = 16U << 20;
    const bool use_panel = allow_panel && !runtime::cpu_resource_observation.active &&
                           grad_panel_bytes > 0 && grad_panel_bytes <= kStationaryGradPanelBudget &&
                           gemm.prepare();
    std::array<std::optional<double>, 2> projection_norm{};
    if (use_panel)
      for (std::size_t spin = 0; spin < density.size(); ++spin)
        projection_norm[spin] = gga_projection_norm(density[spin], n);
    const bool any_projected =
        use_panel &&
        (projection_norm[0].has_value() || (density.size() == 2 && projection_norm[1].has_value()));

    const auto run_grad_tile = [&](std::size_t begin, std::size_t count,
                                   std::vector<double>& tile_ao,
                                   std::vector<double>& local_density_phi,
                                   std::vector<double>& local_density_jet,
                                   std::vector<double>& grad_panels, double& acc_energy,
                                   std::vector<double>& acc_gradient,
                                   std::vector<double>& acc_components, bool sample_now) {
      tile_ao.resize(host_xc_ao_tile_elements(n, count, 2));
      if (sample_now) sample_owned();
      basis.evaluate(points.data() + 3 * begin, count, 2, 0, n, tile_ao.data(), tile_ao.size());

      const std::size_t panel_stride = count * n;
      const std::size_t spin_stride = 4 * panel_stride;
      if (any_projected) {
        for (std::size_t spin = 0; spin < density.size(); ++spin) {
          if (!projection_norm[spin]) continue;
          double* spin_panel = grad_panels.data() + spin * spin_stride;
          for (std::size_t j = 0; j < 4; ++j) {
            const double* ao_plane = tile_ao.data() + j * panel_stride;
            gemm('N', count, n, n, ao_plane, density[spin].data(), spin_panel + j * panel_stride,
                 0.0);
          }
        }
      }

      constexpr double eps = std::numeric_limits<double>::epsilon();
      const double occupation = density.size() == 1 ? 0.5 : 1.0;
      for (std::size_t local = 0; local < count; ++local) {
        const std::size_t point = begin + local;
        const auto owner = static_cast<std::size_t>(owners[point]);
        if (owner >= atoms) throw std::invalid_argument("invalid stationary PBE grid owner");
        std::array<const double*, 10> jet{};
        for (std::size_t j = 0; j < jet.size(); ++j)
          jet[j] = tile_ao.data() + (j * count + local) * n;
        const std::array<const double*, 3> first{jet[1], jet[2], jet[3]};
        double rho[2]{}, grad_rho[2][3]{}, tau[2]{};
        for (std::size_t spin = 0; spin < density.size(); ++spin) {
          std::array<double, 5> features{};
          bool projected_ok = false;
          if (any_projected && projection_norm[spin]) {
            const double* spin_panel = grad_panels.data() + spin * spin_stride;
            const double* p0 = spin_panel + local * n;
            if (gga_projected_features(jet[0], first, p0, n, *projection_norm[spin], features)) {
              projected_ok = true;
              if (meta) {
                double tau_val = 0.0;
                double dphi_norm2 = 0.0;
                for (unsigned axis = 0; axis < 3; ++axis) {
                  const double* dk = first[axis];
                  const double* pk = spin_panel + ((axis + 1) * count + local) * n;
                  for (std::size_t mu = 0; mu < n; ++mu) {
                    tau_val += 0.5 * dk[mu] * pk[mu];
                    dphi_norm2 += dk[mu] * dk[mu];
                  }
                }
                const double tau_roundoff =
                    32.0 * eps * static_cast<double>(n) * (*projection_norm[spin]) * dphi_norm2;
                if (!std::isfinite(tau_roundoff) || !std::isfinite(tau_val) ||
                    tau_val <= std::max(1.0e-100, tau_roundoff)) {
                  projected_ok = false;
                } else {
                  features[4] = tau_val;
                }
              }
            }
          }
          if (!projected_ok) {
            features = rks_features(jet[0], first, n, density[spin], nullptr, meta ? 15U : 7U);
          }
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
        acc_energy += weight * xc.energy;
        weight_sensitivity[point] = xc.energy;

        // The grid point follows owner O. At fixed global quadrature index,
        // d(phi_mu)/dR_A = (delta_{A,O} - delta_{A,center(mu)}) grad_r(phi_mu).
        // Differentiating grad_r(rho) additionally requires Hessian AO jets.
        for (std::size_t spin = 0; spin < density.size(); ++spin) {
          const double c_rho = 2.0 * (density.size() == 1 ? (xc.rho[0] + xc.rho[1]) : xc.rho[spin]);
          const double c_grad[3]{
              2.0 * (density.size() == 1 ? (xc.gradient[0][0] + xc.gradient[1][0])
                                         : xc.gradient[spin][0]),
              2.0 * (density.size() == 1 ? (xc.gradient[0][1] + xc.gradient[1][1])
                                         : xc.gradient[spin][1]),
              2.0 * (density.size() == 1 ? (xc.gradient[0][2] + xc.gradient[1][2])
                                         : xc.gradient[spin][2]),
          };
          // kinetic is vtau/2; the two symmetric density legs cancel tau's 1/2,
          // leaving vtau times Hessian(phi_mu) D grad(phi_nu).
          const double c_kin =
              2.0 * (density.size() == 1 ? (xc.kinetic[0] + xc.kinetic[1]) : xc.kinetic[spin]);

          if (any_projected && projection_norm[spin]) {
            const double* spin_panel = grad_panels.data() + spin * spin_stride;
            const double* p0 = spin_panel + local * n;
            const double* p1 = spin_panel + (count + local) * n;
            const double* p2 = spin_panel + (2 * count + local) * n;
            const double* p3 = spin_panel + (3 * count + local) * n;
            const double w_occ = weight * occupation;
            for (std::size_t mu = 0; mu < n; ++mu) {
              const std::size_t center = ao_centers[mu];
              if (center == owner && !split) continue;
              const double dp = p0[mu];
              const double dj0 = p1[mu];
              const double dj1 = p2[mu];
              const double dj2 = p3[mu];
              for (unsigned axis = 0; axis < 3; ++axis) {
                const double d_axis = jet[axis + 1][mu];
                const double h0 = jet[hessian[axis][0]][mu];
                const double h1 = jet[hessian[axis][1]][mu];
                const double h2 = jet[hessian[axis][2]][mu];
                const double derivative =
                    c_rho * d_axis * dp + c_grad[0] * (h0 * dp + d_axis * dj0) +
                    c_grad[1] * (h1 * dp + d_axis * dj1) + c_grad[2] * (h2 * dp + d_axis * dj2) +
                    c_kin * (h0 * dj0 + h1 * dj1 + h2 * dj2);
                const double contribution = w_occ * derivative;
                if (split) {
                  acc_components[3 * center + axis] -= contribution;
                  acc_components[ncoord + 3 * owner + axis] += contribution;
                }
                if (center != owner) {
                  acc_gradient[3 * owner + axis] += contribution;
                  acc_gradient[3 * center + axis] -= contribution;
                }
              }
            }
            continue;
          }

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
          for (std::size_t mu = 0; mu < n; ++mu) {
            const std::size_t center = ao_centers[mu];
            if (center == owner && !split) continue;
            const double dp = local_density_phi[mu];
            const double dj0 = local_density_jet[3 * mu + 0];
            const double dj1 = local_density_jet[3 * mu + 1];
            const double dj2 = local_density_jet[3 * mu + 2];
            for (unsigned axis = 0; axis < 3; ++axis) {
              const double d_axis = jet[axis + 1][mu];
              const double h0 = jet[hessian[axis][0]][mu];
              const double h1 = jet[hessian[axis][1]][mu];
              const double h2 = jet[hessian[axis][2]][mu];
              const double derivative = c_rho * d_axis * dp + c_grad[0] * (h0 * dp + d_axis * dj0) +
                                        c_grad[1] * (h1 * dp + d_axis * dj1) +
                                        c_grad[2] * (h2 * dp + d_axis * dj2) +
                                        c_kin * (h0 * dj0 + h1 * dj1 + h2 * dj2);
              const double contribution = weight * derivative;
              // Co-translated terms cancel in the total, but each independent
              // source must still publish its own term, including owner AOs.
              if (split) {
                acc_components[3 * center + axis] -= contribution;
                acc_components[ncoord + 3 * owner + axis] += contribution;
              }
              if (center != owner) {
                acc_gradient[3 * owner + axis] += contribution;
                acc_gradient[3 * center + axis] -= contribution;
              }
            }
          }
        }
      }
    };

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    const std::size_t num_tiles = (npoints + tile_points - 1) / tile_points;
    const std::size_t grad_ao_bytes = host_xc_ao_tile_elements(n, max_points, 2) * sizeof(double);
    const std::size_t grad_thread_bytes =
        grad_ao_bytes + (any_projected ? grad_panel_bytes : 0) + 4 * n * sizeof(double);
    const unsigned grad_mem_cap =
        grad_thread_bytes > 0 ? static_cast<unsigned>(std::max<std::size_t>(
                                    1, host_xc_parallel_scratch_budget() / grad_thread_bytes))
                              : 8U;
    const bool parallel_work =
        num_tiles > 1U && n > 0 && npoints >= (kHostXcParallelMinWork + n - 1) / n;
    const unsigned web_nthreads =
        parallel_work ? runtime::web_threads::worker_count(num_tiles, grad_mem_cap) : 1U;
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
        std::vector<double> local_panels;
        if (any_projected) local_panels.resize(grad_panel_bytes / sizeof(double));
        for (std::size_t tile = tid; tile < num_tiles; tile += active) {
          const std::size_t begin = tile * tile_points;
          const std::size_t count = std::min(tile_points, npoints - begin);
          run_grad_tile(begin, count, local_ao, local_density_phi, local_density_jet, local_panels,
                        acc.energy, acc.gradient, acc.components, false);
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
    {
      std::vector<double> grad_panels;
      if (any_projected) grad_panels.resize(grad_panel_bytes / sizeof(double));
      for (std::size_t begin = 0; begin < npoints; begin += tile_points) {
        const std::size_t count = std::min(tile_points, npoints - begin);
        run_grad_tile(begin, count, ao, density_phi, density_jet, grad_panels, result.energy,
                      result.gradient, result.components, true);
      }
    }
#ifdef __EMSCRIPTEN__
  }  // if (!used_webgpu_xc_force)
#endif
  const auto partition = [&] {
#ifdef __EMSCRIPTEN__
    runtime::web_phase_profile::ScopedTimer becke_timer(
        runtime::web_phase_profile::active().xc_force_becke_seconds);
#endif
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
} catch (const std::bad_alloc&) {
  if (!allow_panel) throw;
  return stationary_gga_xc_derivative(basis, grid, density, tile_points, b3lyp, exchange_scale,
                                      correlation_scale, split, meta, false);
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
