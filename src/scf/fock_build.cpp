#include "scf/fock_build.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "generativeqc/generativeqc.hpp"
#include "integrals/packed_spherical_eri.hpp"
#include "integrals/s_integrals.hpp"
#include "runtime/df_progress_trace.hpp"
#include "tensor/cpu_compensated_sum.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf {
namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}
bool valid(FockSpin value) {
  return value == FockSpin::Restricted || value == FockSpin::Unrestricted;
}
bool valid(FockBackend value) { return value == FockBackend::Cpu || value == FockBackend::Cuda; }
bool valid(FockApproximation value) {
  return value == FockApproximation::Exact || value == FockApproximation::DensityFitted ||
         value == FockApproximation::SeminumericalCosx;
}
bool valid(FockOperator value) {
  return value == FockOperator::FullRange || value == FockOperator::ShortRange ||
         value == FockOperator::LongRange;
}
void canonicalize(FockTermSpec& term) {
  require(valid(term.op) && valid(term.approximation), "unknown Fock term operator/provider");
  require(std::isfinite(term.coefficient) && std::isfinite(term.omega) && term.omega >= 0.0,
          "Fock coefficients and nonnegative range parameters must be finite");
  if (!term.present) {
    term = {false, 0.0, FockOperator::FullRange, 0.0, FockApproximation::Exact};
    return;
  }
  if (term.op == FockOperator::FullRange) {
    require(term.omega == 0.0, "full-range Fock terms require omega=0");
  } else {
    require(term.approximation == FockApproximation::Exact ||
                (term.approximation == FockApproximation::DensityFitted &&
                 term.op == FockOperator::LongRange && term.omega > 0.0),
            "range-separated Fock terms require exact or positive-omega long-range DF");
  }
  if (term.approximation == FockApproximation::SeminumericalCosx) {
    const auto& cosx = term.cosx;
    require(cosx.version == 1 && cosx.grid_version == 1 && cosx.radial_points > 0 &&
                cosx.angular_polar > 0 && cosx.angular_azimuth > 0 &&
                cosx.partition_iterations > 0 && std::isfinite(cosx.coincident_tolerance) &&
                cosx.coincident_tolerance > 0.0,
            "COSX v1 requires a complete finite explicit grid identity");
    for (double radius : cosx.element_radii)
      require(std::isfinite(radius) && radius >= 0.0,
              "COSX element radii must be finite and nonnegative");
    require(cosx.symmetrize && !cosx.overlap_fitting && !cosx.screening,
            "COSX v1 is explicitly symmetrized, unfitted and unscreened");
  } else {
    // Irrelevant approximation metadata must not perturb exact/DF identities.
    term.cosx = {};
  }
  // Eliminate negative zero from serialized mathematical identities.
  if (term.coefficient == 0.0) term.coefficient = 0.0;
  if (term.op == FockOperator::FullRange) term.omega = 0.0;
}
bool standard_hf_terms(const FockBuildSpec& spec, FockApproximation approximation) {
  return spec.coulomb.present && spec.exchange.present && spec.coulomb.coefficient == 1.0 &&
         spec.exchange.coefficient == (spec.spin == FockSpin::Restricted ? -0.5 : -1.0) &&
         spec.coulomb.op == FockOperator::FullRange &&
         spec.exchange.op == FockOperator::FullRange && spec.coulomb.omega == 0.0 &&
         spec.exchange.omega == 0.0 && spec.coulomb.approximation == approximation &&
         spec.exchange.approximation == approximation;
}
void require_cpu_exact_consumer(const ResolvedFockBuild& strategy) {
  validate_resolved_fock_build(strategy);
  require(strategy.spec.version == 1 && valid(strategy.spec.spin) &&
              strategy.spec.derivative_order <= 1 && strategy.backend == FockBackend::Cpu &&
              strategy.schedule == FockSchedule::CpuReference &&
              strategy.precision == FockPrecision::Float64,
          "exact raw Fock consumer requires a resolved CPU exact strategy");
  for (const auto* term : {&strategy.spec.coulomb, &strategy.spec.exchange}) {
    if (!term->present) continue;
    require(std::isfinite(term->coefficient) && term->approximation == FockApproximation::Exact,
            "exact raw Fock consumer cannot execute another provider");
    require(term->op == FockOperator::FullRange ? term->omega == 0.0
                                                : std::isfinite(term->omega) && term->omega >= 0.0,
            "exact raw Fock consumer has inconsistent operator/range identity");
  }
  require(!(strategy.spec.coulomb.present && strategy.spec.exchange.present &&
            strategy.spec.exchange.op != FockOperator::FullRange),
          "one dense exact tensor cannot serve Coulomb and range exchange together");
}
std::size_t matrix_size(std::size_t nbf) {
  require(nbf > 0 && nbf <= std::numeric_limits<std::size_t>::max() / nbf,
          "invalid Fock matrix dimension");
  return nbf * nbf;
}
void validate_densities(FockSpin spin, std::size_t count, std::span<const double> density,
                        std::span<const double> beta) {
  require(density.size() == count, "Fock density dimensions do not match the AO basis");
  require(spin == FockSpin::Unrestricted ? beta.size() == count : beta.empty(),
          "Fock spin-density layout does not match the requested spin semantics");
  for (double value : density) require(std::isfinite(value), "nonfinite Fock density");
  for (double value : beta) require(std::isfinite(value), "nonfinite Fock spin density");
}

template <bool Unrestricted, bool Coulomb, bool Exchange, class ReadValue>
void contract_exact_source_major(std::size_t nbf, const ReadValue& read,
                                 std::span<const double> density, std::span<const double> beta,
                                 DirectJkMatrices& result) {
  // Consume each stored [i,a,b,c] once. J[i,a] retains its (b,c) reduction
  // order, while each K[i,b] retains its (a,c) order. The existing output row
  // carries K between a values; no ERI copy or additional workspace is needed.
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t a = 0; a < nbf; ++a) {
      double coulomb = 0.0;
      for (std::size_t b = 0; b < nbf; ++b) {
        const std::size_t ib = i * nbf + b;
        double exchange_alpha = Exchange ? result.exchange_alpha[ib] : 0.0;
        double exchange_beta = Exchange && Unrestricted ? result.exchange_beta[ib] : 0.0;
        for (std::size_t c = 0; c < nbf; ++c) {
          const double value = read(i, a, b, c);
          if constexpr (Coulomb) {
            const std::size_t bc = b * nbf + c;
            const double alpha = density[bc];
            const double beta_value = Unrestricted ? beta[bc] : 0.0;
            coulomb += (Unrestricted ? alpha + beta_value : alpha) * value;
          }
          if constexpr (Exchange) {
            const std::size_t ac = a * nbf + c;
            exchange_alpha += density[ac] * value;
            if constexpr (Unrestricted) exchange_beta += beta[ac] * value;
          }
        }
        if constexpr (Exchange) {
          result.exchange_alpha[ib] = exchange_alpha;
          if constexpr (Unrestricted) result.exchange_beta[ib] = exchange_beta;
        }
      }
      if constexpr (Coulomb) result.coulomb[i * nbf + a] = coulomb;
    }
  }
  result.coulomb_exchange_work = CoulombExchangeWork::empty();
  if constexpr (Coulomb) ++result.coulomb_exchange_work.coulomb_applications;
  if constexpr (Exchange)
    result.coulomb_exchange_work.exchange_applications += Unrestricted ? 2U : 1U;
}

template <class ReadValue>
void dispatch_exact_contraction(const FockBuildSpec& spec, std::size_t basis, const ReadValue& read,
                                std::span<const double> density, std::span<const double> beta,
                                DirectJkMatrices& result) {
  if (spec.spin == FockSpin::Unrestricted) {
    if (!spec.exchange.present)
      contract_exact_source_major<true, true, false>(basis, read, density, beta, result);
    else if (!spec.coulomb.present)
      contract_exact_source_major<true, false, true>(basis, read, density, beta, result);
    else
      contract_exact_source_major<true, true, true>(basis, read, density, beta, result);
  } else if (!spec.exchange.present) {
    contract_exact_source_major<false, true, false>(basis, read, density, beta, result);
  } else if (!spec.coulomb.present) {
    contract_exact_source_major<false, false, true>(basis, read, density, beta, result);
  } else {
    contract_exact_source_major<false, true, true>(basis, read, density, beta, result);
  }
}

/** Visit each eightfold orbit once, in its stored pair-triangle order. Coulomb
 * uses its lower output triangle as scratch and mirrors it on return. Exchange
 * scatters every distinct ordered tuple, even for nonsymmetric spin densities.
 * The reduction order differs from the ordered path; neither changes precision.
 */
template <bool Unrestricted, bool Coulomb, bool Exchange>
void contract_packed_orbits(const integrals::PackedSphericalEri& eri,
                            std::span<const double> density, std::span<const double> beta,
                            DirectJkMatrices& result) {
  const auto basis = eri.basis();
  const auto values = eri.values();
  std::size_t cursor{};
  const auto total = [&](std::size_t index) {
    if constexpr (Unrestricted) return density[index] + beta[index];
    return density[index];
  };
  const auto charge = [&](std::size_t high, std::size_t low) {
    const double first = total(high * basis + low);
    return high == low ? first : first + total(low * basis + high);
  };
  const auto exchange = [&](std::size_t output, std::size_t input, double value) {
    result.exchange_alpha[output] += density[input] * value;
    if constexpr (Unrestricted) result.exchange_beta[output] += beta[input] * value;
  };
  const auto scatter = [&](std::size_t first_high, std::size_t first_low, std::size_t second_high,
                           std::size_t second_low, double value) {
    const auto high_row = first_high * basis;
    const auto low_row = first_low * basis;
    exchange(high_row + second_high, low_row + second_low, value);
    if (second_high != second_low) exchange(high_row + second_low, low_row + second_high, value);
    if (first_high != first_low) {
      exchange(low_row + second_high, high_row + second_low, value);
      if (second_high != second_low) exchange(low_row + second_low, high_row + second_high, value);
    }
  };
  for (std::size_t left_high = 0; left_high < basis; ++left_high) {
    for (std::size_t left_low = 0; left_low <= left_high; ++left_low) {
      const auto left_index = left_high * basis + left_low;
      const double left_charge = Coulomb ? charge(left_high, left_low) : 0.0;
      double left_output = Coulomb ? result.coulomb[left_index] : 0.0;
      for (std::size_t right_high = 0; right_high <= left_high; ++right_high) {
        const auto stop = right_high == left_high ? left_low : right_high + 1;
        for (std::size_t right_low = 0; right_low < stop; ++right_low) {
          const double value = values[cursor++];
          if constexpr (Coulomb) {
            left_output += charge(right_high, right_low) * value;
            result.coulomb[right_high * basis + right_low] += left_charge * value;
          }
          if constexpr (Exchange) {
            scatter(left_high, left_low, right_high, right_low, value);
            scatter(right_high, right_low, left_high, left_low, value);
          }
        }
      }
      const double diagonal = values[cursor++];
      if constexpr (Coulomb) result.coulomb[left_index] = left_output + left_charge * diagonal;
      if constexpr (Exchange) scatter(left_high, left_low, left_high, left_low, diagonal);
    }
  }
  if constexpr (Coulomb) {
    for (std::size_t row = 0; row < basis; ++row)
      for (std::size_t column = 0; column < row; ++column)
        result.coulomb[column * basis + row] = result.coulomb[row * basis + column];
    ++result.coulomb_exchange_work.coulomb_applications;
  }
  if constexpr (Exchange)
    result.coulomb_exchange_work.exchange_applications += Unrestricted ? 2U : 1U;
}

void dispatch_packed_orbits(const FockBuildSpec& spec, const integrals::PackedSphericalEri& eri,
                            std::span<const double> density, std::span<const double> beta,
                            DirectJkMatrices& result) {
  const auto dispatch_spin = [&]<bool Unrestricted>() {
    if (!spec.exchange.present)
      contract_packed_orbits<Unrestricted, true, false>(eri, density, beta, result);
    else if (!spec.coulomb.present)
      contract_packed_orbits<Unrestricted, false, true>(eri, density, beta, result);
    else
      contract_packed_orbits<Unrestricted, true, true>(eri, density, beta, result);
  };
  if (spec.spin == FockSpin::Unrestricted)
    dispatch_spin.template operator()<true>();
  else
    dispatch_spin.template operator()<false>();
}

constexpr FockProviderCapabilities supported_fock_domain() {
  FockProviderCapabilities capabilities;
  capabilities.restricted = true;
  capabilities.unrestricted = true;
  capabilities.full_range = true;
  capabilities.maximum_derivative_order = 1;
  capabilities.maximum_angular_momentum = 3;
  capabilities.cartesian = true;
  capabilities.spherical = true;
  capabilities.batching = true;
  capabilities.coulomb = true;
  capabilities.exchange = true;
  capabilities.independent_terms = true;
  capabilities.arbitrary_coefficients = true;
  return capabilities;
}

constexpr FockProviderCapabilities cpu_exact_fock_domain() {
  auto capabilities = supported_fock_domain();
  capabilities.short_range = true;
  capabilities.long_range = true;
  return capabilities;
}

constexpr FockProviderCapabilities density_fitted_fock_domain() {
  auto capabilities = supported_fock_domain();
  capabilities.long_range = true;
  return capabilities;
}

constexpr FockProviderCapabilities cuda_exact_fock_domain() {
  auto capabilities = supported_fock_domain();
  capabilities.short_range = true;
  capabilities.long_range = true;
  return capabilities;
}

constexpr FockProviderCapabilities cosx_fock_domain() {
  FockProviderCapabilities capabilities;
  capabilities.restricted = true;
  capabilities.unrestricted = true;
  capabilities.full_range = true;
  capabilities.maximum_derivative_order = 1;
  capabilities.maximum_angular_momentum = 3;
  capabilities.cartesian = true;
  capabilities.spherical = true;
  capabilities.batching = false;
  capabilities.coulomb = false;
  capabilities.exchange = true;
  capabilities.independent_terms = true;
  capabilities.arbitrary_coefficients = true;
  return capabilities;
}

constexpr FockProviderRegistration make_registration(
    std::string_view name, FockApproximation approximation, runtime::ProviderBackend backend,
    runtime::ProviderAvailability availability, std::string_view reason,
    std::string_view provenance, FockProviderCapabilities capabilities = supported_fock_domain()) {
  return {{"scf.fock", name, 1, backend},
          {approximation, capabilities},
          availability,
          runtime::ProviderFallback::None,
          runtime::ProviderRequirement::PreparedState | runtime::ProviderRequirement::Resources,
          reason,
          provenance};
}

#if GENERATIVEQC_HAS_CUDA
constexpr auto kCudaAvailability = runtime::ProviderAvailability::Executable;
constexpr std::string_view kCudaReason{};
constexpr auto kCosxCudaAvailability = runtime::ProviderAvailability::Executable;
constexpr std::string_view kCosxCudaReason{};
#else
constexpr auto kCudaAvailability = runtime::ProviderAvailability::NotBuilt;
constexpr std::string_view kCudaReason = "CUDA support was not compiled into this build";
constexpr auto kCosxCudaAvailability = runtime::ProviderAvailability::NotBuilt;
constexpr std::string_view kCosxCudaReason = "CUDA support was not compiled into this build";
#endif

constexpr std::array<FockProviderRegistration, 6> kFockProviders{{
    make_registration("cpu.exact", FockApproximation::Exact, runtime::ProviderBackend::Cpu,
                      runtime::ProviderAvailability::Executable, {}, "src/scf/fock_provider.cpp",
                      cpu_exact_fock_domain()),
    make_registration("cpu.df", FockApproximation::DensityFitted, runtime::ProviderBackend::Cpu,
                      runtime::ProviderAvailability::Executable, {}, "src/scf/fock_provider.cpp",
                      density_fitted_fock_domain()),
    make_registration("cuda.exact", FockApproximation::Exact, runtime::ProviderBackend::Cuda,
                      kCudaAvailability, kCudaReason, "src/scf/cuda_fock_provider.cpp",
                      cuda_exact_fock_domain()),
    make_registration("cuda.df", FockApproximation::DensityFitted, runtime::ProviderBackend::Cuda,
                      kCudaAvailability, kCudaReason, "src/scf/cuda_fock_provider.cpp",
                      density_fitted_fock_domain()),
    make_registration("cpu.cosx", FockApproximation::SeminumericalCosx,
                      runtime::ProviderBackend::Cpu, runtime::ProviderAvailability::Unavailable,
                      "the CPU COSX path is a correctness oracle, not a Fock provider",
                      "src/dft/cosx_reference.cpp", cosx_fock_domain()),
    make_registration("cuda.cosx", FockApproximation::SeminumericalCosx,
                      runtime::ProviderBackend::Cuda, kCosxCudaAvailability, kCosxCudaReason,
                      "src/dft/cosx_fock_provider.cpp", cosx_fock_domain()),
}};

runtime::ProviderBackend registry_backend(FockBackend backend) {
  return backend == FockBackend::Cpu ? runtime::ProviderBackend::Cpu
                                     : runtime::ProviderBackend::Cuda;
}

}  // namespace

const FockProviderRegistration& fock_provider_registration(FockApproximation approximation,
                                                           FockBackend backend) {
  require(valid(approximation) && valid(backend), "unknown Fock provider/backend");
  const auto execution_backend = registry_backend(backend);
  for (const auto& provider : kFockProviders)
    if (provider.domain.approximation == approximation &&
        provider.identity.backend == execution_backend)
      return provider;
  throw std::logic_error("valid Fock provider/backend has no registry entry");
}

FockProviderCapabilities fock_provider_capabilities(FockApproximation approximation,
                                                    FockBackend backend) {
  const auto& provider = fock_provider_registration(approximation, backend);
  FockProviderCapabilities capabilities;
  capabilities.provider_version = provider.identity.version;
  if (!runtime::provider_executable(provider)) return capabilities;
  capabilities = provider.domain.capabilities;
  capabilities.available = true;
  capabilities.provider_version = provider.identity.version;
  return capabilities;
}

void require_fock_provider_executable(FockApproximation approximation, FockBackend backend) {
  const auto& provider = fock_provider_registration(approximation, backend);
  if (!runtime::provider_executable(provider))
    throw generativeqc::Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                              runtime::provider_diagnostic(provider, "Fock preparation"));
}

FockCosxSpec make_cosx_v1_spec(std::size_t radial_points, std::size_t angular_polar,
                               std::size_t angular_azimuth, unsigned partition_iterations,
                               double coincident_tolerance, std::array<double, 119> element_radii) {
  FockCosxSpec spec;
  spec.version = 1;
  spec.grid_version = 1;
  spec.radial_points = radial_points;
  spec.angular_polar = angular_polar;
  spec.angular_azimuth = angular_azimuth;
  spec.partition_iterations = partition_iterations;
  spec.coincident_tolerance = coincident_tolerance;
  spec.element_radii = std::move(element_radii);
  spec.symmetrize = true;
  return spec;
}

FockBuildSpec make_hf_fock_spec(FockSpin spin, FockApproximation approximation) {
  require(valid(spin) && (approximation == FockApproximation::Exact ||
                          approximation == FockApproximation::DensityFitted),
          "HF helper requires an exact or density-fitted J/K approximation");
  FockBuildSpec spec;
  spec.spin = spin;
  spec.coulomb.approximation = approximation;
  spec.exchange.approximation = approximation;
  spec.exchange.coefficient = spin == FockSpin::Restricted ? -0.5 : -1.0;
  return spec;
}

ResolvedFockBuild resolve_fock_build(FockBuildSpec spec, FockBackend backend,
                                     double screening_tolerance, double metric_relative_threshold) {
  require(spec.version == 1, "unsupported FockBuildSpec version");
  require(valid(spec.spin) && valid(backend), "unknown Fock spin/backend");
  require(spec.derivative_order <= 1, "second Fock derivatives are not implemented");
  require(std::isfinite(screening_tolerance) && screening_tolerance >= 0.0,
          "Fock screening tolerance must be nonnegative and finite");
  canonicalize(spec.coulomb);
  canonicalize(spec.exchange);
  auto validate_term = [&](const FockTermSpec& term, bool coulomb) {
    if (!term.present) return;
    if (coulomb && term.op != FockOperator::FullRange)
      throw std::invalid_argument("range-separated Coulomb is not implemented");
    const auto& capability =
        fock_provider_registration(term.approximation, backend).domain.capabilities;
    require(coulomb ? capability.coulomb : capability.exchange,
            coulomb ? "requested Fock provider does not implement Coulomb"
                    : "requested Fock provider does not implement exchange");
    require(spec.spin == FockSpin::Restricted ? capability.restricted : capability.unrestricted,
            "requested Fock spin convention is outside the provider domain");
    require(spec.derivative_order <= capability.maximum_derivative_order,
            "requested Fock derivative order is outside the provider domain");
    require(term.op == FockOperator::FullRange    ? capability.full_range
            : term.op == FockOperator::ShortRange ? capability.short_range
                                                  : capability.long_range,
            "requested Fock operator is outside the provider domain");
  };
  validate_term(spec.coulomb, true);
  validate_term(spec.exchange, false);
  if (backend == FockBackend::Cpu && spec.derivative_order && spec.exchange.present &&
      spec.exchange.op != FockOperator::FullRange &&
      spec.exchange.approximation != FockApproximation::DensityFitted)
    throw std::invalid_argument(
        "range-separated Fock derivatives are not integrated into the common provider");
  const bool fitted =
      (spec.coulomb.present && spec.coulomb.approximation == FockApproximation::DensityFitted) ||
      (spec.exchange.present && spec.exchange.approximation == FockApproximation::DensityFitted);
  if (spec.exchange.present && spec.exchange.approximation == FockApproximation::DensityFitted &&
      spec.exchange.op == FockOperator::LongRange)
    require(!spec.coulomb.present, "long-range DF exchange requires a separate metric owner");
  const bool cosx =
      spec.exchange.present && spec.exchange.approximation == FockApproximation::SeminumericalCosx;
  if (fitted) {
    require(std::isfinite(metric_relative_threshold) && metric_relative_threshold > 0.0 &&
                metric_relative_threshold < 1.0,
            "DF metric relative threshold must lie strictly between zero and one");
  }
  ResolvedFockBuild result;
  result.spec = std::move(spec);
  result.backend = backend;
  const bool fitted_hf = standard_hf_terms(result.spec, FockApproximation::DensityFitted);
  if (backend == FockBackend::Cuda)
    result.schedule = fitted_hf ? FockSchedule::CudaDfResident
                      : standard_hf_terms(result.spec, FockApproximation::Exact)
                          ? FockSchedule::CudaFused
                          : FockSchedule::CudaIndependent;
  else
    result.schedule = fitted || cosx ? FockSchedule::CpuIndependent : FockSchedule::CpuReference;
  result.screening_tolerance = screening_tolerance;
  result.metric_relative_threshold = fitted ? metric_relative_threshold : 0.0;
  return result;
}

void validate_resolved_fock_build(const ResolvedFockBuild& strategy) {
  require(
      strategy == resolve_fock_build(strategy.spec, strategy.backend, strategy.screening_tolerance,
                                     strategy.metric_relative_threshold),
      "Fock execution state differs from its resolved mathematical request");
}

void require_exact_direct_strategy(const ResolvedFockBuild& strategy, FockSpin spin,
                                   FockBackend backend) {
  require(valid(spin) && valid(backend) && strategy.spec.version == 1 &&
              strategy.spec.spin == spin && strategy.backend == backend &&
              strategy.spec.derivative_order == 1 && strategy.precision == FockPrecision::Float64 &&
              standard_hf_terms(strategy.spec, FockApproximation::Exact) &&
              strategy.schedule == (backend == FockBackend::Cpu ? FockSchedule::CpuReference
                                                                : FockSchedule::CudaFused) &&
              std::isfinite(strategy.screening_tolerance) && strategy.screening_tolerance >= 0.0,
          "HF direct energy/force execution requires its resolved exact standard HF strategy");
}

DirectJkMatrices build_exact_direct_jk(const ResolvedFockBuild& strategy, std::size_t nbf,
                                       std::span<const double> eri, std::span<const double> density,
                                       std::span<const double> beta) {
  require_cpu_exact_consumer(strategy);
  const std::size_t count = matrix_size(nbf);
  validate_densities(strategy.spec.spin, count, density, beta);
  if (!strategy.spec.coulomb.present && !strategy.spec.exchange.present) {
    DirectJkMatrices result;
    result.coulomb_exchange_work = CoulombExchangeWork::empty();
    result.nbf = nbf;
    return result;
  }
  require(count <= std::numeric_limits<std::size_t>::max() / count && eri.size() == count * count,
          "exact Fock ERI dimensions do not match the AO basis");
  const bool unrestricted = strategy.spec.spin == FockSpin::Unrestricted;
  DirectJkMatrices result;
  result.nbf = nbf;
  if (strategy.spec.coulomb.present) result.coulomb.resize(count);
  if (strategy.spec.exchange.present) {
    result.exchange_alpha.resize(count);
    if (unrestricted) result.exchange_beta.resize(count);
  }

  // Pure restricted Coulomb is exactly a dense (AO-pair)x(AO-pair) matrix-vector
  // product in the stored chemists-order ERI layout. Reuse the shared CPU BLAS
  // boundary instead of paying the generic scalar J/K quartet loop when K is absent.
  if (strategy.spec.coulomb.present && !strategy.spec.exchange.present && !unrestricted) {
    tensor::cpu_gemv('N', count, count, eri.data(), density.data(), result.coulomb.data());
    result.coulomb_exchange_work = {true, 1, 0};
    return result;
  }

  const auto read = [&](auto first, auto second, auto third, auto fourth) {
    return eri[((first * nbf + second) * nbf + third) * nbf + fourth];
  };
  dispatch_exact_contraction(strategy.spec, nbf, read, density, beta, result);
  return result;
}

DirectJkMatrices build_packed_spherical_jk(const ResolvedFockBuild& strategy,
                                           const integrals::PackedSphericalEri& eri,
                                           std::span<const double> density,
                                           std::span<const double> beta,
                                           PackedEriContraction contraction) {
  require_cpu_exact_consumer(strategy);
  require(
      strategy.spec.derivative_order == 0 &&
          (!strategy.spec.exchange.present || strategy.spec.exchange.op == FockOperator::FullRange),
      "packed spherical J/K requires value-only full-range ERIs");
  const auto basis = eri.basis();
  const auto count = matrix_size(basis);
  validate_densities(strategy.spec.spin, count, density, beta);
  DirectJkMatrices result;
  result.nbf = basis;
  result.coulomb_exchange_work = CoulombExchangeWork::empty();
  if (!strategy.spec.coulomb.present && !strategy.spec.exchange.present) return result;
  if (strategy.spec.coulomb.present) result.coulomb.resize(count);
  if (strategy.spec.exchange.present) {
    result.exchange_alpha.resize(count);
    if (strategy.spec.spin == FockSpin::Unrestricted) result.exchange_beta.resize(count);
  }
  if (contraction == PackedEriContraction::Streamed) {
    dispatch_packed_orbits(strategy.spec, eri, density, beta, result);
    return result;
  }
  require(contraction == PackedEriContraction::Ordered, "unknown packed ERI contraction order");
  const auto read = [&](auto first, auto second, auto third, auto fourth) {
    return eri.value(first, second, third, fourth);
  };
  dispatch_exact_contraction(strategy.spec, basis, read, density, beta, result);
  return result;
}

DirectJkMatrices build_shell_direct_jk(const ResolvedFockBuild& strategy,
                                       const integrals::CoulombShellStream& source,
                                       std::span<const double> density,
                                       std::span<const double> beta) {
  require_cpu_exact_consumer(strategy);
  const auto& spec = strategy.spec;
  require(!spec.derivative_order &&
              (!spec.exchange.present || spec.exchange.op == FockOperator::FullRange),
          "shell direct J/K requires value-only full-range ERIs");
  const auto basis = source.basis();
  const auto count = matrix_size(basis);
  validate_densities(spec.spin, count, density, beta);
  DirectJkMatrices result;
  result.nbf = basis;
  result.coulomb_exchange_work = CoulombExchangeWork::empty();
  if (!spec.coulomb.present && !spec.exchange.present) return result;
  if (spec.coulomb.present) result.coulomb.resize(count);
  if (spec.exchange.present) {
    result.exchange_alpha.resize(count);
    if (!beta.empty()) result.exchange_beta.resize(count);
  }
  // Unlike ordered packed AO pairs, shell-stream bra/ket order is sorted by
  // the size of the bound. Only equality, not ordering, controls multiplicity.
  const auto charge = [&](std::size_t first, std::size_t second) {
    const auto forward = first * basis + second, reverse = second * basis + first;
    auto total = density[forward] + (beta.empty() ? 0.0 : beta[forward]);
    if (first != second) total += density[reverse] + (beta.empty() ? 0.0 : beta[reverse]);
    return total;
  };
  const auto exchange = [&](std::size_t output, std::size_t input, double value) {
    result.exchange_alpha[output] += density[input] * value;
    if (!beta.empty()) result.exchange_beta[output] += beta[input] * value;
  };
  const auto scatter = [&](std::size_t first, std::size_t second, std::size_t third,
                           std::size_t fourth, double value) {
    exchange(first * basis + third, second * basis + fourth, value);
    if (third != fourth) exchange(first * basis + fourth, second * basis + third, value);
    if (first != second) {
      exchange(second * basis + third, first * basis + fourth, value);
      if (third != fourth) exchange(second * basis + fourth, first * basis + third, value);
    }
  };
  runtime::df_progress::Scope trace("cpu_shell_direct_jk");
  const auto work = source.visit([&](const auto& ao, double eri) {
    const auto [first, second, third, fourth] = ao;
    const bool same_pair = first == third && second == fourth;
    if (!std::isfinite(eri)) throw std::runtime_error("nonfinite shell direct Coulomb integral");
    if (spec.coulomb.present) {
      result.coulomb[first * basis + second] += charge(third, fourth) * eri;
      if (!same_pair) result.coulomb[third * basis + fourth] += charge(first, second) * eri;
    }
    if (spec.exchange.present) {
      scatter(first, second, third, fourth, eri);
      if (!same_pair) scatter(third, fourth, first, second, eri);
    }
  });
  trace.number("screened_shell_quartets", work.screened_quartets);
  trace.number("computed_shell_quartets", work.computed_quartets);
  trace.number("computed_primitive_quartets", work.computed_primitive_quartets);
  trace.number("cached_shell_quartets", work.cached_quartets);
#ifdef __EMSCRIPTEN__
  trace.number("compressed_shell_quartets", work.compressed_quartets);
#endif
  if (spec.coulomb.present) {
    for (std::size_t row = 0; row < basis; ++row)
      for (std::size_t column = 0; column < row; ++column)
        result.coulomb[column * basis + row] = result.coulomb[row * basis + column];
    ++result.coulomb_exchange_work.coulomb_applications;
  }
  if (spec.exchange.present)
    result.coulomb_exchange_work.exchange_applications += beta.empty() ? 1U : 2U;
  return result;
}

FockMatrices assemble_fock(const ResolvedFockBuild& strategy, std::span<const double> hcore,
                           const DirectJkMatrices& jk) {
  validate_resolved_fock_build(strategy);
  const std::size_t count = matrix_size(jk.nbf);
  const bool unrestricted = strategy.spec.spin == FockSpin::Unrestricted;
  require(hcore.size() == count, "Fock Hcore dimensions do not match the AO basis");
  require(
      jk.coulomb.size() == (strategy.spec.coulomb.present ? count : 0) &&
          jk.exchange_alpha.size() == (strategy.spec.exchange.present ? count : 0) &&
          jk.exchange_beta.size() == (strategy.spec.exchange.present && unrestricted ? count : 0),
      "raw J/K outputs do not match the resolved Fock terms");
  FockMatrices result;
  result.alpha.assign(hcore.begin(), hcore.end());
  if (unrestricted) result.beta = result.alpha;
  for (std::size_t ij = 0; ij < count; ++ij) {
    const double j =
        strategy.spec.coulomb.present ? strategy.spec.coulomb.coefficient * jk.coulomb[ij] : 0.0;
    const double ka = strategy.spec.exchange.present
                          ? strategy.spec.exchange.coefficient * jk.exchange_alpha[ij]
                          : 0.0;
    result.alpha[ij] += j + ka;
    if (unrestricted) {
      const double kb = strategy.spec.exchange.present
                            ? strategy.spec.exchange.coefficient * jk.exchange_beta[ij]
                            : 0.0;
      result.beta[ij] += j + kb;
    }
  }
  return result;
}

FockEnergyComponents contract_fock_energy_components(const ResolvedFockBuild& strategy,
                                                     const DirectJkMatrices& jk,
                                                     std::span<const double> density,
                                                     std::span<const double> beta) {
  validate_resolved_fock_build(strategy);
  const std::size_t count = matrix_size(jk.nbf);
  validate_densities(strategy.spec.spin, count, density, beta);
  const bool unrestricted = strategy.spec.spin == FockSpin::Unrestricted;
  require(
      jk.coulomb.size() == (strategy.spec.coulomb.present ? count : 0) &&
          jk.exchange_alpha.size() == (strategy.spec.exchange.present ? count : 0) &&
          jk.exchange_beta.size() == (strategy.spec.exchange.present && unrestricted ? count : 0),
      "raw J/K outputs do not match the resolved Fock energy terms");
  FockEnergyComponents result;
  tensor::CpuCompensatedSum coulomb_energy;
  tensor::CpuCompensatedSum exchange_energy;
  for (std::size_t ij = 0; ij < density.size(); ++ij) {
    const double total = density[ij] + (unrestricted ? beta[ij] : 0.0);
    if (strategy.spec.coulomb.present)
      coulomb_energy.add(0.5 * total * strategy.spec.coulomb.coefficient * jk.coulomb[ij]);
    if (strategy.spec.exchange.present) {
      exchange_energy.add(0.5 * density[ij] * strategy.spec.exchange.coefficient *
                          jk.exchange_alpha[ij]);
      if (unrestricted)
        exchange_energy.add(0.5 * beta[ij] * strategy.spec.exchange.coefficient *
                            jk.exchange_beta[ij]);
    }
  }
  result.coulomb = coulomb_energy.value();
  result.exchange = exchange_energy.value();
  return result;
}

double contract_fock_energy(const ResolvedFockBuild& strategy, const DirectJkMatrices& jk,
                            std::span<const double> density, std::span<const double> beta) {
  return contract_fock_energy_components(strategy, jk, density, beta).total();
}

double contract_exact_direct_energy_derivative(const ResolvedFockBuild& strategy, std::size_t nbf,
                                               std::span<const double> eri_derivative,
                                               std::span<const double> density,
                                               std::span<const double> beta) {
  require(strategy.spec.derivative_order == 1, "Fock first derivatives were not requested");
  return contract_fock_energy(
      strategy, build_exact_direct_jk(strategy, nbf, eri_derivative, density, beta), density, beta);
}

}  // namespace generativeqc::scf
