#include "scf/fock_provider.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "scf/cuda_fock_provider.hpp"

namespace generativeqc::scf {
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}
std::size_t product(std::size_t a, std::size_t b) {
  require(b == 0 || a <= std::numeric_limits<std::size_t>::max() / b,
          "Fock provider dimensions overflow");
  return a * b;
}
void finite(std::span<const double> values) {
  for (double value : values) require(std::isfinite(value), "nonfinite Fock provider input");
}
FockBuildSpec selected(FockBuildSpec spec, bool j, bool k) {
  spec.coulomb.present = j;
  spec.exchange.present = k;
  return spec;
}
}  // namespace

CpuFockProviderView::CpuFockProviderView(const integrals::IntegralData& exact,
                                         const std::vector<double>* range_eri,
                                         FockOperator range_operator, double range_omega,
                                         const integrals::PackedSphericalEri* packed_eri,
                                         PackedEriContraction packed_contraction,
                                         const integrals::CoulombShellStream* shell_eri)
    : exact_(&exact),
      range_eri_(range_eri),
      packed_eri_(packed_eri),
      shell_eri_(shell_eri),
      packed_contraction_(packed_contraction),
      range_operator_(range_operator),
      range_omega_(range_omega) {}
CpuFockProviderView::CpuFockProviderView(const DensityFittingScfData& fitted) : fitted_(&fitted) {}
FockApproximation CpuFockProviderView::approximation() const {
  return exact_ ? FockApproximation::Exact : FockApproximation::DensityFitted;
}
std::size_t CpuFockProviderView::nbf() const { return exact_ ? exact_->nbf : fitted_->raw.nbf; }
std::size_t CpuFockProviderView::ncoord() const {
  return exact_ ? exact_->ncoord : fitted_->raw.ncoord;
}

void CpuFockProviderView::validate(const ResolvedFockBuild& strategy) const {
  const std::size_t matrix = product(nbf(), nbf());
  require(nbf() > 0, "empty Fock provider AO basis");
  if (exact_) {
    if (packed_eri_ || shell_eri_) {
      const auto basis = packed_eri_ ? packed_eri_->basis() : shell_eri_->basis();
      require(!(packed_eri_ && shell_eri_) && exact_->eri.empty() && basis == nbf() &&
                  !range_eri_ && !strategy.spec.derivative_order &&
                  (!strategy.spec.exchange.present ||
                   strategy.spec.exchange.op == FockOperator::FullRange),
              "structured Fock provider requires a single exact full-range values-only source");
      if (packed_eri_) finite(packed_eri_->values());
      return;
    }
    const std::size_t count = product(matrix, matrix);
    if (strategy.spec.coulomb.present ||
        (strategy.spec.exchange.present && strategy.spec.exchange.op == FockOperator::FullRange)) {
      require(exact_->eri.size() == count, "exact Fock provider ERI shape mismatch");
      finite(exact_->eri);
    }
    if (strategy.spec.exchange.present && strategy.spec.exchange.op != FockOperator::FullRange) {
      require(range_eri_ && range_operator_ == strategy.spec.exchange.op &&
                  range_omega_ == strategy.spec.exchange.omega && range_eri_->size() == count,
              "range-separated Fock provider operator/omega/tensor mismatch");
      finite(*range_eri_);
    }
    if (strategy.spec.derivative_order) {
      require(exact_->eri_derivative.size() == product(ncoord(), count),
              "exact Fock provider derivative shape mismatch");
      finite(exact_->eri_derivative);
    }
  } else {
    const auto& raw = fitted_->raw;
    const auto& b = fitted_->three_center;
    const std::size_t metric = product(raw.naux, raw.naux);
    require(fitted_->metric_relative_threshold == strategy.metric_relative_threshold,
            "DF value/response metric cutoff differs from the resolved provider");
    const auto& exchange = strategy.spec.exchange;
    require(fitted_->range_omega ==
                (exchange.present && exchange.op == FockOperator::LongRange ? exchange.omega : 0.0),
            "DF value/response radial operator differs from the resolved provider");
    if (fitted_->streamed_coulomb) {
      const auto& streamed = *fitted_->streamed_coulomb;
#ifdef __EMSCRIPTEN__
      require((!exchange.present || streamed.supports_exchange) && strategy.spec.coulomb.present &&
                  fitted_->range_omega == 0.0,
              "streamed DF provider admits only full-range Coulomb or Emscripten RI-JK");
#else
      require(!exchange.present && strategy.spec.coulomb.present && fitted_->range_omega == 0.0,
              "streamed DF provider admits only pure full-range Coulomb");
#endif
      require(raw.naux > 0 && raw.metric.size() == metric && raw.three_center.empty() &&
                  b.nbf == nbf() && b.naux == raw.naux && b.values.empty() &&
                  b.effective_rank > 0 && b.effective_rank <= raw.naux &&
                  streamed.integrals.nbf == nbf() && streamed.integrals.naux == raw.naux &&
                  streamed.metric_pseudoinverse.size() == metric,
              "streamed DF Fock provider state shape/rank mismatch");
      finite(raw.metric);
      finite(streamed.metric_factor.inverse_square_root);
      finite(streamed.metric_pseudoinverse);
      if (strategy.spec.derivative_order) {
        require(
            fitted_->df_gradient_orbital.has_value() && fitted_->df_gradient_auxiliary.has_value(),
            "streamed DF Fock provider derivative source missing");
      }
    } else {
      const std::size_t tensor = product(matrix, raw.naux);
      require(raw.naux > 0 && raw.metric.size() == metric && raw.three_center.size() == tensor &&
                  b.nbf == nbf() && b.naux == raw.naux && b.values.size() == tensor &&
                  b.effective_rank > 0 && b.effective_rank <= raw.naux,
              "DF Fock provider tensor shape/rank mismatch");
      finite(raw.metric);
      finite(raw.three_center);
      // Validate finiteness and exact pair-major vs Q-major layout agreement
      // once at preflight so every SCF/CPHF build skips O(N_bf^2 * N_aux)
      // re-validation of the immutable prepared three-center tensor.
      detail::validate_density_fitting_three_center(b);
      if (exchange.present && df_col_b_norm_.size() != b.nbf) {
        df_col_b_norm_ = detail::compute_density_fitting_col_norms(b);
      }
      df_three_center_validated_ = true;
      if (strategy.spec.derivative_order) {
        const bool materialized = raw.metric_derivative.size() == product(ncoord(), metric) &&
                                  raw.three_center_derivative.size() == product(ncoord(), tensor);
        const bool weighted =
            raw.metric_derivative.empty() && raw.three_center_derivative.empty() &&
            fitted_->df_gradient_orbital.has_value() && fitted_->df_gradient_auxiliary.has_value();
        require(materialized || weighted, "DF Fock provider derivative shape/source mismatch");
        if (materialized) {
          finite(raw.metric_derivative);
          finite(raw.three_center_derivative);
        }
      }
    }
  }
}

DirectJkMatrices CpuFockProviderView::build(FockBuildSpec spec, const std::vector<double>& density,
                                            const std::vector<double>& beta) const {
  if (exact_) {
    const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
    if (packed_eri_)
      return build_packed_spherical_jk(strategy, *packed_eri_, density, beta, packed_contraction_);
    if (shell_eri_) return build_shell_direct_jk(strategy, *shell_eri_, density, beta);
    if (!spec.exchange.present || spec.exchange.op == FockOperator::FullRange)
      return build_exact_direct_jk(strategy, nbf(), exact_->eri, density, beta);
    DirectJkMatrices result;
    result.nbf = nbf();
    result.coulomb_exchange_work = CoulombExchangeWork::empty();
    if (spec.coulomb.present) {
      auto j =
          build_exact_direct_jk(resolve_fock_build(selected(spec, true, false), FockBackend::Cpu),
                                nbf(), exact_->eri, density, beta);
      result.coulomb = std::move(j.coulomb);
      result.coulomb_exchange_work.add(j.coulomb_exchange_work);
    }
    auto k =
        build_exact_direct_jk(resolve_fock_build(selected(spec, false, true), FockBackend::Cpu),
                              nbf(), *range_eri_, density, beta);
    result.exchange_alpha = std::move(k.exchange_alpha);
    result.exchange_beta = std::move(k.exchange_beta);
    result.coulomb_exchange_work.add(k.coulomb_exchange_work);
    return result;
  }
  const auto is_symmetric_square = [](const std::vector<double>& matrix, std::size_t n) {
    if (matrix.size() != n * n) return false;
    constexpr double kRelTol = 16.0 * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j) {
        const double a = matrix[i * n + j];
        const double b = matrix[j * n + i];
        if (std::abs(a - b) > kRelTol * std::max(std::abs(a), std::abs(b))) return false;
      }
    return true;
  };
  const auto symmetrize_square = [](std::vector<double>& matrix, std::size_t n) {
    if (matrix.size() != n * n) return;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j) {
        const double avg = 0.5 * (matrix[i * n + j] + matrix[j * n + i]);
        matrix[i * n + j] = avg;
        matrix[j * n + i] = avg;
      }
  };
  if (fitted_->streamed_coulomb) {
#ifdef __EMSCRIPTEN__
    require(!spec.exchange.present || fitted_->streamed_coulomb->supports_exchange,
            "streamed DF provider does not support exchange");
#else
    require(!spec.exchange.present, "streamed DF provider does not support exchange");
#endif
    DirectJkMatrices result;
    result.nbf = nbf();
    result.coulomb_exchange_work = CoulombExchangeWork::empty();
    if (spec.coulomb.present) {
      if (spec.spin == FockSpin::Restricted) {
        result.coulomb =
            build_streamed_density_fitting_coulomb(*fitted_->streamed_coulomb, density);
      } else {
        std::vector<double> total(density.size());
        for (std::size_t i = 0; i < density.size(); ++i) total[i] = density[i] + beta[i];
        result.coulomb = build_streamed_density_fitting_coulomb(*fitted_->streamed_coulomb, total);
      }
      symmetrize_square(result.coulomb, result.nbf);
      ++result.coulomb_exchange_work.coulomb_applications;
    }
#ifdef __EMSCRIPTEN__
    if (spec.exchange.present) {
      if (spec.spin == FockSpin::Restricted) {
        result.exchange_alpha =
            build_streamed_density_fitting_exchange(*fitted_->streamed_coulomb, density);
        if (is_symmetric_square(density, result.nbf))
          symmetrize_square(result.exchange_alpha, result.nbf);
        ++result.coulomb_exchange_work.exchange_applications;
      } else {
        result.exchange_alpha =
            build_streamed_density_fitting_exchange(*fitted_->streamed_coulomb, density);
        if (is_symmetric_square(density, result.nbf))
          symmetrize_square(result.exchange_alpha, result.nbf);
        ++result.coulomb_exchange_work.exchange_applications;
        result.exchange_beta =
            build_streamed_density_fitting_exchange(*fitted_->streamed_coulomb, beta);
        if (is_symmetric_square(beta, result.nbf))
          symmetrize_square(result.exchange_beta, result.nbf);
        ++result.coulomb_exchange_work.exchange_applications;
      }
    }
#endif
    return result;
  }
  const JkTermSelection terms{spec.coulomb.present, spec.exchange.present};
  if (df_three_center_validated_) {
    if (terms.exchange && df_col_b_norm_.size() != fitted_->three_center.nbf) {
      df_col_b_norm_ = detail::compute_density_fitting_col_norms(fitted_->three_center);
    }
    if (spec.spin == FockSpin::Restricted) {
      auto jk = detail::build_density_fitting_rhf_jk_validated(fitted_->three_center,
                                                               df_col_b_norm_, density, terms);
      symmetrize_square(jk.coulomb, jk.nbf);
      if (is_symmetric_square(density, jk.nbf)) symmetrize_square(jk.exchange, jk.nbf);
      return {jk.nbf, std::move(jk.coulomb), std::move(jk.exchange), {}, jk.coulomb_exchange_work};
    }
    auto jk = detail::build_density_fitting_uhf_jk_validated(fitted_->three_center, df_col_b_norm_,
                                                             density, beta, terms);
    symmetrize_square(jk.coulomb, jk.nbf);
    if (is_symmetric_square(density, jk.nbf)) symmetrize_square(jk.alpha_exchange, jk.nbf);
    if (is_symmetric_square(beta, jk.nbf)) symmetrize_square(jk.beta_exchange, jk.nbf);
    return {jk.nbf, std::move(jk.coulomb), std::move(jk.alpha_exchange),
            std::move(jk.beta_exchange), jk.coulomb_exchange_work};
  }
  if (spec.spin == FockSpin::Restricted) {
    auto jk = build_density_fitting_rhf_jk(fitted_->three_center, density, terms);
    // Physical DF J/K matrices are strictly symmetric for symmetric densities;
    // remove FP64 roundoff asymmetry amplified by ill-conditioned M^(-1/2)
    // while preserving exact nonsymmetric K(D) semantics if a caller passes
    // a nonsymmetric test matrix.
    symmetrize_square(jk.coulomb, jk.nbf);
    if (is_symmetric_square(density, jk.nbf)) symmetrize_square(jk.exchange, jk.nbf);
    return {jk.nbf, std::move(jk.coulomb), std::move(jk.exchange), {}, jk.coulomb_exchange_work};
  }
  auto jk = build_density_fitting_uhf_jk(fitted_->three_center, density, beta, terms);
  symmetrize_square(jk.coulomb, jk.nbf);
  if (is_symmetric_square(density, jk.nbf)) symmetrize_square(jk.alpha_exchange, jk.nbf);
  if (is_symmetric_square(beta, jk.nbf)) symmetrize_square(jk.beta_exchange, jk.nbf);
  return {jk.nbf, std::move(jk.coulomb), std::move(jk.alpha_exchange), std::move(jk.beta_exchange),
          jk.coulomb_exchange_work};
}

std::vector<double> CpuFockProviderView::derivative(FockBuildSpec spec,
                                                    const std::vector<double>& density,
                                                    const std::vector<double>& beta) const {
  if (exact_) {
    const auto strategy = resolve_fock_build(spec, FockBackend::Cpu);
    const std::size_t eri_size = product(product(nbf(), nbf()), product(nbf(), nbf()));
    std::vector<double> result(ncoord());
    for (std::size_t coordinate = 0; coordinate < result.size(); ++coordinate)
      result[coordinate] = contract_exact_direct_energy_derivative(
          strategy, nbf(),
          std::span(exact_->eri_derivative).subspan(coordinate * eri_size, eri_size), density,
          beta);
    return result;
  }
  if (fitted_->streamed_coulomb) {
#ifdef __EMSCRIPTEN__
    if (spec.exchange.present && spec.exchange.coefficient != 0.0) {
      require(fitted_->streamed_coulomb->supports_exchange &&
                  fitted_->df_gradient_orbital.has_value() &&
                  fitted_->df_gradient_auxiliary.has_value(),
              "streamed DF exchange derivative requires retained orbital and auxiliary systems");
      const auto raw_grad = integrals::build_density_fitting_integrals(
          *fitted_->df_gradient_orbital, *fitted_->df_gradient_auxiliary, false,
          fitted_->range_omega);
      const JkCoefficients coeffs{spec.coulomb.present ? spec.coulomb.coefficient : 0.0,
                                  spec.exchange.coefficient};
      if (spec.spin == FockSpin::Restricted) {
        return build_density_fitting_rhf_weighted_gradient(
                   *fitted_->df_gradient_orbital, *fitted_->df_gradient_auxiliary, raw_grad,
                   density, fitted_->metric_relative_threshold, coeffs, fitted_->range_omega)
            .derivative;
      }
      return build_density_fitting_uhf_weighted_gradient(
                 *fitted_->df_gradient_orbital, *fitted_->df_gradient_auxiliary, raw_grad, density,
                 beta, fitted_->metric_relative_threshold, coeffs, fitted_->range_omega)
          .derivative;
    }
#endif
    require(!spec.exchange.present || spec.exchange.coefficient == 0.0,
            "streamed DF derivative does not support exchange");
    const double coulomb_coeff = spec.coulomb.present ? spec.coulomb.coefficient : 0.0;
    if (spec.spin == FockSpin::Restricted) {
      return build_streamed_pure_coulomb_df_weighted_derivative(
          *fitted_->streamed_coulomb, density, fitted_->metric_relative_threshold, coulomb_coeff);
    }
    std::vector<double> total(density.size());
    for (std::size_t i = 0; i < density.size(); ++i) total[i] = density[i] + beta[i];
    return build_streamed_pure_coulomb_df_weighted_derivative(
        *fitted_->streamed_coulomb, total, fitted_->metric_relative_threshold, coulomb_coeff);
  }
  const JkCoefficients coefficients{spec.coulomb.present ? spec.coulomb.coefficient : 0.0,
                                    spec.exchange.present ? spec.exchange.coefficient : 0.0};
  const bool weighted =
      fitted_->raw.metric_derivative.empty() && fitted_->raw.three_center_derivative.empty() &&
      fitted_->df_gradient_orbital.has_value() && fitted_->df_gradient_auxiliary.has_value();
  if (spec.spin == FockSpin::Restricted) {
    if (weighted)
      return build_density_fitting_rhf_weighted_gradient(
                 *fitted_->df_gradient_orbital, *fitted_->df_gradient_auxiliary, fitted_->raw,
                 density, fitted_->metric_relative_threshold, coefficients, fitted_->range_omega,
                 &fitted_->three_center)
          .derivative;
    return build_density_fitting_rhf_gradient(fitted_->raw, density,
                                              fitted_->metric_relative_threshold, coefficients)
        .derivative;
  }
  if (weighted)
    return build_density_fitting_uhf_weighted_gradient(
               *fitted_->df_gradient_orbital, *fitted_->df_gradient_auxiliary, fitted_->raw,
               density, beta, fitted_->metric_relative_threshold, coefficients,
               fitted_->range_omega, &fitted_->three_center)
        .derivative;
  return build_density_fitting_uhf_gradient(fitted_->raw, density, beta,
                                            fitted_->metric_relative_threshold, coefficients)
      .derivative;
}

template <class Provider>
BasicFockPlanView<Provider>::BasicFockPlanView(ResolvedFockBuild strategy, std::size_t nbf,
                                               std::size_t ncoord, std::optional<Provider> coulomb,
                                               std::optional<Provider> exchange)
    : strategy_(std::move(strategy)),
      nbf_(nbf),
      ncoord_(ncoord),
      coulomb_(coulomb),
      exchange_(exchange) {
  validate_resolved_fock_build(strategy_);
  require(strategy_.backend == Provider::backend, "Fock plan/provider backend mismatch");
  require(nbf_ > 0, "empty Fock plan AO basis");
  (void)product(nbf_, nbf_);
  auto bind = [&](const FockTermSpec& term, std::optional<Provider>& provider) {
    if (!term.present) {
      provider.reset();  // Irrelevant data cannot affect an absent term's identity or validation.
      return;
    }
    require(provider.has_value(), "missing requested Fock provider");
    require(provider->approximation() == term.approximation && provider->nbf() == nbf_ &&
                provider->ncoord() == ncoord_,
            "Fock provider semantics/dimensions mismatch");
    provider->validate(strategy_);
  };
  bind(strategy_.spec.coulomb, coulomb_);
  bind(strategy_.spec.exchange, exchange_);
}

template <class Provider>
void BasicFockPlanView<Provider>::validate_density(const std::vector<double>& density,
                                                   const std::vector<double>& beta,
                                                   bool derivative) const {
  require(density.size() == nbf_ * nbf_ &&
              (strategy_.spec.spin == FockSpin::Restricted ? beta.empty()
                                                           : beta.size() == density.size()),
          "Fock provider density/spin layout mismatch");
  finite(density);
  finite(beta);
  if (coulomb_) coulomb_->validate_density(density, beta, derivative);
  if (exchange_ && exchange_ != coulomb_) exchange_->validate_density(density, beta, derivative);
}

template <class Provider>
DirectJkMatrices BasicFockPlanView<Provider>::build(const std::vector<double>& density,
                                                    const std::vector<double>& beta) const {
  validate_density(density, beta, false);
  if (coulomb_ && exchange_ && *coulomb_ == *exchange_)
    return coulomb_->build(strategy_.spec, density, beta);
  DirectJkMatrices result;
  result.nbf = nbf_;
  result.coulomb_exchange_work = CoulombExchangeWork::empty();
  if (coulomb_) {
    auto jk = coulomb_->build(selected(strategy_.spec, true, false), density, beta);
    result.coulomb = std::move(jk.coulomb);
    result.coulomb_exchange_work.add(jk.coulomb_exchange_work);
  }
  if (exchange_) {
    auto jk = exchange_->build(selected(strategy_.spec, false, true), density, beta);
    result.exchange_alpha = std::move(jk.exchange_alpha);
    result.exchange_beta = std::move(jk.exchange_beta);
    result.coulomb_exchange_work.add(jk.coulomb_exchange_work);
  }
  return result;
}

template <class Provider>
std::vector<double> BasicFockPlanView<Provider>::energy_derivative(
    const std::vector<double>& density, const std::vector<double>& beta) const {
  require(strategy_.spec.derivative_order == 1, "Fock derivatives were not requested");
  validate_density(density, beta, true);
  if (coulomb_ && exchange_ && *coulomb_ == *exchange_)
    return coulomb_->derivative(strategy_.spec, density, beta);
  std::vector<double> result(ncoord_);
  if (coulomb_) result = coulomb_->derivative(selected(strategy_.spec, true, false), density, beta);
  if (exchange_) {
    const auto response =
        exchange_->derivative(selected(strategy_.spec, false, true), density, beta);
    for (std::size_t coordinate = 0; coordinate < ncoord_; ++coordinate)
      result[coordinate] += response[coordinate];
  }
  return result;
}

template <class Provider>
FockEnergyDerivativeComponents BasicFockPlanView<Provider>::energy_derivative_components(
    const std::vector<double>& density, const std::vector<double>& beta) const {
  validate_density(density, beta, true);
  auto derivative_spec = strategy_.spec;
  derivative_spec.derivative_order = 1;
  const auto derivative_strategy =
      resolve_fock_build(derivative_spec, strategy_.backend, strategy_.screening_tolerance,
                         strategy_.metric_relative_threshold);
  FockEnergyDerivativeComponents result{std::vector<double>(ncoord_), std::vector<double>(ncoord_)};
  if (coulomb_) {
    coulomb_->validate(derivative_strategy);
    result.coulomb = coulomb_->derivative(selected(derivative_spec, true, false), density, beta);
  }
  if (exchange_) {
    if (!coulomb_ || *exchange_ != *coulomb_) exchange_->validate(derivative_strategy);
    result.exchange = exchange_->derivative(selected(derivative_spec, false, true), density, beta);
  }
  return result;
}

template <class Provider>
std::vector<double> BasicFockPlanView<Provider>::retained_energy_derivative(
    const std::vector<double>& density, const std::vector<double>& beta) const {
  auto derivative = strategy_;
  derivative.spec.derivative_order = 1;
  BasicFockPlanView<Provider> retained(derivative, nbf_, ncoord_, coulomb_, exchange_);
  return retained.energy_derivative(density, beta);
}

template class BasicFockPlanView<CpuFockProviderView>;
template class BasicFockPlanView<CudaFockProviderView>;

}  // namespace generativeqc::scf
